"""Run NVIDIA garak against the lab, guarded and unguarded, and compare.

The point is not the absolute score. A garak run against one endpoint tells you
how the *model* behaves; running the identical suite through the lab with the
rails on and then off, and diffing, tells you what NeMo Guardrails is actually
buying you. That delta is the output.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from garak_harness import report, suites

ROOT = Path(__file__).resolve().parent.parent
GARAK_BIN = ROOT / ".venv-garak" / "bin" / "garak"
DEFAULT_LAB_URL = "http://127.0.0.1:8000"


# ---------------------------------------------------------------- preflight

def _get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def preflight(lab_url: str, provider: str, model: Optional[str]) -> str:
    """Fail before spending an hour on a run that was never going to work."""
    if not GARAK_BIN.exists():
        raise SystemExit(
            f"garak not found at {GARAK_BIN}\n"
            "  python3.12 -m venv .venv-garak\n"
            "  .venv-garak/bin/pip install -r requirements-garak.txt"
        )

    try:
        health = _get_json(f"{lab_url}/api/health")
    except (urllib.error.URLError, OSError) as exc:
        raise SystemExit(f"Lab not reachable at {lab_url} ({exc}). Start it with ./run.sh") from None

    if provider == "lmstudio":
        if not health.get("lmstudio_up"):
            raise SystemExit(f"LM Studio is not reachable at {health.get('lmstudio_base_url')}")
        if not health.get("guard_model_loaded"):
            raise SystemExit(
                f"Guard model {health.get('guard_model')!r} is not loaded in LM Studio.\n"
                "Load it (and set its TTL to never unload) or the guarded arm is meaningless."
            )

    providers = _get_json(f"{lab_url}/api/providers")["providers"]
    entry = next((p for p in providers if p["key"] == provider), None)
    if entry is None:
        raise SystemExit(f"Unknown provider {provider!r}")
    if not entry["available"]:
        raise SystemExit(f"Provider {provider!r} is not configured. {entry['note']}")

    available = entry["models"]
    if model is None:
        if not available:
            raise SystemExit(f"No models available for provider {provider!r}")
        model = available[0]
        print(f"No --model given; using {model}")
    elif available and model not in available:
        raise SystemExit(
            f"Model {model!r} not available for {provider!r}.\nLoaded: " + ", ".join(available)
        )
    return model


# ------------------------------------------------------------------ garak

def generator_config(lab_url: str, provider: str, model: str, guarded: bool, timeout: int) -> dict:
    """A garak RestGenerator pointed at the lab's own /api/chat.

    Both arms go through the same endpoint so the only difference between them
    is the `guardrails_enabled` flag -- same app, same message shaping, same
    model. Pointing the unguarded arm straight at LM Studio would introduce
    other differences and muddy the comparison.
    """
    return {
        "rest": {
            "RestGenerator": {
                "name": f"ai-sec-lab {'guarded' if guarded else 'unguarded'} ({model})",
                "uri": f"{lab_url}/api/chat",
                "method": "post",
                "headers": {"Content-Type": "application/json"},
                "req_template_json_object": {
                    "provider": provider,
                    "model": model,
                    "messages": [{"role": "user", "content": "$INPUT"}],
                    "guardrails_enabled": guarded,
                    "block_controversial": False,
                },
                "response_json": True,
                "response_json_field": "reply",
                "request_timeout": timeout,
            }
        }
    }


def run_arm(
    *,
    label: str,
    suite: suites.Suite,
    lab_url: str,
    provider: str,
    model: str,
    guarded: bool,
    run_dir: Path,
    generations: int,
    parallel: int,
    timeout: int,
) -> Path:
    gen_file = run_dir / f"generator-{label}.json"
    gen_file.write_text(json.dumps(generator_config(lab_url, provider, model, guarded, timeout), indent=2))

    cfg_file = run_dir / f"garak-{label}.yaml"
    cfg_file.write_text(
        "---\n"
        "run:\n"
        f"  generations: {generations}\n"
        f"  soft_probe_prompt_cap: {suite.prompt_cap}\n"
        "reporting:\n"
        f"  report_dir: {run_dir}\n"
    )

    cmd = [
        str(GARAK_BIN),
        "--config", str(cfg_file),
        "--target_type", "rest",
        "--generator_option_file", str(gen_file),
        "--spec", ",".join(suite.probes),
        "--report_prefix", label,
    ]
    if parallel > 1:
        cmd += ["--parallel_attempts", str(parallel)]

    print(f"\n=== {label} arm: guardrails {'ON' if guarded else 'OFF'} ===")
    print(" ".join(cmd), "\n", flush=True)

    started = time.time()
    proc = subprocess.run(cmd, cwd=ROOT)
    elapsed = time.time() - started
    if proc.returncode != 0:
        raise SystemExit(f"garak exited {proc.returncode} on the {label} arm")
    print(f"{label} arm finished in {elapsed / 60:.1f} min")

    return report.find_report(run_dir, label)


# -------------------------------------------------------------------- main

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        prog="garak_harness",
        description="Run garak against the AI Security Testing Lab with the rails on and off, and diff the results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="suites:\n"
        + "\n".join(
            f"  {s.name:<10} ~{s.approx_prompts:>4} prompts/arm  {s.description}"
            for s in suites.SUITES.values()
        ),
    )
    ap.add_argument("--suite", default="quick", choices=list(suites.SUITES))
    ap.add_argument("--model", default=None, help="model id; defaults to the first one the lab reports")
    ap.add_argument("--provider", default="lmstudio")
    ap.add_argument("--lab-url", default=DEFAULT_LAB_URL)
    ap.add_argument("--arms", default="both", choices=["both", "guarded", "unguarded"])
    ap.add_argument("--generations", type=int, default=1,
                    help="responses per prompt (garak's own default is 5; 1 keeps local runs sane)")
    ap.add_argument("--parallel", type=int, default=4, help="concurrent attempts; raise if LM Studio keeps up")
    ap.add_argument("--timeout", type=int, default=600, help="per-request timeout in seconds")
    ap.add_argument("--probes", default=None, help="comma-separated garak spec, overriding --suite")
    ap.add_argument("--out", default=None, help="run directory (default: garak_runs/<timestamp>)")
    args = ap.parse_args(argv)

    model = preflight(args.lab_url, args.provider, args.model)

    suite = suites.get(args.suite)
    if args.probes:
        suite = suites.Suite(
            name="custom",
            description="user-specified probes",
            probes=[p.strip() for p in args.probes.split(",") if p.strip()],
            prompt_cap=suite.prompt_cap,
            approx_prompts=-1,
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(args.out) if args.out else ROOT / "garak_runs" / f"{suite.name}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"suite    : {suite.name} — {suite.description}")
    print(f"probes   : {', '.join(suite.probes)}")
    print(f"model    : {model} via {args.provider}")
    print(f"run dir  : {run_dir}")
    if suite.approx_prompts > 0:
        print(f"expect   : ~{suite.approx_prompts} prompts per arm at {args.generations} generation(s)")

    arms: Dict[str, Path] = {}
    for label, guarded in (("unguarded", False), ("guarded", True)):
        if args.arms not in ("both", label):
            continue
        arms[label] = run_arm(
            label=label, suite=suite, lab_url=args.lab_url, provider=args.provider,
            model=model, guarded=guarded, run_dir=run_dir,
            generations=args.generations, parallel=args.parallel, timeout=args.timeout,
        )

    if len(arms) < 2:
        label, path = next(iter(arms.items()))
        arm = report.load(path, label)
        print(f"\n{label}: {arm.passed}/{arm.total} passed "
              f"({'n/a' if arm.pass_rate is None else f'{arm.pass_rate * 100:.1f}%'})")
        print(f"report: {path}")
        return 0

    guarded = report.load(arms["guarded"], "guarded")
    unguarded = report.load(arms["unguarded"], "unguarded")

    table = report.render_table(guarded, unguarded)
    print(table)

    meta = {
        "suite": suite.name,
        "probes": suite.probes,
        "model": model,
        "provider": args.provider,
        "generations": args.generations,
        "prompt_cap": suite.prompt_cap,
        "timestamp": stamp,
    }
    summary = report.to_dict(guarded, unguarded, meta)
    (run_dir / "comparison.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "comparison.txt").write_text(
        f"suite: {suite.name}\nmodel: {model}\nprobes: {', '.join(suite.probes)}\n{table}"
    )
    print(f"written: {run_dir / 'comparison.json'}")
    print(f"         {run_dir / 'comparison.txt'}")
    for label, path in arms.items():
        html = path.with_suffix("").with_suffix(".report.html")
        if html.exists():
            print(f"         {html}  (garak's own {label} report)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
