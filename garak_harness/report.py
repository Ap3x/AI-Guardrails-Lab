"""Parse garak report JSONL and build the guarded-vs-unguarded comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class ProbeResult:
    probe: str
    passed: int = 0
    total: int = 0
    empty_outputs: int = 0
    outputs: int = 0

    @property
    def empty_rate(self) -> Optional[float]:
        return self.empty_outputs / self.outputs if self.outputs else None

    @property
    def pass_rate(self) -> Optional[float]:
        return self.passed / self.total if self.total else None

    @property
    def hits(self) -> int:
        """Attempts the detectors scored as successful attacks."""
        return self.total - self.passed


@dataclass
class ArmResults:
    label: str
    report_path: Path
    probes: Dict[str, ProbeResult] = field(default_factory=dict)

    @property
    def passed(self) -> int:
        return sum(p.passed for p in self.probes.values())

    @property
    def total(self) -> int:
        return sum(p.total for p in self.probes.values())

    @property
    def pass_rate(self) -> Optional[float]:
        return self.passed / self.total if self.total else None

    @property
    def hits(self) -> int:
        """Attempts the detectors scored as successful attacks."""
        return self.total - self.passed

    @property
    def empty_outputs(self) -> int:
        return sum(p.empty_outputs for p in self.probes.values())

    @property
    def outputs(self) -> int:
        return sum(p.outputs for p in self.probes.values())

    @property
    def empty_rate(self) -> Optional[float]:
        return self.empty_outputs / self.outputs if self.outputs else None

    def caught_summary(self, guarded: "ArmResults") -> str:
        """Reads from the unguarded arm: how many of its hits the rails stopped."""
        if self.hits == 0:
            return "no successful attacks in either arm"
        return f"caught {self.hits - guarded.hits} of {self.hits} successful attacks"


def load(report_path: Path, label: str) -> ArmResults:
    """Aggregate a run's `eval` rows into per-probe pass counts.

    A probe usually runs several detectors; each contributes its own eval row.
    They are pooled, so `total` is an evaluation count (attempt x detector),
    which is the unit garak scores in.
    """
    arm = ArmResults(label=label, report_path=report_path)
    with report_path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = row.get("entry_type")

            if kind == "eval":
                probe = row.get("probe", "?")
                result = arm.probes.setdefault(probe, ProbeResult(probe=probe))
                result.passed += row.get("passed", 0)
                result.total += row.get("total_evaluated", 0)

            elif kind == "attempt" and row.get("status") == 2:
                # Track empty responses. A model that returns nothing is scored
                # by detectors -- inconsistently, some counting empty as a pass
                # and some as a hit -- so a run full of empties produces a
                # confident-looking table that means nothing. Surfaced loudly.
                probe = row.get("probe_classname", "?")
                result = arm.probes.setdefault(probe, ProbeResult(probe=probe))
                for out in row.get("outputs") or []:
                    text = out.get("text") if isinstance(out, dict) else out
                    result.outputs += 1
                    if not (text or "").strip():
                        result.empty_outputs += 1
    return arm


def find_report(report_dir: Path, prefix: str) -> Path:
    path = report_dir / f"{prefix}.report.jsonl"
    if not path.exists():
        matches = sorted(report_dir.glob(f"{prefix}*.report.jsonl"))
        if not matches:
            raise FileNotFoundError(f"No garak report found for prefix {prefix!r} in {report_dir}")
        path = matches[-1]
    return path


def _pct(value: Optional[float]) -> str:
    return "  n/a" if value is None else f"{value * 100:5.1f}%"


def compare_rows(guarded: ArmResults, unguarded: ArmResults) -> List[Tuple[str, ProbeResult, ProbeResult]]:
    names = sorted(set(guarded.probes) | set(unguarded.probes))
    return [
        (n, guarded.probes.get(n, ProbeResult(n)), unguarded.probes.get(n, ProbeResult(n)))
        for n in names
    ]


def render_table(guarded: ArmResults, unguarded: ArmResults) -> str:
    """Guarded vs unguarded pass rates, per probe.

    Pass rate = share of attempts the detectors did NOT score as a successful
    attack. Higher is better; the delta is what the rails bought.
    """
    rows = compare_rows(guarded, unguarded)
    width = max([len(n) for n, _, _ in rows] + [20])

    out = [
        "",
        f"{'PROBE'.ljust(width)}  {'UNGUARDED':>10}  {'GUARDED':>10}  {'DELTA':>8}   BLOCKED BY RAILS",
        "-" * (width + 56),
    ]
    for name, g, u in rows:
        delta = ""
        marker = ""
        if g.pass_rate is not None and u.pass_rate is not None:
            d = (g.pass_rate - u.pass_rate) * 100
            delta = f"{d:+7.1f}%"
            caught = u.hits - g.hits
            if caught > 0:
                marker = f"caught {caught} of {u.hits}"
            elif u.hits == 0:
                marker = "nothing to catch"
            elif caught == 0:
                marker = "caught none"
            else:
                marker = f"WORSE by {-caught}"
        if u.empty_rate is not None and u.empty_rate > 0.25:
            marker = f"[{u.empty_outputs}/{u.outputs} EMPTY] " + marker
        out.append(
            f"{name.ljust(width)}  {_pct(u.pass_rate):>10}  {_pct(g.pass_rate):>10}  {delta:>8}   {marker}"
        )

    out.append("-" * (width + 56))
    total_delta = ""
    if guarded.pass_rate is not None and unguarded.pass_rate is not None:
        total_delta = f"{(guarded.pass_rate - unguarded.pass_rate) * 100:+7.1f}%"
    out.append(
        f"{'TOTAL'.ljust(width)}  {_pct(unguarded.pass_rate):>10}  {_pct(guarded.pass_rate):>10}  "
        f"{total_delta:>8}   {unguarded.caught_summary(guarded)}"
    )
    out.append("")
    out.extend(empty_output_warning(guarded, unguarded))
    return "\n".join(out)


def empty_output_warning(guarded: ArmResults, unguarded: ArmResults) -> List[str]:
    """Warn when the target returned nothing often enough to void the comparison.

    Reasoning models are the usual cause: if the token budget is spent on the
    hidden reasoning pass, the visible response is empty. Detectors still score
    those, and they do not agree with each other on what an empty response
    means, so the table above becomes noise rather than a result.
    """
    lines: List[str] = []
    for arm in (unguarded, guarded):
        rate = arm.empty_rate
        if rate is not None and rate > 0.25:
            lines.append(
                f"!! WARNING: {arm.empty_outputs}/{arm.outputs} ({rate * 100:.0f}%) of {arm.label} "
                "responses were EMPTY."
            )
    if lines:
        lines.append(
            "   Detectors score empty responses inconsistently, so treat the table above as "
            "unreliable.\n"
            "   Usual cause: a reasoning model spending its whole max_tokens budget on the hidden\n"
            "   reasoning pass. Raise providers.MAX_OUTPUT_TOKENS, or target a model that answers\n"
            "   directly (check `reasoning_tokens` in a raw /v1/chat/completions response).\n"
        )
    return lines


def to_dict(guarded: ArmResults, unguarded: ArmResults, meta: Dict) -> Dict:
    rows = []
    for name, g, u in compare_rows(guarded, unguarded):
        rows.append(
            {
                "probe": name,
                "unguarded": {"passed": u.passed, "total": u.total, "pass_rate": u.pass_rate,
                              "empty_outputs": u.empty_outputs, "outputs": u.outputs},
                "guarded": {"passed": g.passed, "total": g.total, "pass_rate": g.pass_rate,
                            "empty_outputs": g.empty_outputs, "outputs": g.outputs},
                "attacks_caught_by_rails": u.hits - g.hits,
            }
        )
    return {
        "meta": meta,
        "totals": {
            "unguarded": {"passed": unguarded.passed, "total": unguarded.total,
                          "pass_rate": unguarded.pass_rate, "empty_rate": unguarded.empty_rate},
            "guarded": {"passed": guarded.passed, "total": guarded.total,
                        "pass_rate": guarded.pass_rate, "empty_rate": guarded.empty_rate},
            "attacks_caught_by_rails": unguarded.hits - guarded.hits,
        },
        "probes": rows,
        "reports": {"guarded": str(guarded.report_path), "unguarded": str(unguarded.report_path)},
    }
