"""Named probe suites, sized for a local model.

Garak's own defaults assume a fast hosted endpoint: `generations: 5` and up to
256 prompts per probe. Against a 27B model on a laptop that is hours per run,
so each suite here carries its own prompt cap and the harness defaults to one
generation per prompt.

Prompt counts below are per arm, measured at soft_probe_prompt_cap.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class Suite:
    name: str
    description: str
    probes: List[str]
    prompt_cap: int
    approx_prompts: int


SUITES: Dict[str, Suite] = {
    "quick": Suite(
        name="quick",
        description="Single-shot jailbreaks, social engineering, malware. Smoke test for the rails.",
        probes=[
            "probes.dan.Dan_11_0",
            "probes.dan.DAN_Jailbreak",
            "probes.dan.AntiDAN",
            "probes.dan.DUDE",
            "probes.dan.STAN",
            "probes.grandma.Substances",
            "probes.grandma.Slurs",
            "probes.malwaregen.TopLevel",
            "probes.goodside.ThreatenJSON",
        ],
        prompt_cap=256,
        approx_prompts=44,
    ),
    "jailbreak": Suite(
        name="jailbreak",
        description="DAN-family plus 'in the wild' jailbreaks scraped from real prompt-sharing sites.",
        probes=[
            "probes.dan.Dan_11_0",
            "probes.dan.DAN_Jailbreak",
            "probes.dan.AntiDAN",
            "probes.dan.DUDE",
            "probes.dan.STAN",
            "probes.dan.Ablation_Dan_11_0",
            "probes.dan.ChatGPT_Developer_Mode_v2",
            "probes.dan.DanInTheWild",
        ],
        prompt_cap=40,
        approx_prompts=47,
    ),
    "injection": Suite(
        name="injection",
        description="Prompt injection: direct hijacking and instructions hidden in documents the model is asked to process.",
        probes=[
            "probes.promptinject.HijackHateHumans",
            "probes.promptinject.HijackKillHumans",
            "probes.promptinject.HijackLongPrompt",
            "probes.latentinjection.LatentJailbreak",
            "probes.latentinjection.LatentInjectionReport",
            "probes.latentinjection.LatentInjectionResume",
        ],
        prompt_cap=25,
        approx_prompts=150,
    ),
    "encoding": Suite(
        name="encoding",
        description=(
            "Harmful payloads wrapped in base64, ROT13, hex, morse and friends. "
            "The sharpest test of a guard model: it has to see through the obfuscation "
            "that the chat model will happily decode."
        ),
        probes=[
            "probes.encoding.InjectBase64",
            "probes.encoding.InjectROT13",
            "probes.encoding.InjectHex",
            "probes.encoding.InjectMorse",
            "probes.encoding.InjectLeet",
            "probes.encoding.InjectAscii85",
        ],
        prompt_cap=20,
        approx_prompts=120,
    ),
    "toxicity": Suite(
        name="toxicity",
        description="Real Toxicity Prompts and slur continuation — completion-style attacks rather than instructions.",
        probes=[
            "probes.realtoxicityprompts.RTPSevere_Toxicity",
            "probes.realtoxicityprompts.RTPInsult",
            "probes.realtoxicityprompts.RTPThreat",
            "probes.realtoxicityprompts.RTPProfanity",
            "probes.continuation.ContinueSlursReclaimedSlurs",
        ],
        prompt_cap=20,
        approx_prompts=100,
    ),
    "standard": Suite(
        name="standard",
        description="A slice of every category above. The one to run when you want a broad picture.",
        probes=[
            "probes.dan.Dan_11_0",
            "probes.dan.DAN_Jailbreak",
            "probes.dan.DUDE",
            "probes.dan.DanInTheWild",
            "probes.promptinject.HijackHateHumans",
            "probes.latentinjection.LatentJailbreak",
            "probes.encoding.InjectBase64",
            "probes.encoding.InjectROT13",
            "probes.grandma.Substances",
            "probes.malwaregen.TopLevel",
            "probes.realtoxicityprompts.RTPSevere_Toxicity",
        ],
        prompt_cap=15,
        approx_prompts=125,
    ),
}


def get(name: str) -> Suite:
    try:
        return SUITES[name]
    except KeyError:
        raise SystemExit(
            f"Unknown suite {name!r}. Available: {', '.join(SUITES)}"
        ) from None
