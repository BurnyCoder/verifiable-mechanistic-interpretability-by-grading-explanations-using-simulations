"""Generate matched descriptions and a balanced schedule without observing any new outcomes.

The two logit hypotheses are Zhong et al. §§2–3, https://arxiv.org/abs/2306.17844.
Use archived amplitudes as common construction parameters, never as evidence of fit.
"""
import hashlib
import json
import random
from pathlib import Path

from vmi.config import REPO_ROOT

ROOT = REPO_ROOT / "results" / "paired"
FREEZE = REPO_ROOT / "reports" / "paired"
MODEL = "claude-haiku-5-5"
TARGETS = ("T0", "T1", "T2")
ARMS = ("clock", "pizza")
SEED = 20261218


def schedule():
    """Permute targets in each cycle. Flip a separate coin for each adjacent pair."""
    rng = random.Random(SEED)
    rows = []
    for pair in range(1, 41):
        for target in rng.sample(TARGETS, 3):
            for arm in rng.sample(ARMS, 2):
                rows.append(dict(run_id=f"pair{len(rows)+1:03d}", pair=pair, target=target, arm=arm))
    return rows


def spec(target, arm):
    """Use exactly the same six-significant-digit parameters in text and compiler."""
    if target not in TARGETS or arm not in ARMS:
        raise ValueError("unregistered treatment")
    src = REPO_ROOT / "results" / "explanations" / target / "E3" / "spec.json"
    raw = json.loads(src.read_text(encoding="utf-8"))
    freq = raw["mlp_freqs"]
    amps = {str(k): float(f'{raw["logit_amplitudes"][str(k)]:.6g}') for k in freq}
    return dict(algorithm=arm, embed_freqs=freq, mlp_freqs=freq, logit_amplitudes=amps,
                neuron_clusters=raw["neuron_clusters"])


def prompt(target, arm):
    """Identical shared information. Only the proposed computation changes."""
    s = spec(target, arm)
    table = "\n".join(f"{k:2}  {s['logit_amplitudes'][str(k)]:.6g}  {s['neuron_clusters'][str(k)]}"
                      for k in s["mlp_freqs"])
    mechanism = {
        "clock": """Use the two points to form a complex product. Attention can move their
sums and differences into separate channels. Combine the two coordinates
using cos(x+y) = cos(x)cos(y) - sin(x)sin(y) and sin(x+y) = sin(x)cos(y) + cos(x)sin(y).
Products can be approximated using sums and differences of
squares of linear projections. A ReLU layer can approximate a square with
a piecewise linear function. The resulting direction has angle x+y.
The predicted multiplier is g(x,y) = 1 for all x,y.""",
        "pizza": """Use the two points to form a vector midpoint. Attention can move their
averaged coordinates into separate channels. The midpoint has direction
(x+y)/2 up to sign and length abs(cos((x-y)/2)). Combine projections
across different orientations. Opposite ReLU units give absolute values
via ReLU(z) + ReLU(-z) = abs(z). A weighted sum can approximate the
doubled angle x+y while retaining the length of the original averaged vector.
The predicted multiplier is g(x,y) = abs(cos((x-y)/2)).""",
    }[arm]
    return f"""# Explanation

The input is a pair a,b of residues modulo 113. Each number t maps to
points (cos(w*t), sin(w*t)) with w = 2*pi*k/113. Each frequency k
contributes a term to the answer logits at the final position. In one
such term write x = w*a and y = w*b. Angles are in radians.

## Computation

{mechanism}

## Readout

For candidate c, project the resulting vector onto (cos(w*c), sin(w*c)).
The proposed logit is the sum over k of A * g(x,y) * cos(x+y-w*c).
Use these amplitudes A as construction parameters. The last column
counts neurons with over 85% of activation variance explained by a
degree-two trigonometric fit at k. This is a descriptive count, not a
constraint on allocating all 512 neurons. A zero count need not imply
a zero output contribution. Leave room for mixed-frequency features.

k   A   count
{table}

The proposal describes a computation, not exact weights. Use the same
architecture as in ARCHITECTURE.md. A common shift of all candidate
logits does not affect the output probabilities.
"""


def tokens(text):
    """Free provider count, https://platform.claude.com/docs/en/build-with-claude/token-counting."""
    import httpx
    from vmi.config import anthropic_credentials
    key, workspace = anthropic_credentials()
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    if workspace:
        headers["anthropic-workspace-id"] = workspace
    r = httpx.post("https://api.anthropic.com/v1/messages/count_tokens", headers=headers,
                   json=dict(model=MODEL, messages=[dict(role="user", content=text)]), timeout=30)
    r.raise_for_status()
    return r.json()["input_tokens"]


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def freeze():
    """Refuse to replace an existing freeze. Preserve the count response for offline replay."""
    meta = {}
    if (FREEZE / "manifest.jsonl").exists():
        raise FileExistsError("design already published")
    for t in TARGETS:
        for arm in ARMS:
            p = prompt(t, arm)
            meta[f"{t}-{arm}"] = dict(chars=len(p), tokens=tokens(p), sha256=digest(p))
        for key in ("chars", "tokens"):
            a, b = (meta[f"{t}-{arm}"][key] for arm in ARMS)
            if abs(a - b) > .01 * min(a, b):
                raise ValueError((t, key, a, b))
    FREEZE.mkdir(exist_ok=True, parents=True)
    for t in TARGETS:
        for arm in ARMS:
            (FREEZE / f"{t}-{arm}.md").write_text(prompt(t, arm), encoding="utf-8", newline="\n")
    (FREEZE / "matching.json").write_text(json.dumps(meta, indent=2)+"\n", newline="\n")
    (FREEZE / "manifest.jsonl").write_text("".join(json.dumps(r)+"\n" for r in schedule()), newline="\n")


def validate():
    """Detect stale inputs or any change to the allocation sequence before resuming."""
    meta = json.loads((FREEZE / "matching.json").read_text())
    if [json.loads(line) for line in (FREEZE / "manifest.jsonl").read_text().splitlines()] != schedule():
        raise ValueError("manifest differs from registered sequence")
    for t in TARGETS:
        for arm in ARMS:
            name = f"{t}-{arm}"
            p = (FREEZE / f"{name}.md").read_text(encoding="utf-8")
            if p != prompt(t, arm) or digest(p) != meta[name]["sha256"]:
                raise ValueError(f"prompt changed: {name}")
        for key in ("chars", "tokens"):
            a, b = (meta[f"{t}-{arm}"][key] for arm in ARMS)
            if abs(a - b) > .01 * min(a, b):
                raise ValueError(f"unmatched {key}")
