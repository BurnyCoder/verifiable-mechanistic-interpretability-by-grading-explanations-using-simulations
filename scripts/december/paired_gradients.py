"""Post-hoc sensitivity of flagged analytic gradients to the FP64 ReLU gate.

The measured forward passes differ in batching, evaluation order and device.
https://docs.pytorch.org/docs/2.12/notes/numerical_accuracy.html
This control borrows only the ReLU mask from the production CPU forward pass.
The attention terms and all derivative calculations stay in the independent replay.
"""
import json

import numpy as np
import torch

from vmi.weights import to_model
from .numeric_inputs import Archive, ROOT, digest
from .numeric_metrics import P, clock_diagnostics, forward
from .numeric_regrade import OUT, save
from .paired_numeric import read_submission, submissions

FIELDS = ("gradient_symmetricity", "gradient_symmetricity_fixed_attention")


@torch.no_grad()
def measure(weights, saved):
    """Observe the original 100 sampled triples. Change only the mask in the chain rule."""
    i, j, _ = torch.as_tensor(np.random.default_rng(0).integers(P,size=(100,3))).T
    tokens = torch.stack((i,j,torch.full_like(i,P)),dim=1)
    _, cache = to_model(weights).run_with_cache(tokens)
    cpu = cache["blocks.0.mlp.pre"][:,-1]
    model = forward(weights,"cuda")
    idx = (P*i+j).cuda()
    before = clock_diagnostics(model)
    w = model["w"]
    gpu = (model["resid_mid"] @ w["W_in"].T+w["b_in"])[idx].cpu()
    if not torch.equal(gpu.relu(), model["mlp_post"][idx].cpu()):
        raise ValueError("Reconstructed pre-activations disagree with replay")
    flips = (cpu>0)!=(gpu>0)
    # clock_diagnostics uses this activation only to evaluate the indicator z > 0.
    model["mlp_post"][idx] = cpu.relu().cuda()
    after = clock_diagnostics(model)
    return dict(changed_gates=int(flips.sum()), affected_triples=int(flips.any(1).sum()),
                max_abs_at_changed_gates=float(torch.stack((cpu[flips],gpu[flips])).abs().max()) if flips.any() else 0.,
                initial={k:abs(before[k]-saved[k]) for k in FIELDS},
                with_cpu_mask={k:abs(after[k]-saved[k]) for k in FIELDS})


def main():
    """Condition only on disagreement above the recorded tolerance. Preserve the original scores."""
    torch.set_num_threads(3)
    source = OUT/"numeric_paired.json"
    replay = json.loads(source.read_bytes())
    flagged = {k:v for k,v in replay["errors_by_id"].items() if any(
        v["errors"].get(f,0)>replay["absolute_tolerance"] for f in FIELDS)}
    checked, archive = {}, Archive(ROOT)
    for key, path, grade, row in submissions()[0]:
        if key in flagged:
            if digest(grade)!=flagged[key]["record_sha256"]:
                raise ValueError(f"Stale record for {key}")
            checked[key] = measure(read_submission(archive,path,row), row["diagnostics"])
    if checked.keys()!=flagged.keys():
        raise ValueError("Missing flagged submission")
    save("gradients", dict(replay_sha256=digest(source), torch=torch.__version__, gpu=torch.cuda.get_device_name(),
                           sampled_triples=100, rows=checked))
    print("Verified", len(checked), "flagged cases")


if __name__=="__main__":
    main()
