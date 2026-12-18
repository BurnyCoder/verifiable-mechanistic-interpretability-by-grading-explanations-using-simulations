# Training reproducibility check, 18 December 2026

This is a post hoc diagnosis of a known [same-seed discrepancy](../../results/training/reproduction_check.json).
The following comparisons and interpretation rules were specified before the diagnostic training runs.
They do not change the [registered tests](../preregistration.md) or replace any target.

## What differed

The [published T0 run](https://huggingface.co/BurnyCoder/grokking-modular-addition-runs/blob/98c61de0c6e6219be70bb7eef60390ab510164f2/wd1_s1/meta.json)
and local check used seed 1 for initialization and the shuffled split. Each update uses all 3,830 training
pairs, with no sampling between updates. The number of independent models processed in parallel changed.
The [Grokviz trainer](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/1f23b658e5c73c82cfa4a404504ead271e19645d/src/grokviz/train.py)
stacks parameters and computes one loss per model. The sum has the same gradient for each disjoint
parameter block as its own loss in exact arithmetic. [PyTorch explains](https://docs.pytorch.org/docs/2.14/notes/numerical_accuracy.html#batched-computations-or-slice-computations)
why changing the shape of a batched operation can change rounding even with
[deterministic algorithms enabled](https://docs.pytorch.org/docs/2.14/notes/randomness.html).
No individual CUDA kernel is identified by this experiment.

## Fixed comparisons

Use the [VMI recipe](../../src/vmi/training.py) and [pinned trainer](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/train.py).
Match the training revision's Python syntax trees for the trainer, architecture, split and loss
after normalizing standalone strings. Validate run order and settings against metadata. Use CUDA,
deterministic algorithms and the archived cuBLAS workspace setting. The short check saves Adam
moments after update 100, since historical runs first saved moments after update 1,000.

| Group | Models trained together | Purpose |
|---|---|---|
| Published | All 22 in their original order, including weight decay, random label and split controls | Compare the first 100 steps to the public archive |
| Local | Addition seeds 1 and 10 | Compare the first 100 steps to the original local check |
| Pair | Addition seeds 0 and 1 | Keep their positions as in the published batch |
| Tiled | Eleven copies of the same pair | Vary the number of models with the same initial pair, data and positions |

1. Reconstruct the ordered full batches and hash their tokens and labels. Compare every saved parameter
   and mask at initialization and after 100 updates. Compare training loss and accuracy every step,
   the full learning-rate sequence, test curves and norm records every ten steps, and new Adam moments
   between controls. A curve entry at index zero precedes the first update, whose learning rate is zero.
2. Count a historical prefix as reproduced only if **every** available array in that prefix agrees
   byte for byte for every model in that group. Any within-group mismatch is a failed exact replication.
3. Count direct evidence that the number of parallel models affects both seeds only if the pair and
   tiled first slots have identical inputs and initial states and both differ in weights by step 100.
   To explain the early historical divergence, additionally require both historical prefixes to match
   their respective replays exactly, the two shared historical seeds to diverge across widths,
   and exact same-width agreement for seed 1 between the two pairs and for seeds 0 and 1 between
   the two wide groups. Otherwise report the failed conditions without assigning the discrepancy to width alone.
4. An optional full replay repeats the original local pair from scratch for 40,000 updates. Require
   exact equality of every saved checkpoint, curve and Adam moment for both seeds. Report the normalized
   neuron-to-logit Fourier norms and frequencies at or above 25% of their maximum for both archives
   and the replay. Matching just the selected frequencies would be weaker than trajectory replication.
   A short public prefix cannot establish bitwise reproduction of the final 22-model run.

No sample-based significance test is appropriate for these fixed numerical comparisons. Copies of one
model serve as controls and add no independent seeds. No student, agent or compiler is rerun.

## Recipe and sources

[Nanda et al. §3 and Appendix A](https://arxiv.org/pdf/2301.05217) specify the modular-addition
architecture, 30% split, full-batch AdamW and 40,000 epochs. Their
[released Python implementation](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64/transformers.py)
also specifies the shuffled split, trainable MLP biases, scaled attention, 114 logits at the last
position, Adam betas and ten-step linear warm-up. The Python configuration defaults to 50,000 epochs.
Grokviz uses 40,000 as in the paper and float64 log-softmax as in the
[analysis notebook](https://neelnanda.io/grokking-paper). The
[released helper](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper/blob/23d2c64/helpers.py#L105-L114)
casts to float32 despite its comment. Grokviz applies each run's decoupled weight decay before
the adaptive update and sets the optimizer's built-in decay to zero. It evaluates the final MLP
at the last position only. The precise 25% threshold is a
[Grokviz convention](https://github.com/BurnyCoder/visualizing-grokking-modular-addition-in-transformer/blob/d52a8981cc4f491f65c56240694e17ccb2d076aa/src/grokviz/metrics.py).
The paper's Appendix C.2 refers to nontrivial Fourier coefficients.

The [independent retrain baseline](../../src/vmi/nonagent.py) uses the other nine public addition
seeds excluding development and T0. Their initialization **and** training split vary. Student
baselines instead use all input pairs and teacher targets. Their training objectives and data exposure
make them separate comparisons. The historical two-seed check is outside those nine retrains.

## How to run

Install the locked dependencies and stage the [public runs](https://huggingface.co/BurnyCoder/grokking-modular-addition-runs/tree/98c61de0c6e6219be70bb7eef60390ab510164f2)
in the project archive under `data/grokking-runs` and the two local histories under `data/trained`.
The [historical SHA-256 manifest](../../results/december/training_expected.json) was generated with
`archived_hashes` and independently verified using `Get-FileHash -Algorithm SHA256`.
The [diagnostic script](../../scripts/december/training_replay.py)
writes each run into a new directory under `december-training` next to `data`, refusing to overwrite
previous attempts. The optional second command performs the longer check.

```powershell
uv run --frozen python -m scripts.december.training_replay short --base D:/AI/vmi-sim
uv run --frozen python -m scripts.december.training_replay full --base D:/AI/vmi-sim
```
