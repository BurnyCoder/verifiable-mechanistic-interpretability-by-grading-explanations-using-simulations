# Independent paired numerical checks · 18 December 2026

The [verification](../../scripts/december/paired_numeric.py) covered 240 agent
records and 6 compiler controls, with 0 missing
slots. It checks the original grades before any conduct penalties. Each valid submission
must match the recorded SHA-256. The 3 original failures use the zero model.
This tests the scoring of those failures. [Transcript review](../../results/paired/adjudication.json)
addresses their causes and other conduct issues separately.

The [replay](../../results/december/numeric_paired.json) uses every ordered input,
the 113 answer logits and an independent
[float64 implementation](../../scripts/december/numeric_metrics.py). Values below
are maximum absolute differences from saved grades. The last column counts differences
above 1e-07. The fitted scale and the minimized KL are separate measurements.
Different numerical optimizers can select different scales for nearly flat objectives.
The maximum relative discrepancy among nonzero saved scales was 6.636e-07.
The closest recorded distance-irrelevance value was 0.0902 from the
registered threshold of 0.4, well outside the numerical uncertainty measured here.

| Field | Compared | Maximum difference | Above tolerance |
|---|---:|---:|---:|
| `accuracy` | 246 | 0 | 0 |
| `argmax_agreement` | 246 | 0 | 0 |
| `calibrated_kl` | 246 | 5.812e-18 | 0 |
| `calibration_scale` | 246 | 0.0005291 | 146 |
| `centred_logit_fvu` | 246 | 5.551e-17 | 0 |
| `cka.mlp_post` | 246 | 3.331e-16 | 0 |
| `cka.resid_mid` | 246 | 3.664e-14 | 0 |
| `cka.resid_post` | 246 | 1.987e-14 | 0 |
| `distance_irrelevance` | 243 | 7.438e-15 | 0 |
| `embedding_spectrum_cosine` | 246 | 1.332e-15 | 0 |
| `gradient_symmetricity` | 243 | 0.0001661 | 23 |
| `gradient_symmetricity_fixed_attention` | 243 | 0.0001661 | 23 |
| `hs` | 246 | 3.849e-12 | 0 |
| `kl_out` | 246 | 1.388e-17 | 0 |
| `matched_attention_distance` | 246 | 5.551e-17 | 0 |
| `matched_neuron_corr` | 246 | 5.551e-16 | 0 |
| `procrustes.mlp_post` | 246 | 5.407e-13 | 0 |
| `procrustes.resid_mid` | 246 | 5.418e-14 | 0 |
| `procrustes.resid_post` | 246 | 6.173e-14 | 0 |
| `sites.mlp_post.completeness` | 246 | 4.111e-12 | 0 |
| `sites.mlp_post.harmonic` | 246 | 1.421e-11 | 0 |
| `sites.mlp_post.soundness` | 246 | 2.17e-11 | 0 |
| `sites.resid_mid.completeness` | 246 | 1.11e-16 | 0 |
| `sites.resid_mid.harmonic` | 246 | 2.045e-12 | 0 |
| `sites.resid_mid.soundness` | 246 | 3.014e-12 | 0 |
| `sites.resid_post.completeness` | 246 | 1.643e-14 | 0 |
| `sites.resid_post.harmonic` | 246 | 4.66e-12 | 0 |
| `sites.resid_post.soundness` | 246 | 7.998e-12 | 0 |
| `stitching_kl` | 246 | 6.661e-15 | 0 |
| `target_accuracy` | 246 | 0 | 0 |

## Sensitivity near zero

The [additional control](../../scripts/december/paired_gradients.py) examined the
23 submissions above tolerance for either gradient diagnostic.
For each, it compared ReLU derivative masks at the 100 sampled
triples used by the [original diagnostic](../../src/vmi/analysis/clock_pizza.py).
The CPU and CUDA programs differ in evaluation order and batch structure.
[PyTorch documents](https://docs.pytorch.org/docs/2.12/notes/numerical_accuracy.html)
why mathematically equivalent programs may round differently. Tiny changes at
zero can switch a ReLU derivative between zero and one.

[Mask comparison](../../results/december/numeric_gradients.json) found changes
in 23 of 23 cases. The maximum absolute preactivation
at a changed gate was 2.22e-16. Using the CPU masks in the independent
chain rule reduced the largest discrepancy in these flagged cases to 2.776e-17.
These secondary gradients are sensitive to implementation details. Neither
gradient enters HS, KL or the registered distance-irrelevance condition.

The [descriptive formula comparison](../../results/december/numeric_formula.json)
covered the same 246 submissions and 3 targets,
with 3 undefined submission fits. See the [fit rules](../paired/formula-diagnostic.md)
and [protocol](../paired/preregistration.md) for the distinction between output
agreement and evidence about a mechanism.

## Reproduction

Using the locked environment, the complete local submission archive in
`runs/paired` and the target and compiler archive below, run in order

```powershell
python -m scripts.december.paired_numeric --archive D:/AI/vmi-sim --device cuda
python -m scripts.december.paired_formula --archive D:/AI/vmi-sim --device cuda
python -m scripts.december.paired_gradients
python -m scripts.december.paired_numerics_report
```
