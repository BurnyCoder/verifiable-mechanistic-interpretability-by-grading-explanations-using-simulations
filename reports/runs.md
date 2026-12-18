# December run matrix

Both secondary cohorts and the primary cohort are closed. [Paired results](experiments/04-paired/experiment.md) · [Disposition of every session](../results/paired/adjudication.json) · [Archived submissions](https://huggingface.co/BurnyCoder/grading-explanations-by-simulation/tree/43857a830c8bb4b5ca1fae0a0dfa31941550b0b6/paired) · [Independent regrade](reviews/paired-numerics-2026-12-18.md). The historical third round remains postponed.

<!-- BEGIN collection -->
As of 2026-12-18 04:30 UTC, 240 of 240 assignments have a grade. 0 remain. Total recorded charges rounded up per request are USD 2.495765. Outstanding reservations are USD 0.00 against the USD 10 ceiling. Closed sessions account for 5.58 agent-hours. These are list-price estimates. Provider credits and discounts are outside the ledger. [Saved snapshot](../results/paired/collection.json) · [Collection incident](paired/incident.md)
<!-- END collection -->

The local RTX 5070 Laptop GPU is shared by the historical replay and scoring. Concurrent GPU memory usage was about 6.5 GiB during collection. The agent itself runs through the API. Per-session host RAM, CPU load and provider hardware costs were not instrumented.

[Historical matrix](planned-runs.md) · [Separate protocol](paired/preregistration.md) · [Individual assignments](paired/manifest.jsonl) · [Power and cost estimates](paired/power.json)

Both arms use Claude Haiku 5.5 with Claude Code, the original task-label feedback and the one-layer transformer. Every pair contains one session per arm. Amplitudes, counts and tools are common. The proposed computation changes from a complex product to midpoint angle doubling.

| Target | Clock planned | Pizza planned | Role |
|---|---:|---:|---|
| T0 | 40 | 40 | Primary |
| T1 | 40 | 40 | Secondary |
| T2 | 40 | 40 | Secondary |

Initial publication precedes collection. No replication results at registration. The USD 10 ceiling includes setup, retries and outstanding exposure. Agent time in the planning file is a serial estimate. Each cycle can run three independent pairs concurrently. Local GPU grading uses the same FP64 metric as the historical study. A [same-seed mismatch](../results/training/reproduction_check.json) triggered a separate [local reproduction](reviews/training-protocol-2026-12-18.md). The short check holds each network’s training set fixed and changes how many models train together. There is no API cost for this comparison. [PyTorch numerical accuracy](https://docs.pytorch.org/docs/main/notes/numerical_accuracy.html) explains why mathematically equivalent batched operations can differ.

Run `uv run --frozen python -m vmi.paired.run controls` for deterministic comparators. The separate `queue` action incurs API charges under the registered cap. Never delete or reset the study ledger. Use `report` for the offline paired analysis after compliance review.
