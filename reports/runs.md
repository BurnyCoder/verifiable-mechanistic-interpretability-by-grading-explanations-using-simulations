# December run matrix

[Historical matrix](planned-runs.md) · [Separate protocol](paired/preregistration.md) · [Individual assignments](paired/manifest.jsonl) · [Power and cost estimates](paired/power.json)

Both arms use Claude Haiku 5.5 with Claude Code, the original task-label feedback and the one-layer transformer. Every pair contains one session per arm. Amplitudes, counts and tools are common. The proposed computation changes from a complex product to midpoint angle doubling.

| Target | Clock planned | Pizza planned | Role |
|---|---:|---:|---|
| T0 | 40 | 40 | Primary |
| T1 | 40 | 40 | Secondary |
| T2 | 40 | 40 | Secondary |

Initial publication precedes collection. No replication results at registration. The USD 10 ceiling includes setup, retries and outstanding exposure. Agent time in the planning file is a serial estimate. Each cycle can run three independent pairs concurrently. Local GPU grading uses the same FP64 metric as the historical study. There are no scheduled new training jobs. Only a discrepancy implicating a training recipe can trigger targeted reproduction.

Run `uv run --frozen python -m vmi.paired.run controls` for deterministic comparators. The separate `queue` action incurs API charges under the registered cap. Never delete or reset the study ledger. Use `report` for the offline paired analysis after compliance review.
