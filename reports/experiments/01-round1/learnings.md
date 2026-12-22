# Learnings — Experiment 01 (Round 1: $N = 1$ Pilot Across All Stages)

Concise index of Round 1 learnings (full chronologically timestamped notes live in [../learnings.md](../learnings.md)):

- **Linux `AF_UNIX` path-length limit:** A 108-byte socket path failed the first `E3-noselftest` run (`OSError: AF_UNIX path too long`); resolved by hashing sandbox socket directories to `~/vmi-sim/k/<16-char md5>/llm.sock` and separating infrastructure failures from agent failures by a mechanical rule.
- **Published-frequency recall (`T-paper` vs. `T0`):** When given algorithm-only text (`E1`), the simulator hard-coded Nanda et al.'s published frequencies `{14, 35, 41, 42, 52}`. Re-grading the identical weights against `T0` vs. `T-paper` (target swap) proved that weights-blind is not knowledge-blind and validated the necessity of unpublished targets (`T0`–`T2`) and a post-freeze held-out target (`T-new`).
- **Capability floor on small local models:** All five completed 4-bit Qwen3.5-4B/9B runs built constant-output networks (`accuracy = 1/113`, `HS = 0.000`), leading to stopping the local capability grid (Deviation 5) and leaving H5's capability trend and H6 untestable.
