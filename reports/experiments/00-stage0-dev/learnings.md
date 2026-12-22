# Learnings — Experiment 00 (Stage 0: Tooling and Smoke Tests on `dev`)

Concise index of stage-0 engineering and simulator learnings (full chronologically timestamped notes live in [../learnings.md](../learnings.md)):

- **Local LLM throughput & harness lessons:** Warm throughput measurement on memory-mapped MoE experts matters (cold page-in dropped speed to ~3.5 tok/s vs. 21.6 tok/s warm); unlimited thinking stalled OpenCode turns; switching to Qwen's coding preset (`presence_penalty = 0.0`) and a minimal bash-only harness (`src/vmi/simulator/harness.py`) removed protocol errors, but 4B–35B 4-bit local Qwen models still scored at chance (`≤ 2.44%`), triggering the preregistered fallback to Claude Haiku 5.5 (Amendment 2).
- **Explanation parity fix before freeze:** Clarified the Clock MLP neuron pre-activation form (`bias + A[cos(w_k a + φ) + cos(w_k b + φ)]`) after discovering the draft Pizza text was more explicit than the draft Clock text.
- **Float64 grading & compiler regularization:** Moved grading from float32 to float64 to match `selftest.py` and added light ridge regularization (`1e-8·tr(XᵀX)/d`) in `reference/compile.py` to prevent large cancelling weights from breaking accuracy.
- **Batch-width sensitivity in training:** Re-training two seeds together did not bitwise-match the 22-model published batch (`results/training/reproduction_check.json`), later investigated further in the December training replay.
