# Local RoI speed execution plan

Execution explicitly authorized, 2026-12-04. Work natively in this session. Spec: [approved design](approved-design.md). This is an isolated clone at 0721592; original experiments remain read only. All caches, assets and environments live in outputs/local-speed-20261204.

Latest scope: user excluded board execution. The executable non-board P0–P5 work is finished; see [results and stage checklist](NONBOARD_RESULTS_20261205.md) and [all21 stream cohorts](results/nonboard-evidence.md). Both Neck arms completed6000 updates, all24 checkpoints evaluated; TRT FP32/FP16 and opt8/opt18/builder3 executed, independent engineering controls and final PT/TRT600-frame combinations completed. Conditional aggregation-width training was not entered, with evidence-based decision recorded. Relevant regressions84 passed/1 skipped. No replacement of B1; no complete quality/speed acceptance claimed. Latest TRT mixed/exact18/diverse-heavy E2E P95=220.558/318.776/323.51ms; all600 frames per cohort delivered. Original files/weights preserved. Board remains excluded, not blocked work to retry.

## Tasks

1. Isolation: record old tracked-file and weight hashes; copy approved assets/environment; verify import origins and cache paths. No old working-tree edits or installs.
2. Measurement: test then implement `foreground/speed_stream.py`: `summarize_cohort(rows, arrivals, cutoff_s)` and `run_replay(items, callback, rate_hz)`. Tests in `tests/test_local_speed_stream.py` cover late completions, missing/errors, independent arrivals, duplicate timestamps, and service-vs-end-to-end distinction. Entire arrival cohort, not completion window.
3. Candidates: test then implement `foreground/speed_candidates.py` with `run_prefix(shared,image)` and `NeckLite.from_neck(neck)`. Test exact original-prefix parity, original model unchanged, deterministic approximate initialization and output geometry. No replacement of baseline defaults.
4. GPU P0: build isolated `scripts/profile_local_speed.py`, load copied/hash-verified B1, record actual W/shape/dtype, wall time and CUDA intervals. W1/3/5/10/18; W0 no enqueue. Compare TRT opt8 vsopt18 with other settings fixed and manifest-key engines. GPU server and Orin evidence separate.
5. Stream: freeze diverse mixed and heavy manifests, each5Hz/120s/600frames, keep all late samples and per-frame clock records, cutoff/final counts, drain and queue curve. Missing/error results cannot pass. Per-class quality and independent-window ledgers.
6. P1: measure dataflow/Mask/buffer/trim improvements independently; run relevant original regressions.
7. P2: same-budget old-neck control vs NeckLite, frozen YOLO/BN, max6000 updates each, eval500, diagnosis2000, authorized train split only. P2 report both sequence timings, real gains, gap150, next evidence and remaining budget. No arbitrary automatic stop threshold.
8. P3 only if measured evidence supports aggregation optimization; max6000 per arm, original32 vs24. No width/block/search grid.
9. P4/P5: combine verified changes, recheck quality and both actual Orin streams. Keep fastest original-quality and quantified tradeoff candidates separate. Recheck protected hashes and commit only this isolated implementation.

## Review focus

Never discard drain samples or failed IDs; do not infer queue stability from a single leftover frame; serviceP95 is not end-to-endP95. Frame caches single-use; N0 and24/25 chunks handled. All quality classes use EPE/D1/P95/coverage/near-object retention. No historical holdout checkpoint selection. Hardware access failures do not block independent local implementation; mark unmeasured results explicitly.
