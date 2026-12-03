# Route B isolated experiment

The user explicitly prioritized B on 2026-12-03 and required mutual isolation from A. This is branch experiment/foreground-stereo-route-b-20261203 from common5046a1f, not A.

- Read docs/superpowers/plans/2026-12-03-route-b-execution.md and section8 of the approved original plan.
- All B writes including environments, caches, checkpoints, optimizer state and results must remain under this checkout's outputs/foreground-stereo-route-b-20261203/<run-id>/. Server root: /home/huangbining/reproduce/foreground-stereo-route-b-20261203.
- A/common/old worktrees, weights, outputs and environments are READ ONLY. No resetting, switching, stashing, global installs or A jobs. Never write through symlinks into protected locations. No shared writable cache or optimizer.
- Only explicit provenance-recorded reusable source copies may come from A; no A candidate weights or uncommitted state. Keep official pretrained hashes. Legacy source and original weights stay unchanged; no M1/Q1/rejected D2/B2 candidate adoption.
- Fixed full-native field, top_crop_px=0, fixed56/33-bin geometry; retain near/boundary/uncertain entire visible foreground. Far rejection OFF without calibrated risk.
- RB0 parity and frozen detector/BN must pass before RB1 updates. RB1 fixed endpoint2000, seed17, AdamW1e-4/wd1e-4, warmup100, clip10, effective4 RoIs; no supervision means no optimizer step. No historical checkpoint selection, automatic extensions or RB2.
- Tests prove mechanism, not accuracy. Historical unknown-drive data and busy shared GPU timing do not establish generalization or deployment acceptance.

Current status: RB0 and fixed2000-step RB1 are complete. Read docs/foreground-stereo/ROUTE_B_RESULTS_20261203.md and decision-b-20261203.json. Vehicle common-pixel quality improves, person EPE regresses; no deployment acceptance, RB2, export or board. A remains unchanged locally/server. Do not rerun this experiment or extend its budget under another name.

Latest user instruction authorized all feasible followup controls. Those are now complete; read docs/foreground-stereo/FOLLOWUP_RESULTS_20261203.md and decision-followup-20261203.json. P0 includes sealed A control copies and two full-stereo source checkpoints; neither updates A or B1. Two exact-output transfer controls are opt-in via --mask-metadata-batch and --skip-unused-left-transfer; original defaults remain. Do not extend training/reopen rejected probes or claim deployment acceptance from these shared-GPU data. All raw followup outputs are in B namespace.
