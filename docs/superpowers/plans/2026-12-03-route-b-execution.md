# Route B isolated execution

**Goal:** Execute the already approved shared detection-backbone route B, preserving route A byte-for-byte.
**Spec:** `2026-12-02-stereo-foreground-route-a-b.md`, sections 8 and RB-0/RB-1/RB-2. The user's 2026-12-03 instruction explicitly prioritizes B; it does not establish that duplicate encoding is A's measured bottleneck.
**Architecture:** Use the same official YOLO26n-seg weights and full native-size letterbox as A. Run backbone nodes 0..10 separately for left and right; only the left continues through the original neck/Segment26 graph. Export stride4/8/16/32 features as explicit return values, without hooks. A new shared stereo neck projects stride4/8/16 features into 96 channels; retain fixed56 RoIs, 33 residual bins, common coarse matching, ledger and original-pixel disparity semantics.
**Tech Stack:** PyTorch 2.1, pinned Ultralytics 8.4.225, FP32, seed17. No dependency installation into A/common/old environments.

## Constraints and review focus

- B owns its branch, worktree, server root, venv, caches, optimizer, checkpoints and output namespace. A/common assets can only be copied or read. No A model updates, candidate mixing, or common-output writes.
- Full field of view, top_crop_px=0, no far rejection without calibrated risk, no removal of uncertain near instances.
- Detect accidental BN updates/in-place feature mutation; preserve complete original neck/prototype dependencies and one-to-one semantics.
- Zero-target and image-edge inputs retain graph/output identity; right image never executes detection neck/head.
- Empty-supervision batches do not step or increment effective updates. Loss is supervised original-pixel SmoothL1, not teacher-only fitting.
- Historical40/33/273 are excluded from training/selection. Unknown drive remains unknown. Missing trustworthy labels do not become negatives.
- Shared busy GPUs permit mechanism results only, not real-time acceptance. RB2 requires a separate evidence-based entry and budget.

## Tasks

- [x] Preserve A: record HEAD, status and SHA256 of tracked files and all A outputs locally and on server into B's snapshot directory. Recheck after runs.
- [x] RB0: test official versus split graph on actual pinned model; assert tensor/instance/mask parity, right backbone-only execution, immutable parameters/BN. Implement `shared_encoder.py` and explicit node manifest. Run fixed88 historical frontend cohort once, with synthetic blank/edge stress inputs separately.
- [x] Data preflight: inventory real stereo images/disparity/foreground labels; freeze training list and exclusions by image identity/hash and available drive provenance. If trusted object labels are insufficient, use verified SceneFlow dense stereo as the plan permits for generic stereo adaptation, retain its separate task identity and do not claim three-class validation.
- [x] RB1: test trainable stereo neck gradients, frozen detection graph/BN, skip-empty step. Implement `stereo_neck.py`, `route_b.py`, training and evaluation scripts. Fixed endpoint 2000 effective updates; AdamW lr1e-4 weight_decay1e-4, gradclip10, 100-update warmup, effective4 RoIs, seed17/shuffle. Save last endpoint only as chosen candidate; no historical metric selection and no automatic extension.
- [x] Validate selected candidate once on frozen historical40 using the same saved A reference, compare coverage/common pixels and retain all GT denominators. Check detection state/output unchanged after training. Run full pytest; audit A snapshots unchanged; commit code/report and retain raw artifacts in B.

Existing approved design supplies the implementation method; no new design approval is required for this execution breakdown. Stop and report actual failing gates rather than calling an untrained or unlabeled branch a validated result.

Completed RB0/RB1 at the registered endpoint. Results and failed/unverified acceptance gates: ../../foreground-stereo/ROUTE_B_RESULTS_20261203.md. RB2 remains conditional and not entered.
