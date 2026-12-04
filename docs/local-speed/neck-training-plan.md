# Neck adaptation execution

Authorized approved-design.md §6. Execute natively; old experiments read only.

- [x] Add `speed_training.py` and `test_local_speed_training.py`; check effective-update validation schedule and real Lite gradients, fresh optimizer and parent immutability.
- [x] Create `train_local_speed_neck.py` from the owning B1 trainer, preserving seed17 frame/instance shuffle, groups4 cyclic tail fill, nonoccluded foreground SmoothL1, AdamW1e-4, warmup100, clip10. Initialize both arms from immutable B1; Lite only changes Neck parameterization. Frozen YOLO/BN.
- [x] Run control and Lite sequentially, max6000 effective updates each; validate and retain checkpoints every500, inspect2000. New outputs only. Regenerate frozen-feature caches separately; no old optimizer/cache reuse.
- [x] Record exact frozen detector digest and full raw detector probe before/after. Check parent hashes, real steps and new arch_id in all checkpoints.
- [x] Every500 validation is internal32 GT-RoI nonoccluded capacity, all/near10m by original category group; NOT automatic coverage or final quality. Historical40/33/273 unused. Retain all checkpoints; fixed6000 endpoint is a diagnostic endpoint, not an automatically accepted model. No seed/grid expansion.
- [x] Full automatic internal32 per-class coverage/near retention/common and own EPE/D1/P95, contamination and depth evaluation against B1. All24 evaluated; none qualifies for complete acceptance. Selection rule unchanged: missing class evidence remains unverified; no output replaces B1 automatically.
- [x] P2 reassessment recorded in NONBOARD_RESULTS_20261205.md. Orin excluded by the latest user request. Both arms completed; no pending training job.
