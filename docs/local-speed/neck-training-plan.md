# Neck adaptation execution

Authorized approved-design.md §6. Execute natively; old experiments read only.

- [x] Add `speed_training.py` and `test_local_speed_training.py`; check effective-update validation schedule and real Lite gradients, fresh optimizer and parent immutability.
- [x] Create `train_local_speed_neck.py` from the owning B1 trainer, preserving seed17 frame/instance shuffle, groups4 cyclic tail fill, nonoccluded foreground SmoothL1, AdamW1e-4, warmup100, clip10. Initialize both arms from immutable B1; Lite only changes Neck parameterization. Frozen YOLO/BN.
- [ ] Run control and Lite sequentially, max6000 effective updates each; validate and retain checkpoints every500, inspect2000. New outputs only. Regenerate frozen-feature caches separately; no old optimizer/cache reuse.
- [ ] Record exact frozen detector digest and full raw detector probe before/after. Check parent hashes, real steps and new arch_id in all checkpoints.
- [ ] Every500 validation is internal32 GT-RoI nonoccluded capacity, all/near10m by original category group; NOT automatic coverage or final quality. Historical40/33/273 unused. Retain all checkpoints; fixed6000 endpoint is a diagnostic endpoint, not an automatically accepted model. No seed/grid expansion.
- [ ] Full automatic internal32 per-class coverage/near retention/common and own EPE/D1/P95, contamination and depth evaluation against B1 must follow before selecting any candidate. Selection: only original-quality candidates eligible; minimize equal-class mean common near EPE, then all-distance EPE, then D1, then earlier step; missing class evidence remains unverified. No output replaces B1 automatically.
- [ ] P2 reassessment and Orin timings remain separate; no blocking all training on missing board access. Runtime failure stops that arm, records traceback and proceeds with the independent other arm.
