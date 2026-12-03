# B remaining validation execution plan

**Goal:** Finish all currently feasible missing controls and diagnoses while preserving A and the selected B1 endpoint.
**Spec:** User's latest instruction plus original A/B plan sections9,10,11 and P0/PERF-LOCAL/P1.
**Architecture:** Add read-only diagnostics and independent control runners in B. A-control code is an explicit copy of sealed A, used solely as a comparison arm with no A writes. Full-LightStereo is a separate control with original weight/config/source hashes. All results go into fresh B run IDs; no optimizer resumes or automatic extension of rejected experiments.
**Tech Stack:** Existing dedicated B environment, FP32, fixed native full field, seed17 where relevant.

## Checks and budget

- [x] Capture current A/B/source/endpoint hashes, available full-LightStereo configuration/weight and runtime provenance. Reject silently partial loads and unknown package graphs.
- [x] Diagnose saved40 stage failures and signed error per class/depth/ROI support; use exact saved masks where available. Preserve all denominators and separate no discovery/mask/no matching/projection failures. No threshold sweep or historical checkpoint selection.
- [x] Run B automatic pipeline once on internal32, including its labeled two-wheelers; report foreground and depth coverage/error with nonoccluded and all valid GT distinguished. Keep rider separate. No promotion to locked/independent test.
- [x] Run same-device alternating A-control/B1/full-LightStereo on fixed40 once, with warmups, full frontend cost, module spans, actual windows and arrays. Reuse saved A/B arrays for parity. Cap this control at40 pairs, no performance parameter grid. Full model keeps its configured maximum disparity; out-of-range GT stays in the denominator and is separately counted.
- [x] Profile one preregistered low/medium/high load frame each, recording CPU/CUDA cost and transfer/synchronization. CUDA event spans on shared GPU are not exclusive kernel times. No sum of component P95s.
- [x] Only if a measured pure implementation bottleneck has an exact-output remedy, add failing tests, change one implementation factor, verify arrays/IDs/windows/support on fixed40 and alternate within-session before adopting. No candidate count, precision, grid or search reduction.
- [x] Audit RB2 frontend-supervision availability. If incomplete labels or teacher/loss definitions remain unresolved, record the concrete unmet gate; do not invent negatives or unfreeze on stereo-only labels. P1 export/board/queued acceptance stays contingent on quality/data and actual idle hardware.
- [x] Full tests, immutable A/B1 hashes, raw artifacts, final coverage matrix and continuation instructions. No claim that blocked conditional phases passed.

Known review risks: raw KITTI class/group regions versus explicit instances; near-point depth versus old median-near IDs; prototype masks versus reliable correspondence; GT-RoI capacity versus automatic proposals; unmatched predictions with incomplete labels; fixed search support versus saturated full-model disparity; hardware contention versus actual software speedup.

This is an execution breakdown of the user-approved design and the explicit request to finish feasible work, not a request for new approval.

Completed bounded feasible checks. One additional fixed SceneFlow-labeled weight control resolved a newly found provenance confound; no additional training. Conditional RB2/P1 gates remain failed/unverified, as recorded in ../../foreground-stereo/FOLLOWUP_RESULTS_20261203.md.
