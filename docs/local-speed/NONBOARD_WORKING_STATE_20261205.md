# Non-board execution working state — 2026-12-05

> Superseded working note: all queued jobs below have ended. Read [final non-board results](NONBOARD_RESULTS_20261205.md) and its stage checklist; do not relaunch or interpret the old waiting/running notes as current state. Both final PT and TRT combinations completed, no board work performed, no B1 replacement.

User scope: finish all authorized MD work except Orin/board execution. Do not end at launch or call unfinished jobs complete. Native execution only (AGENTS.md); original A/B/sprint code/weights/environments remain read only. No new training budget/grid expansion. Both Neck arms already completed6000 each.

## Access and paths

Local checkout is this isolated clone. Server root `/home/huangbining/reproduce/local-speed-20261204`; all artifacts under its `outputs/local-speed-20261204`. SSH account huangbining@10.23.10.237, strict task known_hosts and existing ed25519 private key in user .ssh. Operational helper `outputs/local-speed-20261204/isolation/server_request.py` uses Paramiko in memory; never print/copy keys or alter ACLs.

Call task wrapper `scripts/local_speed_python.ps1` with `-PythonArguments @(...)` for dash arguments. SSH helper invocation takes a request JSON; uploads/downloads restricted to the new namespace. Network/key reads have used exec_command require_escalated, within existing authorization. Do not retry MobaXterm app control.

Server dependencies: original task environment has Torch2.1.2/CUDA11.8, Ultralytics8.4.225, Python3.8.20; reads existing dependencies only. New `trt-environment` installed TensorRT10.3.0, ONNX1.16.2 and CUDA runtime12.9.79 locally, no global/original installs. Pip/cache/tmp all redirected. RTX6000Ada is shared. Library/model startup repeatedly takes several minutes of disk I/O wait, separate from measured service.

## Completed this phase

- Strict `speed_loading.py` validates parent813be61…/arch/real steps/frozen detector before strict state loading, without weakening old RouteB loader.
- `automatic-evaluation-001`: all24 checkpoints (12 per arm) evaluated on internal32 automatic pipeline. Status complete/returncode0; all raw CPU results/trace saved per checkpoint. No candidate accepted. Source role and drive limitations remain explicit.
- `adapted-paired-001`: B1/control6000/Lite6000 same engineering controls, 24 rounds per each of3 real frames. Raw outputs and actual windows retained.
- `grouped-mask-paired-001`: internal32, 384 pairs, all exact. Slower overall (baseline P50/P95 36.378/85.729ms vs grouped37.514/99.956ms). Leave grouped optional/off.
- Empty-frame opt-in skip clears pending cache before unused right transfer/stereo. Original default unchanged.
- First `server-streams-001`: all9 arrival-cohort diagnostics completed,600 each, zero frame errors. Mixed internal32; repeated original heavy source; diverse natural heavy. Heavy discovery uses train RGB only, not GT/checkpoint selection, selects000087/000090/000091 with B1 W20/19/19. Actual windows never capped. Complete raw clocks/window counts retained; final repeats below also retain all full CPU tensors.

First nine whole-cohort P95 (ms): B1 mixed125.395/single139.654/diverse121.94; control130.95/120.54/118.82; Lite115.45/120.97/121.95. Single source is W18 only for B1, control W20 and Lite W19; do not call all three exact-W18 tests. All shared-server, not Orin; serial rounds do not establish architecture speedup. Service maxima include long spikes, report them.

## Active bounded queue (read actual states, not this snapshot)

1. `automatic-evaluation-status.json` supervisor2520491: complete.
2. `server-checks-status.json` supervisor2786927: complete. Driver ran paired, Mask and9 streams sequentially.
3. `trt-setup-status.json`: complete, installation returncode0.
4. `trt-checks-status.json` supervisor2981882: starts after2+3. Log `trt-checks.log`; output `server-trt-001`. Exports B1 graphs, builds FP32/FP16 full3graphs, FP32 idisp opt18 and builder3 controls; W1/3/5/10/18 real bank, synthetic0/24/25/49 integrity, full-frame three-backend pairing, automatic internal32 GT comparison, then byte-transfer pair. Runtime source own `speed_trt.py`, not the untouched backup.
5. `byte-checks-status.json` supervisor3871572: waits2+4. Reuses fully completed byte diagnostic at `server-trt-001/byte-transfer-paired/result.json` (must384 pairs), or runs independent `byte-transfer-paired-001` in original task env if TRT failed. Thus a TRT failure cannot stop this independent optimization.
6. `final-server-streams-status.json` supervisor4065110: waits5. Initial4044354 failed deployment-hash check because latest helper was missing; uploaded helper and verified restart, status waiting. No GPU job from failed launch. Final output `final-server-streams-001`, log `final-server-streams.log`. B1+Lite only, each3 modes600 frames, all CPU result tensors/trace saved after timing. Byte preparation enabled only if exact384 pairs plus lower paired mean and P95; record `final-server-input-selection.json`. Still no checkpoint replaces B1.

Supervisor scripts/manifests/launch/status requests live only in task `outputs/.../deploy` and `isolation`. Do not relaunch existing run directories; inspect failures and use a new numbered run. GPU jobs ordered to avoid this task's own interference. TRT driver can fail on a builder/API issue; inspect full traceback and finish remaining independent checks rather than calling them done.

## Quality facts to preserve

Reports downloaded locally under `server-evidence/automatic-evaluation-001/`: result plus control3000/control6000/Lite6000. Baseline CPU raw32 also downloaded. All24 have some all-GT metric regressions; control3000 has one (own near vehicle P95). Missing support distinguishes person near (GT0) and bikes near (GT4, baseline delivered0).

Lite6000 automatic vehicle all-GT coverage93.574→93.742%, own EPE2.0676→2.1313px; near95.291→95.917%, own EPE4.658→4.9465 and P9518.043→23.2605px. Common vehicle EPE improves2.0676→1.9809; common near4.658→4.3915, P9518.043→17.3665. New690 all/655 near pixels have EPE86.13/89.40px. All new pixels lie outside disp_noc support. Do not describe that as improved visible coverage.

On nonoccluded vehicle support coverage unchanged94.084%; Lite EPE1.2331→1.1734 and D13.986→2.943%, but depth MAE0.6685→0.6735m and depth P952.0099→2.0995m. Full automatic quality differs substantially from GT-RoI capacity. Person all has only3 covered/743 GT pixels (0.4%); insufficient for strong class accuracy conclusions. Near person/bike unsupported as above. No aggregate vehicle improvement offsets other classes or depth-tail regression.

`neighbor_pixels` in initial automatic JSON counts label>0; do not call group/unlabeled regions certified false positives. If reporting contamination, recompute using explicit other instance IDs; outside verified instances remains reference_unknown.

## Implemented optional paths and checks

- `speed_masks.py`: groups only equal compact sizes; coordinates/threshold unchanged, exact GPU pairs but slower, off.
- `speed_transfer.py`: immutable CPU-normalization256-value lookup uploaded once; byte H2D, GPU gather, preserves input memory layout and CUDA event readiness across streams. CPU all256-values test passed. GPU384 pairs still pending5/4. No precision compromise intended; fall back if parity fails.
- `speed_trt.py`: copied/adapted read-only backup, Python3.8 zip compatibility and Torch2.1 export signature fixed; right0–6 exports exactly four consumed matching outputs. No fake C5. Left detection complete. Receipt checks engine/source/device/TRT version, configure checks route weights. Fresh output buffers, serialized context access, no chunk alias reuse. Zero-window head skips enqueue;24/25/49 CPU integrity and graph numerical tests pass. GPU tests pending4. Do not modify this module once engines are built without rebuilding new engines; source hash deliberately invalidates cache.
- `speed_queue_audit.py`: tail backlog separated from strictly increasing sampled half-window logical backlog and matching interval throughput. Diagnostics never substitute for arrival-cohort P95.

Last broad regression was66 passed/1 skipped before adding Mask/queue/transfer/TRT receipt tests; rerun relevant suite at end, save XML. Code committed in isolated branch, outputs ignored, no pushes.

## Finish before final response

- Follow4–6 to completion, fix reproducible failures; do not leave at queued/initializing.
- Download all small results/protocols and summaries. Keep large raw tensors/engines on server with links/paths. Retain completed failures.
- Aggregate precise quality/coverage/common/own/depth/unknown support, actual window ledgers and queue audit; distinguish all-GT versus nonoccluded.
- P0 costs: synchronized non-overlapping host wrappers in server attribution, delivery/unexplained residual explicitly labeled, not P50 subtraction. Instrumented wall is not normal latency. Give evidence-based next bucket targets, not fabricated135ms/222ms savings.
- P2 reassessment table: three models, both sequence results and extra diverse heavy, actual speed evidence, quality tradeoffs, remaining budgets. No automatic stop/60ms/20ms rule.
- P3 is conditional: use actual operator/TRT/critical-path evidence to decide whether width24 training is justified. Do not spend extra12000 automatically or claim Orin target proved from server.
- Complete non-board P1/P4/P5 report with successes and rejected candidates. No silent precision/coverage compromise. Orin hardware metrics excluded, label clearly.
- Recheck old local762 tracked files/HEAD/status and original weights using existing isolation scripts; server637 sources using verify_server.py, all outputs new only. Final source hashes/deployment and git diff checks, commit docs only in clone.
- Update EXECUTION.md plus a concise non-board results/report/checklist. Current old top sections are historical, not latest status. No memory file changes.
