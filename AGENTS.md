# Foreground stereo A/B: isolated experiment workspace

This checkout is the new foreground-disparity A/B project. Read `docs/foreground-stereo/ISOLATION.md`, the approved A/B plan, and `docs/foreground-stereo/experiment-registry.json` before proposing work.

- Base source: `4c9ae23155b6b683f5bf560db2fe34ee4dc4eb72`; branch: `experiment/foreground-stereo-ab-20261202`.
- Old worktrees, their uncommitted files, original checkpoints and reports are read-only evidence. Do not edit, reset, clean, stash, switch, commit or launch jobs in those checkouts.
- Do not merge/cherry-pick M1 (`52bde79`), Q1 (`04cf6d0`) or D2/B2/other candidate changes into this branch without a separately explained comparison. Historical assets in this checkout are references, not adopted candidates.
- Original `.pt`/`.pth` assets under `models/` and `outputs/v2-050/formal/` are immutable references. Do not resume an optimizer from `best_r2.pt`, overwrite these files, or use rejected candidates as a new baseline.
- New run outputs, downloaded models, exports and caches must resolve within this checkout's `outputs/foreground-stereo-ab-20261202/<run-id>/`. Use a separate virtual environment; do not install into or modify old environments.
- Reuse existing results before executing anything. Registry entries marked `reuse_only` or `closed` must not be rerun under a new name. A baseline A/A, changed device/runtime or missing controlled comparison must identify the precise evidentiary gap and distinct protocol before it can be treated as necessary validation.
- The original setup authorized isolation/documentation only. The user subsequently explicitly instructed execution of the approved Markdown plan in this chat. Execute its dependency and conditional gates; see `docs/foreground-stereo/EXECUTION.md` for actual progress and missing runtime inputs. Setup itself remains no evidence of model quality or performance.
- Preserve full input field of view: `top_crop_px=0`. Do not add top/sky cropping. Near, crossing-10m and uncertain instances are retained; the whole visible foreground can be output. Do not silently drop them for a deadline.
- No claim of zero false positives, complete near-range recall or real-time performance follows from creating this workspace or passing structural checks.
- Git worktrees share object/ref storage, but have separate checked-out files, index and branch. Never change global Git configuration or old branch refs as part of this project.

Current execution state: the common contracts/coarse matcher are implemented here. Route A is implemented in the separate `experiment/foreground-stereo-route-a-20261203` worktree and has completed the 40-frame mechanism probe; its quality/data/speed gates do not establish a deployment candidate. Route B, training, export and board acceptance have not started. Read `docs/foreground-stereo/EXECUTION.md` and its linked Route A result before new work. Legacy model files originally equal the base snapshot and remain unchanged; passing structural checks is not a new method's accuracy or deployment proof.
