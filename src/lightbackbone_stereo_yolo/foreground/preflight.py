"""Freeze evidence without treating missing data, unknown drives or old runs as passes."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from importlib import metadata
import json
from pathlib import Path
import platform
import subprocess
import sys


ROLES = {"train", "selection", "calibration", "locked_test", "historical", "pressure"}
FORMAL_ROLES = {"train", "selection", "calibration", "locked_test"}


def file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_output_dir(project_root: Path, output_dir: Path) -> Path:
    root = project_root.resolve() / "outputs" / "foreground-stereo-ab-20261202"
    target = output_dir.resolve()
    # Resolve junctions/symlinks before the containment test.
    try:
        relative = target.relative_to(root.resolve())
    except ValueError:
        raise ValueError("output must be inside this checkout's run namespace") from None
    if not relative.parts:
        raise ValueError("output requires a distinct run id")
    return target


def audit_manifest(rows: list[dict]) -> dict:
    indices = {kind: defaultdict(list) for kind in ("frame", "drive", "decoded_image")}
    for index, row in enumerate(rows):
        if row.get("role") not in ROLES:
            raise ValueError("unknown data role")
        if not row.get("dataset") or not row.get("canonical_frame_id"):
            raise ValueError("dataset and canonical frame identity required")
        drive = row.get("drive_id")
        if drive is not None and (not isinstance(drive, str) or not drive or drive == "0"):
            raise ValueError("unknown drive must be null, never 0")
        if row.get("drive_status") == "verified" and drive is None:
            raise ValueError("verified drive requires an identity")
        indices["frame"][(row["dataset"], row["canonical_frame_id"])].append(index)
        if drive is not None:
            indices["drive"][drive].append(index)
        for digest in {row.get("left_decoded_sha256"), row.get("right_decoded_sha256")} - {None, ""}:
            indices["decoded_image"][digest].append(index)
    conflicts, historical = [], []
    for kind, groups in indices.items():
        for key, members in groups.items():
            roles = {rows[index]["role"] for index in members}
            if len(roles) > 1:
                entry = dict(kind=kind, identity=key, roles=sorted(roles), record_indices=members)
                # Any cross-role exposure involving a selection/training/formal set is material.
                (conflicts if roles & FORMAL_ROLES else historical).append(entry)
    locked = [row for row in rows if row["role"] == "locked_test"]
    return dict(records=len(rows), unknown_drive_records=sum(
                    row.get("drive_id") is None or row.get("drive_status") != "verified" for row in rows),
                missing_decoded_hash_records=sum(not row.get("left_decoded_sha256") for row in rows),
                locked_test_records=len(locked), conflicts=conflicts, historical_overlaps=historical,
                formal_independence_verified=bool(locked) and not conflicts and all(
                    row.get("drive_id") is not None and row.get("drive_status") == "verified"
                    and row.get("left_decoded_sha256") and row.get("right_decoded_sha256")
                    and row.get("pretraining_exposure") == "verified_unexposed"
                    for row in rows if row["role"] in FORMAL_ROLES))


def _git(root: Path, *args: str) -> str | None:
    result = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    return result.stdout.decode("utf-8", errors="replace").strip() if result.returncode == 0 else None


def source_manifest(root: Path) -> dict:
    files = {path.relative_to(root).as_posix(): file_sha256(path)
             for directory in ("src", "scripts", "tests")
             for path in sorted((root / directory).rglob("*.py"))}
    patch = _git(root, "diff", "--binary", "HEAD")
    return dict(head=_git(root, "rev-parse", "HEAD"), branch=_git(root, "branch", "--show-current"),
                status=_git(root, "status", "--porcelain"),
                tracked_patch_sha256=sha256((patch or "").encode()).hexdigest(),
                python_files=files,
                source_sha256=sha256(json.dumps(files, sort_keys=True).encode()).hexdigest())


def run_preflight(project_root: Path, config: dict, output_dir: Path) -> dict:
    root = project_root.resolve()
    output = checked_output_dir(root, output_dir)
    output.mkdir(parents=True, exist_ok=True)

    def resolve(path):
        value = Path(path)
        return value if value.is_absolute() else root / value

    manifest = resolve(config["manifest"])
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    overlap = audit_manifest(rows)
    weights, blockers = [], []
    for asset in config.get("weights", []):
        path = resolve(asset["path"])
        actual = file_sha256(path) if path.is_file() else None
        expected = asset.get("expected_sha256")
        verified = actual is not None and expected is not None and actual == expected
        weights.append(dict(asset, resolved_path=str(path), sha256=actual, verified=verified))
        if not verified:
            blockers.append(("weight_hash_mismatch:" if actual and expected else "weight_unfrozen:") + asset["id"])
    missing = sum(not resolve(row[view]).is_file() for row in rows for view in ("left", "right"))
    if missing:
        blockers.append("images_unavailable")
    if not any(asset["id"] == "official-n-seg" and asset["verified"] for asset in weights):
        blockers.append("official_frontend_unfrozen")
    if overlap["conflicts"]:
        blockers.append("data_role_overlap")
    blockers.append("REF_image_AA_not_run")
    versions = {}
    for name in ("torch", "torchvision", "timm", "numpy", "ultralytics", "pytest", "opencv-python"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    report = dict(status="failed" if any(x.startswith("weight_hash_mismatch") for x in blockers)
                  or overlap["conflicts"] else "incomplete", blockers=blockers,
                  missing_images=missing, records=len(rows),
                  formal_independence_verified=overlap["formal_independence_verified"],
                  runtime=dict(python=sys.version, executable=sys.executable,
                               platform=platform.platform(), packages=versions),
                  top_crop_px=0, contracts_version="foreground-disparity-v2",
                  model_inference_run=False, training_started=False)
    artifacts = {"source-manifest.json": source_manifest(root), "weights-manifest.json": weights,
                 "overlap-report.json": overlap, "preflight-report.json": report,
                 "run-config.json": config}
    for name, payload in artifacts.items():
        (output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "dataset-manifest.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return report
