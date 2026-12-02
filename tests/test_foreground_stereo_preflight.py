"""Catch leakage, unknown-drive erasure and writes into old experiment trees."""
import sys
import json
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def test_manifest_audit_retains_unknown_and_detects_all_overlap_keys():
    from lightbackbone_stereo_yolo.foreground.preflight import audit_manifest
    rows = [
        dict(dataset="stereo", canonical_frame_id="a", role="train", drive_id="drive1",
             drive_status="verified", left_decoded_sha256="same"),
        dict(dataset="stereo", canonical_frame_id="b", role="locked_test", drive_id="drive1",
             drive_status="verified", left_decoded_sha256="same"),
        dict(dataset="stereo", canonical_frame_id="a", role="selection", drive_id=None,
             drive_status="unknown", left_decoded_sha256=None),
    ]
    report = audit_manifest(rows)
    assert report["records"] == 3
    assert report["unknown_drive_records"] == 1
    assert report["missing_decoded_hash_records"] == 1
    assert {x["kind"] for x in report["conflicts"]} == {"drive", "frame", "decoded_image"}
    assert report["formal_independence_verified"] is False


def test_historical_pressure_overlap_is_reported_without_fabricating_formal_set():
    from lightbackbone_stereo_yolo.foreground.preflight import audit_manifest
    rows = [dict(dataset="stereo", canonical_frame_id="a", role=role, drive_id=None,
                 drive_status="drive_unknown_historical", left_decoded_sha256=None)
            for role in ("historical", "pressure")]
    report = audit_manifest(rows)
    assert report["conflicts"] == []
    assert len(report["historical_overlaps"]) == 1
    assert report["formal_independence_verified"] is False
    assert report["locked_test_records"] == 0


@pytest.mark.parametrize("change", [{"role": "independent"}, {"drive_id": 0},
                                    {"drive_status": "verified", "drive_id": None}])
def test_invalid_manifest_cannot_erase_unknown_or_invent_data_roles(change):
    from lightbackbone_stereo_yolo.foreground.preflight import audit_manifest
    row = dict(dataset="stereo", canonical_frame_id="a", role="historical", drive_id=None,
               drive_status="unknown", left_decoded_sha256=None)
    row.update(change)
    with pytest.raises(ValueError):
        audit_manifest([row])


def test_output_guard_accepts_only_a_run_below_own_output_namespace(tmp_path):
    from lightbackbone_stereo_yolo.foreground.preflight import checked_output_dir
    root = tmp_path / "new"
    root.mkdir()
    good = root / "outputs/foreground-stereo-ab-20261202/run1"
    assert checked_output_dir(root, good) == good.resolve()
    for bad in (root / "models", tmp_path / "old/outputs/foreground-stereo-ab-20261202/run1",
                root / "outputs/foreground-stereo-ab-20261202", good / "../../../../old"):
        with pytest.raises(ValueError):
            checked_output_dir(root, bad)


def test_preflight_freezes_assets_and_fails_closed_on_weight_mismatch(tmp_path):
    from lightbackbone_stereo_yolo.foreground.preflight import run_preflight
    root = tmp_path / "project"
    root.mkdir()
    (root / "reference.pt").write_bytes(b"abc")
    manifest = root / "manifest.jsonl"
    manifest.write_text(json.dumps(dict(dataset="stereo", canonical_frame_id="a", role="historical",
        drive_id=None, drive_status="unknown", left_decoded_sha256=None,
        left="missing.png", right="missing-right.png")) + "\n", encoding="utf-8")
    config = dict(manifest=str(manifest), weights=[dict(id="REF-050", path="reference.pt",
        expected_sha256="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")])
    output = root / "outputs/foreground-stereo-ab-20261202/run1"
    report = run_preflight(root, config, output)
    assert report["status"] == "incomplete"
    assert report["missing_images"] == 2
    assert json.loads((output / "weights-manifest.json").read_text())[0]["verified"] is True
    assert (output / "dataset-manifest.jsonl").read_text().count("canonical_frame_id") == 1
    config["weights"][0]["expected_sha256"] = "0" * 64
    report = run_preflight(root, config, output / "bad")
    assert report["status"] == "failed"
    assert any("weight_hash_mismatch" in x for x in report["blockers"])


def test_right_image_leakage_and_unknown_drive_status_prevent_independence():
    from lightbackbone_stereo_yolo.foreground.preflight import audit_manifest
    rows = [dict(dataset="stereo", canonical_frame_id=name, role=role, drive_id=name,
                 drive_status="unknown", left_decoded_sha256=name,
                 right_decoded_sha256="same-right", pretraining_exposure="verified_unexposed")
            for name, role in (("a", "train"), ("b", "locked_test"))]
    report = audit_manifest(rows)
    assert any(x["kind"] == "decoded_image" for x in report["conflicts"])
    assert report["unknown_drive_records"] == 2
    assert report["formal_independence_verified"] is False
