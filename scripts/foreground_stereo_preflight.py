"""Read-only asset and data-role preflight; exit 2 means prerequisites are incomplete."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lightbackbone_stereo_yolo.foreground.preflight import run_preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run_preflight(ROOT, json.loads(args.config.read_text(encoding="utf-8-sig")), args.output_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "pass" else 1 if report["status"] == "failed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
