"""Export recorded native MTP calibration into auditable planning inputs (CPU)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coreflow_mtp.profiler.mtp import export_capacity_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = export_capacity_plan(args.plan, args.output)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Exported {len(result['capacity_table']['records'])} conditional capacity rows to {args.output}")


if __name__ == "__main__":
    main()
