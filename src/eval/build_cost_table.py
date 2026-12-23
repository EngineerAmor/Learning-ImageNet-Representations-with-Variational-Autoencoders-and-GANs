"""Build Milestone 2 Table 2.6 (Compute Cost of Every Model Across Both Milestones) from `results/runs/*.json`."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate Table 2.6 (cost summary across M1 & M2).")
    p.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    p.add_argument("--output", type=Path, default=Path("results/table_2_6.csv"))
    args = p.parse_args(argv)

    fields = ["run_id", "milestone", "status", "n_params", "time_s", "peak_gpu_mb", "inference_or_gen_ms", "gpu"]
    rows = []
    for jp in sorted(args.runs_dir.glob("*.json")):
        rec = json.loads(jp.read_text(encoding="utf-8"))
        rid = str(rec.get("run_id", jp.stem))
        milestone = "M2" if rid.startswith("m2_") else "M1"
        rows.append(
            {
                "run_id": rid,
                "milestone": milestone,
                "status": rec.get("status", ""),
                "n_params": rec.get("n_params", ""),
                "time_s": f"{float(rec.get('time_s', 0.0)):.1f}" if rec.get("time_s") is not None else "",
                "peak_gpu_mb": f"{float(rec.get('peak_gpu_mb', 0.0)):.1f}" if rec.get("peak_gpu_mb") is not None else "",
                "inference_or_gen_ms": f"{float(rec['inference_ms_per_image']):.4f}" if rec.get("inference_ms_per_image") is not None else "",
                "gpu": rec.get("gpu", ""),
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} run(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
