from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate summary tables and plots")
    parser.add_argument("--results", default="outputs/results.csv")
    parser.add_argument("--agg", default="outputs/results_agg.csv")
    parser.add_argument("--plots-dir", default="outputs/plots")
    args = parser.parse_args()

    Path(args.plots_dir).mkdir(parents=True, exist_ok=True)

    subprocess.check_call(
        [
            "python",
            "-m",
            "cft.cli",
            "summarize",
            "--outputs",
            "outputs/runs",
            "--out",
            args.results,
            "--aggregate-out",
            args.agg,
        ]
    )

    subprocess.check_call(
        [
            "python",
            "scripts/pub/plot_results.py",
            "--results",
            args.results,
            "--outdir",
            str(Path(args.plots_dir) / "static"),
        ]
    )

    subprocess.check_call(
        [
            "python",
            "scripts/pub/plot_tradeoffs.py",
            "--results",
            args.results,
            "--outdir",
            str(Path(args.plots_dir) / "tradeoffs"),
        ]
    )


if __name__ == "__main__":
    main()
