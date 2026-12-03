from __future__ import annotations

import subprocess


def main() -> None:
    subprocess.check_call(
        [
            "python",
            "-m",
            "cft.cli",
            "summarize",
            "--outputs",
            "outputs/runs",
            "--out",
            "outputs/results.csv",
            "--aggregate-out",
            "outputs/results_agg.csv",
        ]
    )


if __name__ == "__main__":
    main()
