"""Download and pre-process all available datasets.

Runs ``cft download`` for every dataset that has a fetchable source, so a
subsequent benchmark does not pause on first use. Datasets are grouped by how
they are obtained:

  - Core (auto-download): UCI / ProPublica / synthetic. No extra setup.
  - Optional-dependency: Folktables (Census ACS) and the Fairlearn datasets;
    require the matching extra (``pip install -e '.[folktables]'`` /
    ``'.[fairlearn]'``).
  - Special-setup: MEPS needs a one-time manual download via AIF360 (the data
    cannot be redistributed); SUPPORT2 needs ``ucimlrepo`` or a local CSV.

The script is resilient: a dataset that fails (missing extra, no network, or
a manual-download-required dataset like MEPS) is reported and skipped rather
than aborting the whole run. Use ``--only`` / ``--skip`` to filter, and
``--force`` to rebuild processed parquet files from raw.

For acquisition detail (upstream URLs and any manual steps, including MEPS and
SUPPORT2), run ``python scripts/download_all.py --sources``.

Notes:
  - ``synthetic`` needs no download; it is included only to materialize a
    processed copy of the default scenario. Parameterized scenarios (e.g.
    ``proxy_sweep``) are generated on demand by the experiment scripts and are
    not pre-materialized here.
  - ``custom`` is intentionally excluded: it has no fixed source (you point it
    at your own train.csv/test.csv at run time).
  - The deprecated ``fairlearn_diabetes_hospital`` is excluded as a duplicate
    of ``diabetes_uci``.

Usage:
    python scripts/download_all.py
    python scripts/download_all.py --only adult compas support2
    python scripts/download_all.py --skip meps --force
    python scripts/download_all.py --list
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from typing import Dict, List, Tuple

# (dataset, group, note) -- group controls default inclusion & messaging.
CATALOG: List[Tuple[str, str, str]] = [
    ("adult", "core", "UCI census income"),
    ("compas", "core", "ProPublica recidivism"),
    ("german_credit", "core", "UCI credit risk"),
    ("diabetes_uci", "core", "UCI 130-US hospitals readmission"),
    ("heart_failure_clinical", "core", "UCI heart-failure mortality"),
    ("synthetic", "core", "generated; materializes default scenario"),
    ("folktables_acs_income", "optional", "needs .[folktables] + network"),
    ("folktables_acs_employment", "optional", "needs .[folktables] + network"),
    ("folktables_acs_health_insurance", "optional", "needs .[folktables] + network"),
    ("fairlearn_bank_marketing", "optional", "needs .[fairlearn]"),
    ("fairlearn_credit_card", "optional", "needs .[fairlearn]"),
    ("support2", "special", "needs ucimlrepo or local data/raw/support2/support2.csv"),
    ("meps", "special", "needs AIF360 + one-time MANUAL data download"),
]


# Per-dataset acquisition detail: where the data comes from, and any manual
# steps. Printed by `--sources`. URLs are the canonical upstream sources the
# loaders fetch from (or that you would download from for a manual/custom
# setup).
SOURCES: Dict[str, Dict[str, str]] = {
    "adult": {
        "source": "UCI Machine Learning Repository — Adult (Census Income)",
        "url": "https://archive.ics.uci.edu/dataset/2/adult",
        "fetch": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/",
        "manual": "Auto-downloaded. If the UCI mirror is unreachable, place "
                  "adult.data and adult.test under data/raw/adult/.",
    },
    "compas": {
        "source": "ProPublica COMPAS analysis",
        "url": "https://github.com/propublica/compas-analysis",
        "fetch": "https://raw.githubusercontent.com/propublica/compas-analysis/"
                 "master/compas-scores-two-years.csv",
        "manual": "Auto-downloaded from the ProPublica GitHub repo.",
    },
    "german_credit": {
        "source": "UCI — Statlog (German Credit Data)",
        "url": "https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data",
        "fetch": "https://raw.githubusercontent.com/selva86/datasets/master/GermanCredit.csv",
        "manual": "Auto-downloaded. Note: the default `personal_status_sex` "
                  "field does not recover individual sex; prefer "
                  "`sensitive_attr: age_group`.",
    },
    "diabetes_uci": {
        "source": "UCI — Diabetes 130-US Hospitals (1999–2008), Strack et al. 2014",
        "url": "https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008",
        "fetch": "https://archive.ics.uci.edu/static/public/296/"
                 "diabetes+130-us+hospitals+for+years+1999-2008.zip",
        "manual": "Auto-downloaded (zip). Splits are performed at patient level "
                  "to avoid repeat-encounter leakage.",
    },
    "heart_failure_clinical": {
        "source": "UCI — Heart Failure Clinical Records",
        "url": "https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records",
        "fetch": "https://archive.ics.uci.edu/static/public/519/"
                 "heart+failure+clinical+records.zip",
        "manual": "Auto-downloaded (zip).",
    },
    "synthetic": {
        "source": "Generated in-process (no download).",
        "url": "",
        "fetch": "",
        "manual": "Scenarios: spurious/causal/proxy/interaction/balanced/"
                  "imbalanced/structural_bias/multiclass/proxy_sweep.",
    },
    "folktables_acs_income": {
        "source": "Folktables / US Census ACS PUMS (Ding et al. 2021)",
        "url": "https://github.com/socialfoundations/folktables",
        "fetch": "Census ACS files, fetched by the folktables package.",
        "manual": "Requires `pip install -e '.[folktables]'` and network access. "
                  "Data is downloaded per (state, year) on first use.",
    },
    "folktables_acs_employment": {
        "source": "Folktables / US Census ACS PUMS (Ding et al. 2021)",
        "url": "https://github.com/socialfoundations/folktables",
        "fetch": "Census ACS files, fetched by the folktables package.",
        "manual": "Requires `pip install -e '.[folktables]'` and network access.",
    },
    "folktables_acs_health_insurance": {
        "source": "Folktables / US Census ACS PUMS (Ding et al. 2021)",
        "url": "https://github.com/socialfoundations/folktables",
        "fetch": "Census ACS files, fetched by the folktables package.",
        "manual": "Requires `pip install -e '.[folktables]'` and network access.",
    },
    "fairlearn_bank_marketing": {
        "source": "Fairlearn datasets (OpenML Bank Marketing)",
        "url": "https://fairlearn.org/main/user_guide/datasets.html",
        "fetch": "Fetched via the fairlearn package / OpenML.",
        "manual": "Requires `pip install -e '.[fairlearn]'`.",
    },
    "fairlearn_credit_card": {
        "source": "Fairlearn datasets (Default of Credit Card Clients)",
        "url": "https://fairlearn.org/main/user_guide/datasets.html",
        "fetch": "Fetched via the fairlearn package / OpenML.",
        "manual": "Requires `pip install -e '.[fairlearn]'`.",
    },
    "support2": {
        "source": "UCI — SUPPORT2 (hospitalized-patient survival prognosis)",
        "url": "https://archive.ics.uci.edu/dataset/880/support2",
        "fetch": "Fetched via `ucimlrepo` (fetch_ucirepo id=880).",
        "manual": "`pip install ucimlrepo` (needs network), OR download the CSV "
                  "from the UCI page and place it at "
                  "data/raw/support2/support2.csv.",
    },
    "meps": {
        "source": "Medical Expenditure Panel Survey (AHRQ), via AIF360",
        "url": "https://meps.ahrq.gov/mepsweb/data_stats/download_data_files.jsp",
        "fetch": "AIF360 MEPSDataset19/20/21 (panels 19/20/21 = 2015/2015/2016).",
        "manual": "MEPS cannot be redistributed. One-time manual step: run "
                  "AIF360's data-prep script and place h181.csv (panel 19), "
                  "h192.csv (panel 20), or h209.csv (panel 21) under the AIF360 "
                  "data folder (aif360/data/raw/meps/). AIF360 prints the exact "
                  "path and instructions on first use. See: "
                  "https://github.com/Trusted-AI/AIF360/blob/main/aif360/data/"
                  "raw/meps/README.md . Alternatively export a MEPS CSV yourself "
                  "and load it via the `custom` dataset.",
    },
    "custom": {
        "source": "Your own data (no download).",
        "url": "",
        "fetch": "",
        "manual": "Point `dataset.train_csv` (and optional `test_csv`) at your "
                  "files; name `sensitive_attr`/`label` (and `label_positive` "
                  "for non-0/1 labels). See docs/custom_datasets.md.",
    },
}


def _run_download(dataset: str, raw_dir: str, processed_dir: str, force: bool) -> Tuple[bool, str]:
    cmd = [sys.executable, "-m", "cft.cli", "download", "--dataset", dataset,
           "--raw-dir", raw_dir, "--processed-dir", processed_dir]
    if force:
        cmd.append("--force")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode == 0:
        return True, ""
    # Surface the most useful line of the error.
    tail = (proc.stderr or proc.stdout or "").strip().splitlines()
    reason = tail[-1] if tail else f"exit {proc.returncode}"
    return False, reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=None, help="Download only these datasets")
    ap.add_argument("--skip", nargs="+", default=None, help="Skip these datasets")
    ap.add_argument("--groups", nargs="+", default=["core", "optional", "special"],
                    choices=["core", "optional", "special"],
                    help="Which groups to include (default: all)")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--force", action="store_true", help="Rebuild processed parquet from raw")
    ap.add_argument("--list", action="store_true", help="List datasets and exit")
    ap.add_argument("--sources", action="store_true",
                    help="Print acquisition sources / URLs / manual steps and exit")
    args = ap.parse_args()

    if args.sources:
        catalog_names = [d for d, _, _ in CATALOG] + ["custom"]
        for ds in catalog_names:
            info = SOURCES.get(ds)
            if not info:
                continue
            print(f"\n{ds}")
            print(f"  source: {info['source']}")
            if info.get("url"):
                print(f"  page:   {info['url']}")
            if info.get("fetch"):
                print(f"  fetch:  {info['fetch']}")
            if info.get("manual"):
                # wrap the manual note at ~72 cols, but never split a URL token
                import textwrap
                wrapper = textwrap.TextWrapper(
                    width=72, break_long_words=False, break_on_hyphens=False
                )
                for i, line in enumerate(wrapper.wrap(info["manual"])):
                    prefix = "  manual: " if i == 0 else "          "
                    print(prefix + line)
        print()
        return

    if args.list:
        width = max(len(d) for d, _, _ in CATALOG)
        for ds, group, note in CATALOG:
            print(f"  {ds:<{width}}  [{group:<8}] {note}")
        return

    selected = [
        (ds, group, note) for ds, group, note in CATALOG
        if group in args.groups
        and (args.only is None or ds in args.only)
        and (args.skip is None or ds not in args.skip)
    ]
    if not selected:
        print("No datasets selected.")
        return

    results: Dict[str, Tuple[bool, str]] = {}
    for ds, group, note in selected:
        print(f"→ downloading {ds} ({note}) ...", flush=True)
        ok, reason = _run_download(ds, args.raw_dir, args.processed_dir, args.force)
        results[ds] = (ok, reason)
        print(f"  {'✓ done' if ok else '✗ skipped: ' + reason}")

    ok_list = [d for d, (s, _) in results.items() if s]
    fail_list = [(d, r) for d, (s, r) in results.items() if not s]
    print("\n=== summary ===")
    print(f"downloaded: {len(ok_list)}/{len(results)}  -> {', '.join(ok_list) if ok_list else '(none)'}")
    if fail_list:
        print("skipped / failed:")
        for d, r in fail_list:
            print(f"  - {d}: {r}")
        print("\nMEPS requires a one-time manual download (AIF360 prints instructions);")
        print("optional datasets need their extras (.[folktables] / .[fairlearn]).")
        print("These are expected skips, not errors -- the rest downloaded fine.")

    # Non-zero exit only if a *core* dataset failed (those should always work).
    core_failed = [d for d, _ in fail_list if any(d == c and g == "core" for c, g, _ in CATALOG)]
    sys.exit(1 if core_failed else 0)


if __name__ == "__main__":
    main()
