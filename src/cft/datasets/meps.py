"""MEPS (Medical Expenditure Panel Survey) loader.

MEPS is the standard health-domain fairness benchmark: predict whether a
person is a high healthcare *utilizer* from demographic and health-status
features, with race as the sensitive attribute. Panels 19-21 correspond to
AIF360's ``MEPSDataset19/20/21``.

Primary path uses AIF360's bundled loader (already an optional dependency
of this project via the ``[aif360]`` extra). Because AIF360 cannot
redistribute the raw MEPS data, the first use may require a one-time manual
download; AIF360 prints the exact instructions and expected file location.
As a fallback, if you have exported a MEPS CSV yourself you can point the
``custom`` loader at it instead.

Sensitive attribute: ``RACE`` (White vs non-White, per the AIF360
convention). Label: ``UTILIZATION`` (high vs low utilizer).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from cft.datasets._frame_split import split_frame
from cft.datasets.base import DatasetSplit

_PANELS = {"19": "MEPSDataset19", "20": "MEPSDataset20", "21": "MEPSDataset21"}


def workspace_meps_file(raw_dir, panel="19"):
    """Prepare original AHRQ data locally without writing dependency-owned files."""
    import hashlib
    import io
    import json
    import zipfile
    import requests
    number = {"19": "181", "20": "181", "21": "192"}[str(panel)]
    path = Path(raw_dir) / "meps" / f"h{number}.csv"
    if not path.exists():
        url = f"https://meps.ahrq.gov/mepsweb/data_files/pufs/h{number}ssp.zip"
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            files = [name for name in archive.namelist() if name.lower().endswith((".ssp", ".xpt"))]
            if len(files) != 1:
                raise ValueError("Expected one AHRQ SAS transport source")
            frame = pd.read_sas(io.BytesIO(archive.read(files[0])), format="xport", encoding="utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        path.with_suffix(".source.json").write_text(json.dumps({"url": url, "archive_sha256": hashlib.sha256(response.content).hexdigest(), "rows": len(frame)}, indent=2), encoding="utf-8")
    return path


def load_meps(
    *,
    raw_dir: Union[str, Path] = "data/raw",
    panel: str = "19",
    sensitive_name: str = "RACE",
    label_name: str = "UTILIZATION",
    seed: int = 42,
    extra_attrs: Optional[List[str]] = None,
    workspace_source: bool = False,
) -> DatasetSplit:
    panel = str(panel)
    if panel not in _PANELS:
        raise ValueError(f"MEPS panel must be one of {sorted(_PANELS)}; got {panel!r}")

    try:
        import importlib

        meps_mod = importlib.import_module("aif360.datasets")
        dataset_cls = getattr(meps_mod, _PANELS[panel])
    except Exception as exc:  # noqa: BLE001
        raise ImportError(
            "MEPS requires AIF360 (`pip install -e '.[aif360]'`). AIF360 also "
            "needs a one-time manual MEPS data download; run the loader once and "
            "follow the printed instructions, or export a CSV and use the "
            "`custom` dataset loader instead."
        ) from exc

    try:
        if workspace_source:
            import inspect
            from aif360.datasets import StandardDataset
            raw = pd.read_csv(workspace_meps_file(raw_dir, panel))
            required = {"HISPANX", "RACEV2X", "PANEL"}
            if not required.issubset(raw):
                raise ValueError("Invalid workspace MEPS schema")
            defaults = {key: p.default for key, p in inspect.signature(dataset_cls.__init__).parameters.items() if key != "self"}
            preprocessing = defaults["custom_preprocessing"]
            def compatible_preprocessing(frame):
                result = preprocessing(frame)
                # AIF360 uses numpy.issubdtype, which cannot interpret pandas 3
                # extension string dtypes introduced by its own preprocessing.
                for column in result:
                    if isinstance(result[column].dtype, pd.StringDtype):
                        result[column] = result[column].astype(object)
                return result
            defaults["custom_preprocessing"] = compatible_preprocessing
            aif = StandardDataset(df=raw, **defaults)
        else:
            aif = dataset_cls()
    except (Exception, SystemExit) as exc:  # AIF360 calls sys.exit() on missing data
        if workspace_source:
            raise RuntimeError(f"MEPS workspace source/preprocessing failed: {exc}") from exc
        raise RuntimeError(
            "MEPS raw data is not present. AIF360 ships the MEPSDataset19/20/21 "
            "loaders but cannot redistribute the underlying survey data (AHRQ "
            "data-use agreement), so it must be prepared once into CSVs that "
            "AIF360 reads from its own data folder. Two ways to do this:\n"
            "  (1) Easiest -- run AIF360's bundled R script, which downloads and "
            "converts automatically:\n"
            "        cd <aif360>/data/raw/meps && Rscript generate_data.R\n"
            "      (needs R; see https://cran.r-project.org). It writes h181.csv "
            "(panel 19, 2015), h192.csv (panel 20, 2016), h209.csv (panel 21, "
            "2017) next to the script.\n"
            "  (2) Manual -- download the ASCII PUFs and convert to CSV:\n"
            "        panel 19: https://meps.ahrq.gov/mepsweb/data_files/pufs/h181dat.zip\n"
            "        panel 20: https://meps.ahrq.gov/mepsweb/data_files/pufs/h192dat.zip\n"
            "        panel 21: https://meps.ahrq.gov/mepsweb/data_files/pufs/h209dat.zip\n"
            "      then place h181.csv / h192.csv / h209.csv under "
            "<aif360>/data/raw/meps/. Full instructions (R and SPSS): "
            "https://github.com/Trusted-AI/AIF360/blob/main/aif360/data/raw/meps/README.md\n"
            "Alternatively export a MEPS CSV yourself and load it with the "
            "`custom` dataset (name: custom, train_csv: ...)."
        ) from exc
    # StructuredDataset -> tidy DataFrame with named columns.
    df, meta = aif.convert_to_dataframe()
    if workspace_source and 'DUID' in raw:
        # AIF360 preserves original input row names after filtering.
        source_rows = np.asarray(aif.instance_names,dtype=int)
        df['__cft_tuning_group'] = raw.loc[source_rows,'DUID'].astype(str).to_numpy()
    df = df.reset_index(drop=True)

    label_col = aif.label_names[0]
    prot_col = aif.protected_attribute_names[0]
    df = df.rename(columns={label_col: label_name, prot_col: sensitive_name})

    # AIF360 encodes RACE and UTILIZATION as 0/1 floats; make them tidy.
    df[sensitive_name] = np.where(df[sensitive_name].astype(float) > 0.5, "White", "Non-White")
    df[label_name] = (df[label_name].astype(float) > 0.5).astype(int)

    return split_frame(
        df,
        sensitive_name=sensitive_name,
        label_name=label_name,
        seed=seed,
        extra_attrs=extra_attrs or [],
        drop_cols=['__cft_tuning_group'],
    )
