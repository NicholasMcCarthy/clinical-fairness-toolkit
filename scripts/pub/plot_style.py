from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import matplotlib.colors as mcolors
import numpy as np


FAMILY_ORDER = [
    "baseline",
    "reweight",
    "threshold",
    "fairlearn",
    "aif360",
    "randomized",
    "score_repair",
    "multi_group",
    "cf_swap",
    "cf_avg",
    "cf_avg_conditional",
    "cf_dro",
    "cf_worstcase",
    "cf_sensitivity",
    "cf_transport",
    "deferral",
]


@dataclass(frozen=True)
class FamilyStyle:
    marker: str
    linestyle: object
    base_color: str
    edgecolor: str = "black"
    linewidth: float = 1.4


COLOUR_LEGEND_SCHEMA: Dict[str, FamilyStyle] = {
    "baseline": FamilyStyle(marker="X", linestyle="solid", base_color="#222222", edgecolor="#fefefe", linewidth=1.8),
    "reweight": FamilyStyle(marker="P", linestyle=(0, (3, 1, 1, 1)), base_color="#ff7f0e"),
    "threshold": FamilyStyle(marker="s", linestyle="dashed", base_color="#9467bd"),
    "fairlearn": FamilyStyle(marker="^", linestyle="dotted", base_color="#17becf"),
    "aif360": FamilyStyle(marker="^", linestyle="dashdot", base_color="#0e8080"),
    "randomized": FamilyStyle(marker="v", linestyle="solid", base_color="#bcbd22"),
    "score_repair": FamilyStyle(marker="h", linestyle="solid", base_color="#c49c94"),
    "multi_group": FamilyStyle(marker="H", linestyle="dashed", base_color="#dbdb8d"),
    "cf_swap": FamilyStyle(marker="d", linestyle="dashdot", base_color="#8c564b"),
    "cf_avg": FamilyStyle(marker="o", linestyle="solid", base_color="#1f77b4"),
    "cf_avg_conditional": FamilyStyle(marker="o", linestyle=(0, (5, 1)), base_color="#1f77b4"),
    "cf_dro": FamilyStyle(marker="o", linestyle="solid", base_color="#d62728"),
    "cf_worstcase": FamilyStyle(marker="x", linestyle=(0, (1, 1)), base_color="#e377c2"),
    "cf_sensitivity": FamilyStyle(marker="d", linestyle=(0, (1, 2)), base_color="#7f7f7f"),
    "cf_transport": FamilyStyle(marker="p", linestyle="solid", base_color="#aa5599"),
    "deferral": FamilyStyle(marker="*", linestyle="solid", base_color="#2ca02c", edgecolor="#144d14"),
}

DEFAULT_STYLE = FamilyStyle(marker="o", linestyle="solid", base_color="#7f7f7f")


def method_family(method: str) -> str:
    m = method.lower()
    if m == "baseline":
        return "baseline"
    if m.startswith("reweight"):
        return "reweight"
    if m.startswith("thresh"):
        return "threshold"
    if m.startswith("fairlearn"):
        return "fairlearn"
    if m.startswith("aif360"):
        return "aif360"
    # Score-repair / calibration postproc (before generic postproc catch-all)
    if m in ("postproc_ot_repair", "postproc_score_projection",
             "postproc_fst", "postproc_fairprojection",
             "postproc_recalibrate_group"):
        return "score_repair"
    # Multi-group postproc
    if m in ("postproc_multiaccuracy", "postproc_multicalib"):
        return "multi_group"
    if m.startswith("postproc"):
        return "randomized"
    if m.startswith("cf_swap"):
        return "cf_swap"
    if m.startswith("cf_avg_conditional"):
        return "cf_avg_conditional"
    if m.startswith("cf_avg"):
        return "cf_avg"
    if m.startswith("cf_dro"):
        return "cf_dro"
    if m.startswith("cf_worstcase"):
        return "cf_worstcase"
    if m.startswith("cf_sensitivity"):
        return "cf_sensitivity"
    if m.startswith("cf_transport"):
        return "cf_transport"
    if m.startswith("deferral") or m.startswith("reject"):
        return "deferral"
    return "other"


def _family_style(family: str) -> FamilyStyle:
    return COLOUR_LEGEND_SCHEMA.get(family, DEFAULT_STYLE)


def _color_variant(base_hex: str, method: str) -> Tuple[float, float, float]:
    base_rgb = np.array(mcolors.to_rgb(base_hex))
    jitter = ((hash(method) % 13) - 6) * 0.015
    color = np.clip(base_rgb + jitter, 0, 1)
    return float(color[0]), float(color[1]), float(color[2])


def method_style(method: str) -> Dict[str, object]:
    method = str(method)
    fam = method_family(method)
    spec = _family_style(fam)
    return {
        "color": _color_variant(spec.base_color, method),
        "marker": spec.marker,
        "linestyle": spec.linestyle,
        "edgecolor": spec.edgecolor,
        "linewidth": spec.linewidth,
    }


def method_palette(methods: Iterable[str]) -> Dict[str, Tuple[float, float, float]]:
    return {str(method): tuple(method_style(str(method))["color"]) for method in methods}


def ordered_methods(methods: Iterable[str]) -> List[str]:
    return sorted(
        [str(m) for m in methods],
        key=lambda m: (
            FAMILY_ORDER.index(method_family(m)) if method_family(m) in FAMILY_ORDER else len(FAMILY_ORDER),
            method_family(m),
            m,
        ),
    )


def apply_method_family_yaxis(ax, methods: List[str]) -> None:
    if not methods:
        return
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods)
    xmin, xmax = ax.get_xlim()
    axis_span = xmax - xmin if xmax > xmin else 1.0
    offset = axis_span * 0.03
    spans: List[Tuple[str, int, int]] = []
    current_family = method_family(methods[0])
    start = 0
    for idx, method in enumerate(methods[1:], start=1):
        fam = method_family(method)
        if fam != current_family:
            spans.append((current_family, start, idx - 1))
            current_family = fam
            start = idx
    spans.append((current_family, start, len(methods) - 1))
    for fam, start_idx, end_idx in spans:
        if fam == "baseline" and start_idx == 0:
            continue
        center = (start_idx + end_idx) / 2
        ax.text(
            xmin - offset,
            center,
            fam.replace("_", " ").title(),
            va="center",
            ha="right",
            fontsize=8,
            color="#555555",
        )
        ax.plot(
            [xmin - offset * 0.6, xmin - offset * 0.2],
            [start_idx, start_idx],
            color="#bbbbbb",
            linewidth=0.6,
        )
        ax.plot(
            [xmin - offset * 0.6, xmin - offset * 0.2],
            [end_idx, end_idx],
            color="#bbbbbb",
            linewidth=0.6,
        )


def baseline_highlight(ax, x: float, y: float) -> None:
    ax.scatter(x, y, marker="X", s=100, color="#111111", edgecolor="#ffffff", linewidth=0.8, zorder=4)
