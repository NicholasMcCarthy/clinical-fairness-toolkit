"""Clean, self-contained plots for clinical fairness reports.

All plots are rendered with matplotlib and embedded directly in the HTML
report as base64-encoded PNGs, so the report has no external asset or CDN
dependency.  matplotlib is an optional dependency (``pip install -e
'.[plots]'``); when it is unavailable, plot functions return ``None`` and
the report degrades gracefully to tables only.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Optional

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")  # headless backend
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    _MPL_AVAILABLE = True
except Exception:  # pragma: no cover
    _MPL_AVAILABLE = False


# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------

_PALETTE = {
    "primary": "#2563eb",     # blue
    "accent": "#0891b2",      # cyan
    "positive": "#16a34a",    # green
    "warning": "#ea580c",     # orange
    "danger": "#dc2626",      # red
    "muted": "#94a3b8",       # slate
    "ink": "#1e293b",         # dark slate
    "grid": "#e2e8f0",
}

_GROUP_COLORS = [
    "#2563eb", "#16a34a", "#ea580c", "#9333ea",
    "#0891b2", "#dc2626", "#ca8a04", "#db2777",
]


def _apply_style(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(_PALETTE["muted"])
    ax.spines["bottom"].set_color(_PALETTE["muted"])
    ax.tick_params(colors=_PALETTE["ink"], labelsize=8)
    ax.grid(True, color=_PALETTE["grid"], linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(_PALETTE["ink"])


def _fig_to_base64(fig: "Figure", *, dpi: int = 150) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _img_tag(data_uri: Optional[str], alt: str) -> Optional[str]:
    if data_uri is None:
        return None
    return (
        f'<img src="{data_uri}" alt="{alt}" '
        f'style="max-width:100%;height:auto;display:block;margin:0 auto;" />'
    )


# ---------------------------------------------------------------------------
# Calibration / reliability diagram
# ---------------------------------------------------------------------------


def regression_subgroup_plot(analysis, *, title=None, outcome_unit="outcome units"):
    """Error magnitudes and signed prediction bias, in native outcome units.

    These are descriptive point estimates, not confidence intervals. Unlike
    binary rate plots neither axis is constrained to [0, 1]. Supplied person
    weights have already been applied to the subgroup metrics by the evaluator.
    """
    if not _MPL_AVAILABLE or not analysis.get("groups"):
        return None
    groups = analysis["groups"]
    if not any(g.get(k) is not None for g in groups.values() for k in ('mae','rmse','mean_residual')):
        return None
    names = list(groups)
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, max(2.5, .36 * len(names) + 1.3)), sharey=True)
    for ax in axes:
        _apply_style(ax)
    for metric, offset, marker, color, label in [
        ("mae", -.08, "o", _PALETTE["primary"], "MAE"),
        ("rmse", .08, "s", _PALETTE["accent"], "RMSE"),
    ]:
        values = [groups[g].get(metric, np.nan) for g in names]
        axes[0].scatter(values, positions + offset, marker=marker, color=color, s=26, label=label)
    axes[0].set_xlim(left=0)
    axes[0].set_yticks(positions, [f"{g} (n={groups[g]['n']})" for g in names])
    axes[0].invert_yaxis()
    axes[0].set_xlabel(f"Prediction error ({outcome_unit})", fontsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].axvline(0, color=_PALETTE["muted"], linestyle="--", linewidth=1)
    axes[1].scatter([groups[g].get("mean_residual", np.nan) for g in names], positions,
                    color=_PALETTE["warning"], s=28)
    axes[1].set_xlabel(f"Mean prediction − outcome ({outcome_unit})", fontsize=8)
    axes[1].set_title("Signed bias: zero is the reference", fontsize=9)
    axes[0].set_title("Error magnitudes: lower is better", fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return _img_tag(_fig_to_base64(fig), "Regression subgroup error and signed residual bias; point estimates without confidence intervals")


def reliability_plot(calibration: Dict[str, Any]) -> Optional[str]:
    """Reliability diagram (observed vs predicted) with per-group overlays."""
    if not _MPL_AVAILABLE or not calibration:
        return None
    overall = calibration.get("overall", {})
    bins = overall.get("bins", {})
    mean_pred = bins.get("mean_pred", [])
    obs_freq = bins.get("obs_freq", [])
    if not mean_pred or not obs_freq:
        return None

    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    _apply_style(ax)

    # Perfect calibration reference
    ax.plot([0, 1], [0, 1], linestyle="--", color=_PALETTE["muted"],
            linewidth=1.2, label="Perfect calibration", zorder=1)

    # Per-group reliability (light)
    per_group = calibration.get("per_group", {})
    for i, (g_name, g_data) in enumerate(per_group.items()):
        g_bins = g_data.get("bins", {})
        gp = g_bins.get("mean_pred", [])
        go = g_bins.get("obs_freq", [])
        if gp and go:
            color = _GROUP_COLORS[i % len(_GROUP_COLORS)]
            ax.plot(gp, go, marker="o", markersize=3, linewidth=1.0,
                    color=color, alpha=0.55, label=f"{g_name}", zorder=2)

    # Overall reliability (bold)
    ax.plot(mean_pred, obs_freq, marker="o", markersize=5, linewidth=2.0,
            color=_PALETTE["primary"], label="Overall", zorder=3)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Predicted probability", fontsize=9, color=_PALETTE["ink"])
    ax.set_ylabel(calibration.get("observed_label", "Observed estimate"), fontsize=9, color=_PALETTE["ink"])
    ax.set_title(calibration.get("title", "Calibration (reliability diagram)"), fontsize=10,
                 color=_PALETTE["ink"], fontweight="bold")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    return _img_tag(_fig_to_base64(fig), "Calibration reliability diagram")


# ---------------------------------------------------------------------------
# Decision curve analysis
# ---------------------------------------------------------------------------


def dca_plot(clinical_utility: Dict[str, Any]) -> Optional[str]:
    """Decision curve analysis: net benefit vs threshold probability."""
    if not _MPL_AVAILABLE or not clinical_utility:
        return None
    dca = clinical_utility.get("dca_curve", {})
    thresholds = dca.get("threshold", [])
    nb = dca.get("net_benefit", [])
    treat_all = dca.get("treat_all", [])
    if not thresholds or not nb:
        return None

    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    _apply_style(ax)

    ax.plot(thresholds, nb, linewidth=2.2, color=_PALETTE["primary"],
            label="Model", zorder=3)
    if treat_all:
        ax.plot(thresholds, treat_all, linewidth=1.4, linestyle="--",
                color=_PALETTE["warning"], label="Treat all", zorder=2)
    ax.plot(thresholds, [0.0] * len(thresholds), linewidth=1.4,
            linestyle=":", color=_PALETTE["muted"], label="Treat none", zorder=1)

    # Mark the operating threshold
    op = clinical_utility.get("decision_threshold")
    if op is not None:
        ax.axvline(float(op), color=_PALETTE["positive"], linewidth=1.2,
                   alpha=0.6, zorder=1)
        ax.text(float(op), ax.get_ylim()[1], "  operating\n  threshold",
                fontsize=7, color=_PALETTE["positive"], va="top")

    # Trim y-axis to meaningful range
    finite_nb = [v for v in nb if v is not None and np.isfinite(v)]
    if finite_nb:
        lo = min(0.0, min(finite_nb))
        hi = max(finite_nb) * 1.15 if max(finite_nb) > 0 else 0.05
        ax.set_ylim(lo - 0.01, hi + 0.01)

    ax.set_xlabel("Threshold probability", fontsize=9, color=_PALETTE["ink"])
    ax.set_ylabel("Net benefit", fontsize=9, color=_PALETTE["ink"])
    ax.set_title("Decision curve analysis", fontsize=10,
                 color=_PALETTE["ink"], fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    return _img_tag(_fig_to_base64(fig), "Decision curve analysis")


# ---------------------------------------------------------------------------
# Subgroup performance bars
# ---------------------------------------------------------------------------

def regression_plot(values):
    if not _MPL_AVAILABLE or not values:
        return None
    from .regression_diagnostics import paired_arrays, binned_outcomes
    observed,predicted,weights=paired_arrays(values)
    if not len(observed):return None
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.2))
    for ax in axes.flat:_apply_style(ax)
    lo,hi=min(observed.min(),predicted.min()),max(observed.max(),predicted.max())
    if lo==hi:lo,hi=lo-1,hi+1
    for ax in axes[0]:
        ax.scatter(observed,predicted,s=9,alpha=.45)
        ax.plot([lo,hi],[lo,hi],'--',color=_PALETTE['muted'])
        ax.set(xlabel='Observed outcome',ylabel='Predicted outcome',xlim=(lo,hi),ylim=(lo,hi))
    axes[0,0].set_title('Observed vs predicted: full range')
    # Signed logarithmic axes retain zeros and negative outcomes/predictions.
    axes[0,1].set_xscale('symlog',linthresh=1)
    axes[0,1].set_yscale('symlog',linthresh=1)
    axes[0,1].set_title('Observed vs predicted: signed log scale')
    axes[1,0].scatter(predicted,predicted-observed,s=9,alpha=.45)
    axes[1,0].axhline(0,linestyle='--',color=_PALETTE['muted'])
    axes[1,0].set(xlabel='Predicted outcome',ylabel='Prediction minus observed',title='Residuals: full range')
    rows=binned_outcomes(values)
    x=np.array([r['mean_prediction'] for r in rows]);y=np.array([r['mean_outcome'] for r in rows])
    low,high=min(x.min(),y.min()),max(x.max(),y.max())
    if low==high:low,high=low-1,high+1
    axes[1,1].plot([low,high],[low,high],'--',color=_PALETTE['muted'])
    axes[1,1].plot(x,y,'o-',markersize=4)
    axes[1,1].set(xlabel='Mean predicted outcome',ylabel='Mean observed outcome',
        title=('Weighted binned outcome means' if values.get('weights') is not None else 'Binned outcome means'))
    from matplotlib.ticker import MaxNLocator
    for ax in (axes[0,0],axes[1,0],axes[1,1]):
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis='both',style='sci',scilimits=(-3,4),useMathText=True)
    fig.tight_layout(pad=1.8)
    return _img_tag(_fig_to_base64(fig), 'Observed and predicted outcomes and residuals')


def subgroup_bar_plot(
    analysis: Dict[str, Any],
    *,
    metrics: Optional[List[str]] = None,
    title: Optional[str] = None,
) -> Optional[str]:
    """Grouped bar chart of key rates across subgroups."""
    if not _MPL_AVAILABLE:
        return None
    groups = analysis.get("groups", {})
    if not groups:
        return None

    metrics = metrics or ["tpr", "fpr", "precision", "tnr"]
    metric_labels = {
        "tpr": "Sensitivity", "fpr": "FPR", "precision": "PPV",
        "tnr": "Specificity", "pos_rate": "Selection", "accuracy": "Accuracy",
    }

    group_names = list(groups.keys())
    present_metrics = [
        m for m in metrics
        if any(groups[g].get(m) is not None and np.isfinite(groups[g].get(m, np.nan))
               for g in group_names)
    ]
    if not present_metrics:
        return None

    n_groups = len(group_names)
    n_metrics = len(present_metrics)
    x = np.arange(n_metrics)
    bar_w = min(0.8 / max(n_groups, 1), 0.35)

    fig, ax = plt.subplots(figsize=(max(4.5, 0.95 * n_metrics + 0.25 * n_groups), 2.9))
    _apply_style(ax)

    for i, g in enumerate(group_names):
        vals = []
        for m in present_metrics:
            v = groups[g].get(m)
            vals.append(float(v) if v is not None and np.isfinite(v) else np.nan)
        offset = (i - (n_groups - 1) / 2) * bar_w
        color = _GROUP_COLORS[i % len(_GROUP_COLORS)]
        n_g = groups[g].get("n")
        label = f"{g}" + (f" (n={n_g})" if n_g else "")
        ax.bar(x + offset, vals, bar_w, label=label, color=color,
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([metric_labels.get(m, m) for m in present_metrics],
                       fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Rate", fontsize=9, color=_PALETTE["ink"])
    ax.set_title(title or "Subgroup performance", fontsize=10,
                 color=_PALETTE["ink"], fontweight="bold")
    ax.legend(fontsize=7, frameon=False, ncol=min(n_groups, 3),
              loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    return _img_tag(_fig_to_base64(fig), "Subgroup performance bars")


# ---------------------------------------------------------------------------
# Mitigation trade-off scatter
# ---------------------------------------------------------------------------


def mitigation_tradeoff_plot(
    mitigation_results: List[Dict[str, Any]],
    *,
    gap_metric: str = "dp_gap",
    utility_metric: str = "recall",
) -> Optional[str]:
    """Scatter of fairness gap (x) vs clinical utility (y) per method."""
    if not _MPL_AVAILABLE or not mitigation_results:
        return None

    gap_labels = {
        "eopp_gap": "Equal-opportunity gap",
        "dp_gap": "Demographic-parity gap",
        "eodds_gap": "Equalized-odds gap",
        "specificity_gap": "Specificity gap",
    }
    util_labels = {
        "recall": "Sensitivity", "auroc": "AUROC",
        "specificity": "Specificity", "net_benefit": "Net benefit",
    }

    points = []
    for m in mitigation_results:
        gx = m.get(gap_metric)
        uy = m.get(utility_metric)
        if gx is None or uy is None:
            continue
        if not (np.isfinite(gx) and np.isfinite(uy)):
            continue
        points.append((m.get("method", "?"), float(gx), float(uy),
                       m.get("method_family", "")))
    if len(points) < 2:
        return None

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    _apply_style(ax)

    for name, gx, uy, family in points:
        is_baseline = name == "baseline"
        if is_baseline:
            ax.scatter(gx, uy, marker="X", s=140, color=_PALETTE["ink"],
                       edgecolor="white", linewidth=1.0, zorder=5)
            ax.annotate("baseline", (gx, uy), fontsize=8,
                        color=_PALETTE["ink"], fontweight="bold",
                        xytext=(6, 6), textcoords="offset points")
        else:
            ax.scatter(gx, uy, s=70, color=_PALETTE["primary"], alpha=0.75,
                       edgecolor="white", linewidth=0.8, zorder=4)
            ax.annotate(name, (gx, uy), fontsize=6.5,
                        color=_PALETTE["ink"], alpha=0.8,
                        xytext=(5, -3), textcoords="offset points")

    # "Better" direction arrow: lower gap, higher utility (top-left)
    ax.annotate("", xy=(0.02, 0.98), xytext=(0.22, 0.82),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color=_PALETTE["positive"],
                                lw=1.5, alpha=0.7))
    ax.text(0.02, 0.99, "better", transform=ax.transAxes, fontsize=8,
            color=_PALETTE["positive"], va="bottom", ha="left",
            fontweight="bold")

    ax.set_xlabel(gap_labels.get(gap_metric, gap_metric) + " (lower is fairer)",
                  fontsize=9, color=_PALETTE["ink"])
    ax.set_ylabel(util_labels.get(utility_metric, utility_metric) +
                  " (higher is better)", fontsize=9, color=_PALETTE["ink"])
    ax.set_title("Fairness–utility trade-off", fontsize=10,
                 color=_PALETTE["ink"], fontweight="bold")
    fig.tight_layout()
    return _img_tag(_fig_to_base64(fig), "Mitigation trade-off scatter")


def mitigation_tradeoff_panels(
    mitigation_results: List[Dict[str, Any]],
) -> Optional[str]:
    """Three comparable views with shared method IDs and an external legend.

    Missing/unsupported gaps are omitted rather than plotted as zero. Group
    coincident coordinates so labels remain readable when decisions coincide.
    """
    if not _MPL_AVAILABLE or not mitigation_results:
        return None
    panels = [
        ("dp_gap", "recall", "DP gap", "Sensitivity"),
        ("dp_gap", "specificity", "DP gap", "Specificity"),
        ("eopp_gap", "recall", "Equal-opportunity gap", "Sensitivity"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.1))
    handles = []
    for index, result in enumerate(mitigation_results):
        color = _PALETTE["ink"] if result.get("method") == "baseline" else _GROUP_COLORS[(index - 1) % len(_GROUP_COLORS)]
        handles.append(plt.Line2D([], [], marker="X" if index == 0 else "o", linestyle="",
                                  color=color, label=f"{index}: {result.get('method', '?')}", markersize=7))
    for ax, (gap, utility, gap_label, utility_label) in zip(axes, panels):
        _apply_style(ax)
        coincident = {}
        for index, result in enumerate(mitigation_results):
            x, y = result.get(gap), result.get(utility)
            if x is None or y is None or not (np.isfinite(x) and np.isfinite(y)):
                continue
            x, y = float(x), float(y)
            color = _PALETTE["ink"] if result.get("method") == "baseline" else _GROUP_COLORS[(index - 1) % len(_GROUP_COLORS)]
            ax.scatter(x, y, marker="X" if index == 0 else "o", s=65 if index == 0 else 42,
                       color=color, edgecolor="white", linewidth=.7, zorder=4)
            key = (round(x, 6), round(y, 6))
            coincident.setdefault(key, []).append(str(index))
        if coincident:
            # Keep labels within the axes even with many crowded interventions.
            coordinates = sorted(coincident, key=lambda xy: (xy[1],xy[0]))
            low,high=min(y for _,y in coordinates),max(y for _,y in coordinates)
            span=max(high-low,.1);max_x=max(x for x,_ in coordinates)
            ax.set_xlim(-.025*max(max_x,.1),max(max_x*1.1,.05))
            ax.set_ylim(max(-.03,low-.12*span),min(1.08,high+.14*span))
            xmin,xmax=ax.get_xlim();ymin,ymax=ax.get_ylim();placed=[]
            for x,y in coordinates:
                label=','.join(coincident[(x,y)])
                nx,ny=(x-xmin)/(xmax-xmin),(y-ymin)/(ymax-ymin)
                width=max(.06,.018*len(label));height=.055
                options=sorted([(dx,dy) for dx in [.025,-.025,.08,-.08,.14,-.14,.22,-.22]
                                for dy in [.035,-.035,.10,-.10,.17,-.17,.24,-.24,.32,-.32]],key=lambda d:d[0]**2+d[1]**2)
                position=None
                for dx,dy in options:
                    rx,ry=nx+dx,ny+dy
                    if not width/2+.01<rx<1-width/2-.01 or not .035<ry<.965:continue
                    if all(abs(rx-px)>(width+pw)/2+.01 or abs(ry-py)>height for px,py,pw in placed):
                        position=(rx,ry);break
                if position is None:position=(min(max(nx,.08),.92),min(max(ny,.06),.94))
                placed.append((*position,width))
                ax.annotate(label,(x,y),xytext=position,textcoords='axes fraction',fontsize=7.5,
                    color=_PALETTE['ink'],ha='center',va='center',
                    bbox=dict(facecolor='white',edgecolor='none',alpha=.8,pad=.5),
                    arrowprops=dict(arrowstyle='-',color=_PALETTE['muted'],lw=.5))
        else:
            ax.text(.5, .5, "No supported gap estimates", ha="center", transform=ax.transAxes)
        ax.set_xlabel(gap_label + " (lower)", fontsize=10, color=_PALETTE["ink"])
        ax.set_ylabel(utility_label + " (higher)", fontsize=10, color=_PALETTE["ink"])
        ax.set_title(f"{utility_label} vs {gap_label}", fontsize=10, fontweight="bold", color=_PALETTE["ink"])
        ax.tick_params(labelsize=9)
    fig.legend(handles=handles, loc="lower center", ncol=3 if len(handles)>10 else 2, fontsize=9, frameon=False,
               bbox_to_anchor=(.5, .015), columnspacing=2.5, handletextpad=.4)
    fig.tight_layout(rect=(0, .22, 1, 1), w_pad=1.8)
    return _img_tag(_fig_to_base64(fig), "Mitigation trade-offs: sensitivity versus DP gap; specificity versus DP gap; sensitivity versus equal-opportunity gap")


def survival_curve_plot(curves: Dict[str, Any], horizon: float, unit: str = "days") -> Optional[str]:
    if not _MPL_AVAILABLE or not curves:
        return None
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    _apply_style(ax)
    for index, (name, values) in enumerate(curves.items()):
        ax.step(values["time"], values["survival"], where="post", label=name,
                color=_GROUP_COLORS[index % len(_GROUP_COLORS)], linewidth=1.5)
    if horizon is not None:ax.axvline(horizon, linestyle="--", color=_PALETTE["muted"], label="Decision horizon")
    ax.set(xlabel=f"{unit.capitalize()} from analysis origin", ylabel="Survival probability", ylim=(0, 1.02),
           title="Kaplan-Meier survival by group")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return _img_tag(_fig_to_base64(fig), "Kaplan-Meier survival curves")


def is_available() -> bool:
    """Return True if matplotlib is available for plotting."""
    return _MPL_AVAILABLE


def native_tradeoff_plot(rows, task):
    """Task-specific utility/parity pairs, avoiding classification axes for regression."""
    if not _MPL_AVAILABLE:
        return None
    pairs = {
        "regression": [("prediction_w2_gap","mae","Prediction W₂ gap","MAE"),
                       ("mae_gap","rmse","MAE gap","RMSE"), ("residual_gap","absolute_bias","Residual gap","Absolute mean bias")],
        "multiclass": [("dp_gap","accuracy","Max class DP gap","Accuracy"),
                       ("eopp_gap","macro_f1","Max class EOpp gap","Macro F1"),
                       ("expected_dp_gap","expected_accuracy","Expected policy DP gap","Expected policy accuracy")],
        "survival": [("dp_gap","tpr","DP gap","Sensitivity"),
                     ("group_calibration_gap","ipcw_brier","KM calibration-error gap","IPCW Brier"),
                     ("eopp_gap","td_auc","EOpp gap","Horizon AUC")],
    }[task]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.8))
    for ax, (xkey, ykey, xlabel, ylabel) in zip(axes, pairs):
        _apply_style(ax)
        points = {}
        for i, row in enumerate(rows):
            if row['status'] != 'executed': continue
            x, y = row.get('metrics', {}).get(xkey), row.get('metrics', {}).get(ykey)
            if x is None or y is None or not np.isfinite([x,y]).all(): continue
            ax.scatter(x, y, s=28, color=_GROUP_COLORS[i % len(_GROUP_COLORS)])
            points.setdefault((round(x,8),round(y,8)), []).append(str(i))
        for (x,y), ids in points.items():
            ax.annotate(','.join(ids), (x,y), xytext=(4,4), textcoords='offset points', fontsize=7)
        ax.set_xlabel(xlabel, fontsize=8); ax.set_ylabel(ylabel, fontsize=8)
        ax.margins(.2)
        if not points:
            ax.text(.5,.5,'Insufficient defined rates', transform=ax.transAxes, ha='center', fontsize=8)
    fig.tight_layout()
    return _img_tag(_fig_to_base64(fig), 'Native task intervention utility and disparity trade-offs')
