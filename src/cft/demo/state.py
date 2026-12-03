from __future__ import annotations

from typing import Dict, List


PANELS: List[str] = [
    "Upload",
    "Validate",
    "Triage",
    "Train / Inspect Model",
    "Fairness Evaluation",
    "Fairness Adjustment Lab",
    "Radar Plots",
    "Report",
]


def panel_statuses(state: Dict[str, bool]) -> Dict[str, str]:
    statuses: Dict[str, str] = {panel: "unavailable" for panel in PANELS}

    upload_done = bool(state.get("upload_done"))
    validate_done = bool(state.get("validate_done"))
    triage_done = bool(state.get("triage_done"))
    model_done = bool(state.get("model_done"))
    baseline_done = bool(state.get("baseline_done"))
    methods_done = bool(state.get("methods_done"))
    radar_done = bool(state.get("radar_done"))
    report_done = bool(state.get("report_done"))

    statuses["Upload"] = "complete" if upload_done else "active"
    statuses["Validate"] = "complete" if validate_done else ("active" if upload_done else "unavailable")
    statuses["Triage"] = "complete" if triage_done else ("active" if validate_done else "unavailable")
    statuses["Train / Inspect Model"] = "complete" if model_done else ("active" if triage_done else "unavailable")
    statuses["Fairness Evaluation"] = "complete" if baseline_done else ("active" if model_done else "unavailable")
    statuses["Fairness Adjustment Lab"] = "complete" if methods_done else ("active" if baseline_done else "unavailable")
    statuses["Radar Plots"] = "complete" if radar_done else ("active" if methods_done else "unavailable")
    statuses["Report"] = "complete" if report_done else ("active" if methods_done else "unavailable")
    return statuses


def status_icon(status: str) -> str:
    icons = {
        "complete": "✅",
        "active": "🟦",
        "warning": "⚠️",
        "error": "❌",
        "stale": "🟨",
        "unavailable": "⬜",
    }
    return icons.get(status, "⬜")
