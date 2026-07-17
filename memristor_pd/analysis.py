"""Protocol detection, physical-cycle segmentation, fitting, and endurance analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from .io import PreparedMeasurement
from .models import ModelFit, compare_models


PROTOCOL_CONFIDENCE_THRESHOLD = 0.75
PROTOCOL_AMBIGUITY_MARGIN = 0.05
PHYSICAL_CYCLE_ORDERS = {"pot_dep", "dep_pot"}
ANALYSIS_SCOPES = {"all", "full_cycles", "half_cycles"}

CYCLE_FIT_DETAIL_FIELDS = (
    "half_cycle",
    "segment_index",
    "pair_status",
    "status",
    "status_reason",
    "selected_model",
    "g_start_uS",
    "g_end_uS",
    "G_min_uS",
    "G_max_uS",
    "dynamic_range_uS",
    "on_off_ratio",
    "net_change_uS",
    "alpha",
    "alpha_se",
    "alpha_ci95_low",
    "alpha_ci95_high",
    "r_squared",
    "rmse_uS",
    "nrmse",
    "mae_uS",
    "residual_lag1",
    "durbin_watson",
    "linear_aicc",
    "exponential_aicc",
    "delta_aicc_exp_minus_linear",
    "retention_percent",
    "fit_note",
)


def complete_physical_cycle_fit_table(segments: pd.DataFrame) -> pd.DataFrame:
    """Return one row per complete cycle with separate pot/dep fit columns."""

    output_columns = ["cycle"] + [
        f"{direction}_{field}"
        for direction in ("pot", "dep")
        for field in CYCLE_FIT_DETAIL_FIELDS
    ]
    required = {"cycle", "direction", "full_cycle_complete", *CYCLE_FIT_DETAIL_FIELDS}
    if segments.empty or not required.issubset(segments.columns):
        return pd.DataFrame(columns=output_columns)

    complete = segments[
        segments["full_cycle_complete"].astype(bool)
        & segments["direction"].isin(("pot", "dep"))
    ].copy()
    records: list[dict[str, object]] = []
    for cycle, rows in complete.groupby("cycle", sort=True):
        by_direction = {
            str(row["direction"]): row
            for _, row in rows.drop_duplicates("direction", keep="first").iterrows()
        }
        if set(by_direction) != {"pot", "dep"}:
            continue
        record: dict[str, object] = {"cycle": int(cycle)}
        for direction in ("pot", "dep"):
            row = by_direction[direction]
            for field in CYCLE_FIT_DETAIL_FIELDS:
                record[f"{direction}_{field}"] = row[field]
        records.append(record)
    return pd.DataFrame(records, columns=output_columns)


@dataclass
class ProtocolSuggestion:
    pulses_pot: int
    pulses_dep: int
    first_direction: str
    score: float
    sign_agreement: float
    trend_agreement: float
    valid_segments: int


@dataclass
class AnalysisSettings:
    sample_id: str
    pulses_pot: int
    pulses_dep: int
    first_direction: str = "pot"
    physical_cycle_order: str = "pot_dep"
    analysis_scope: str = "all"
    range_start: int | None = None
    range_end: int | None = None
    selection_reason: str = ""
    average_selected_cycles: bool = False
    skip_initial_pulses: int = 0
    endpoint_window: int = 3
    alpha_bound: float = 20.0
    robust_fit: bool = False
    nrmse_limit: float = 0.15
    r_squared_limit: float = 0.50
    residual_correlation_limit: float = 0.80
    programming_pot_voltage_V: float | None = None
    programming_dep_voltage_V: float | None = None
    programming_pulse_width_s: float | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.pulses_pot < 3 or self.pulses_dep < 3:
            raise ValueError("Each half-cycle must contain at least three pulses.")
        if self.first_direction not in {"pot", "dep"}:
            raise ValueError("first_direction must be 'pot' or 'dep'.")
        if self.physical_cycle_order not in PHYSICAL_CYCLE_ORDERS:
            raise ValueError("physical_cycle_order must be 'pot_dep' or 'dep_pot'.")
        if self.analysis_scope not in ANALYSIS_SCOPES:
            raise ValueError("analysis_scope must be 'all', 'full_cycles', or 'half_cycles'.")
        if self.analysis_scope != "all":
            if self.range_start is None or self.range_end is None:
                raise ValueError("A start and end are required for selected-range analysis.")
            if self.range_start < 1 or self.range_end < self.range_start:
                raise ValueError("The selected range must use positive values with start <= end.")
        if self.skip_initial_pulses < 0:
            raise ValueError("skip_initial_pulses cannot be negative.")
        if self.endpoint_window < 1:
            raise ValueError("endpoint_window must be at least one.")


@dataclass
class AnalysisResult:
    prepared: PreparedMeasurement
    settings: AnalysisSettings
    segments: pd.DataFrame
    predictions: pd.DataFrame
    segment_plan: pd.DataFrame = field(default_factory=pd.DataFrame)
    average_fits: pd.DataFrame = field(default_factory=pd.DataFrame)
    average_predictions: pd.DataFrame = field(default_factory=pd.DataFrame)
    protocol_suggestions: list[ProtocolSuggestion] = field(default_factory=list)
    summary: dict[str, object] = field(default_factory=dict)

    @property
    def settings_dict(self) -> dict[str, object]:
        return asdict(self.settings)


def _safe_correlation(values: np.ndarray) -> float:
    if len(values) < 3 or not np.isfinite(values).all() or np.std(values) == 0:
        return 0.0
    return float(np.corrcoef(np.arange(len(values), dtype=float), values)[0, 1])


def detect_protocol(
    prepared: PreparedMeasurement,
    skip_initial_pulses: int = 0,
    candidates: tuple[int, ...] = (10, 20, 25, 50, 100, 200, 500),
) -> list[ProtocolSuggestion]:
    """Rank equal-length alternating protocols from measured trend direction.

    Detection is advisory. The interface must show a segmentation preview and allow
    manual correction before fitting.
    """

    conductance = prepared.data["conductance_uS"].to_numpy(dtype=float)[skip_initial_pulses:]
    suggestions: list[ProtocolSuggestion] = []
    for length in sorted(set(candidates)):
        n_segments = len(conductance) // length
        if n_segments < 4:
            continue
        segment_values = [conductance[index * length:(index + 1) * length] for index in range(n_segments)]
        for first_direction in ("pot", "dep"):
            sign_checks: list[float] = []
            trend_checks: list[float] = []
            for index, values in enumerate(segment_values):
                if not np.isfinite(values).all():
                    continue
                direction = first_direction if index % 2 == 0 else ("dep" if first_direction == "pot" else "pot")
                expected = 1.0 if direction == "pot" else -1.0
                delta = float(np.median(values[-min(3, length):]) - np.median(values[:min(3, length)]))
                correlation = _safe_correlation(values)
                sign_checks.append(float(expected * delta > 0))
                trend_checks.append(float(np.clip(expected * correlation, 0.0, 1.0)))
            if len(sign_checks) < 4:
                continue
            sign_agreement = float(np.mean(sign_checks))
            trend_agreement = float(np.mean(trend_checks))
            score = 0.65 * sign_agreement + 0.35 * trend_agreement
            suggestions.append(ProtocolSuggestion(
                pulses_pot=length,
                pulses_dep=length,
                first_direction=first_direction,
                score=score,
                sign_agreement=sign_agreement,
                trend_agreement=trend_agreement,
                valid_segments=len(sign_checks),
            ))
    return sorted(suggestions, key=lambda item: (item.score, item.valid_segments), reverse=True)


def _quality_reason(selected: ModelFit, settings: AnalysisSettings) -> list[str]:
    reasons: list[str] = []
    metrics = selected.metrics
    r2 = metrics.get("r_squared", np.nan)
    nrmse = metrics.get("nrmse", np.nan)
    residual_correlation = metrics.get("residual_lag1", np.nan)
    if np.isfinite(r2) and r2 < settings.r_squared_limit:
        reasons.append(f"R2 below {settings.r_squared_limit:.2f}")
    if not np.isfinite(r2):
        reasons.append("R2 is undefined")
    if np.isfinite(nrmse) and nrmse > settings.nrmse_limit:
        reasons.append(f"NRMSE above {settings.nrmse_limit:.2f}")
    if np.isfinite(residual_correlation) and abs(residual_correlation) > settings.residual_correlation_limit:
        reasons.append("strong residual autocorrelation")
    if "bound" in selected.note.lower():
        reasons.append("nonlinearity reached a fit bound")
    return reasons


def _base_segment_record(
    segment_index: int,
    half_cycle: int,
    direction: str,
    start: int,
    stop: int,
    expected_length: int,
    segment: pd.DataFrame,
) -> dict[str, object]:
    return {
        "segment_index": segment_index,
        "half_cycle": half_cycle,
        "direction": direction,
        "start_row_index": start,
        "end_row_index": stop - 1,
        "start_pulse_number": float(segment["pulse_number"].iloc[0]) if len(segment) else np.nan,
        "end_pulse_number": float(segment["pulse_number"].iloc[-1]) if len(segment) else np.nan,
        "source_line_start": int(segment["source_line"].iloc[0]) if len(segment) else np.nan,
        "source_line_end": int(segment["source_line"].iloc[-1]) if len(segment) else np.nan,
        "expected_pulses": expected_length,
        "observed_rows": int(len(segment)),
        "valid_rows": int(segment["valid_measurement"].sum()) if len(segment) else 0,
        "complete_segment": bool(len(segment) == expected_length),
    }


def _assign_physical_cycles(plan: pd.DataFrame, physical_cycle_order: str) -> pd.DataFrame:
    """Assign physical cycles without pairing a leading second-half with the next first-half."""

    assigned = plan.copy()
    assigned["cycle"] = 0
    assigned["pair_status"] = ""
    assigned["full_cycle_complete"] = False
    first_half, second_half = ("pot", "dep") if physical_cycle_order == "pot_dep" else ("dep", "pot")
    cycle = 1
    pending_index: int | None = None

    for row_index, row in assigned.iterrows():
        direction = str(row["direction"])
        if direction == first_half:
            if pending_index is not None:
                assigned.at[pending_index, "pair_status"] = "unpaired_trailing"
                cycle += 1
            assigned.at[row_index, "cycle"] = cycle
            assigned.at[row_index, "pair_status"] = "awaiting_second_half"
            pending_index = row_index
        elif pending_index is None:
            assigned.at[row_index, "cycle"] = cycle
            assigned.at[row_index, "pair_status"] = "unpaired_leading"
            cycle += 1
        else:
            assigned.at[row_index, "cycle"] = cycle
            pair_complete = bool(
                assigned.at[pending_index, "complete_segment"] and row["complete_segment"]
            )
            status = "paired" if pair_complete else "paired_incomplete"
            assigned.at[pending_index, "pair_status"] = status
            assigned.at[row_index, "pair_status"] = status
            assigned.at[pending_index, "full_cycle_complete"] = pair_complete
            assigned.at[row_index, "full_cycle_complete"] = pair_complete
            pending_index = None
            cycle += 1

    if pending_index is not None:
        assigned.at[pending_index, "pair_status"] = "unpaired_trailing"
    assigned["cycle"] = assigned["cycle"].astype(int)
    return assigned


def _apply_analysis_scope(plan: pd.DataFrame, settings: AnalysisSettings) -> pd.DataFrame:
    scoped = plan.copy()
    if settings.analysis_scope == "all":
        selected = pd.Series(True, index=scoped.index)
        reason = "all segmented half-cycles"
    elif settings.analysis_scope == "half_cycles":
        selected = scoped["half_cycle"].between(int(settings.range_start), int(settings.range_end))
        reason = f"half-cycles {settings.range_start} to {settings.range_end}"
    else:
        in_range = scoped["cycle"].between(int(settings.range_start), int(settings.range_end))
        selected = in_range & scoped["full_cycle_complete"]
        reason = f"complete physical cycles {settings.range_start} to {settings.range_end}"
    scoped["selected_for_analysis"] = selected.astype(bool)
    scoped["selection_description"] = reason
    return scoped


def build_segment_plan(prepared: PreparedMeasurement, settings: AnalysisSettings) -> pd.DataFrame:
    """Create a complete, unfitted segmentation and physical-pairing plan."""

    data = prepared.data.reset_index(drop=True)
    cursor = settings.skip_initial_pulses
    direction = settings.first_direction
    segment_index = 0
    records: list[dict[str, object]] = []
    while cursor < len(data):
        expected_length = settings.pulses_pot if direction == "pot" else settings.pulses_dep
        stop = min(cursor + expected_length, len(data))
        segment = data.iloc[cursor:stop]
        records.append(_base_segment_record(
            segment_index=segment_index,
            half_cycle=segment_index + 1,
            direction=direction,
            start=cursor,
            stop=stop,
            expected_length=expected_length,
            segment=segment,
        ))
        cursor = stop
        segment_index += 1
        direction = "dep" if direction == "pot" else "pot"
    if not records:
        raise ValueError("No measurement rows remain after the configured initial skip.")
    plan = _assign_physical_cycles(pd.DataFrame(records), settings.physical_cycle_order)
    return _apply_analysis_scope(plan, settings)


def _empty_fit_record() -> dict[str, object]:
    return {
        "status": "not_analyzed",
        "status_reason": "",
        "selected_model": "",
        "g_start_uS": np.nan,
        "g_end_uS": np.nan,
        "G_min_uS": np.nan,
        "G_max_uS": np.nan,
        "dynamic_range_uS": np.nan,
        "on_off_ratio": np.nan,
        "net_change_uS": np.nan,
        "monotonicity_violation_fraction": np.nan,
        "signal_to_step_noise": np.nan,
        "alpha": np.nan,
        "alpha_se": np.nan,
        "alpha_ci95_low": np.nan,
        "alpha_ci95_high": np.nan,
        "r_squared": np.nan,
        "rmse_uS": np.nan,
        "nrmse": np.nan,
        "mae_uS": np.nan,
        "residual_lag1": np.nan,
        "durbin_watson": np.nan,
        "linear_aicc": np.nan,
        "exponential_aicc": np.nan,
        "delta_aicc_exp_minus_linear": np.nan,
        "fit_note": "",
        "retention_percent": np.nan,
    }


def _fit_segment(
    segment: pd.DataFrame,
    plan_row: pd.Series,
    settings: AnalysisSettings,
) -> tuple[dict[str, object], np.ndarray | None]:
    record = dict(plan_row)
    record.update(_empty_fit_record())
    expected_length = int(plan_row["expected_pulses"])
    direction = str(plan_row["direction"])
    pulse_diff = np.diff(segment["pulse_number"].to_numpy(dtype=float)) if len(segment) > 1 else np.array([])
    if len(segment) < expected_length:
        record["status"] = "incomplete_segment"
        record["status_reason"] = "Fewer rows than the configured half-cycle length; retained but not fitted."
        return record, None
    if not bool(segment["valid_measurement"].all()):
        invalid_pulses = segment.loc[~segment["valid_measurement"], "pulse_number"].tolist()
        record["status"] = "corrupted_data"
        record["status_reason"] = f"Invalid measurement at pulse(s): {invalid_pulses}"
        return record, None
    if len(pulse_diff) and not np.all(pulse_diff == 1):
        record["status"] = "corrupted_data"
        record["status_reason"] = "Pulse numbers are not consecutive inside this segment."
        return record, None

    g = segment["conductance_uS"].to_numpy(dtype=float)
    window = min(settings.endpoint_window, max(1, len(g) // 4))
    g_start = float(np.median(g[:window]))
    g_end = float(np.median(g[-window:]))
    change = g_end - g_start
    expected_sign = 1.0 if direction == "pot" else -1.0
    step = np.diff(g)
    step_center = step - np.median(step) if len(step) else step
    step_noise = 1.4826 * float(np.median(np.abs(step_center))) if len(step) else np.nan
    signal_to_noise = abs(change) / step_noise if np.isfinite(step_noise) and step_noise > 0 else np.inf
    violation = float(np.mean(expected_sign * step < 0)) if len(step) else np.nan
    selected, candidates = compare_models(
        g, g_start, g_end, alpha_bound=settings.alpha_bound, robust=settings.robust_fit,
    )
    alpha = selected.parameters.get("alpha", np.nan)
    alpha_se = selected.parameter_se.get("alpha", np.nan)
    alpha_ci = selected.parameter_ci95.get("alpha", (np.nan, np.nan))
    metrics = selected.metrics
    quality_reasons = _quality_reason(selected, settings)
    if expected_sign * change <= 0:
        status = "direction_mismatch"
        status_reason = "Measured endpoint change is opposite to the configured direction."
    elif not selected.success:
        status = "model_inadequate"
        status_reason = selected.note or "Model optimization failed."
    elif quality_reasons:
        status = "model_inadequate"
        status_reason = "; ".join(quality_reasons)
    else:
        status = "reliable"
        status_reason = "Measured behavior is consistent with the configured direction and selected model."

    g_min, g_max = min(g_start, g_end), max(g_start, g_end)
    record.update({
        "status": status,
        "status_reason": status_reason,
        "selected_model": selected.model_name,
        "g_start_uS": g_start,
        "g_end_uS": g_end,
        "G_min_uS": g_min,
        "G_max_uS": g_max,
        "dynamic_range_uS": g_max - g_min,
        "on_off_ratio": g_max / g_min if g_min > 0 else np.nan,
        "net_change_uS": change,
        "monotonicity_violation_fraction": violation,
        "signal_to_step_noise": signal_to_noise,
        "alpha": alpha,
        "alpha_se": alpha_se,
        "alpha_ci95_low": alpha_ci[0],
        "alpha_ci95_high": alpha_ci[1],
        "r_squared": metrics.get("r_squared", np.nan),
        "rmse_uS": metrics.get("rmse_uS", np.nan),
        "nrmse": metrics.get("nrmse", np.nan),
        "mae_uS": metrics.get("mae_uS", np.nan),
        "residual_lag1": metrics.get("residual_lag1", np.nan),
        "durbin_watson": metrics.get("durbin_watson", np.nan),
        "linear_aicc": candidates["linear"].aicc,
        "exponential_aicc": candidates["finite_range_exponential"].aicc,
        "delta_aicc_exp_minus_linear": candidates["finite_range_exponential"].aicc - candidates["linear"].aicc,
        "fit_note": selected.note,
    })
    return record, selected.prediction


def _average_selected_curves(
    prepared: PreparedMeasurement,
    segments: pd.DataFrame,
    settings: AnalysisSettings,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit direction-specific means without replacing individual-cycle evidence."""

    eligible = segments[segments["status"].isin({"reliable", "model_inadequate"})]
    fit_records: list[dict[str, object]] = []
    point_records: list[dict[str, object]] = []
    for direction in ("pot", "dep"):
        rows = eligible[eligible["direction"] == direction]
        arrays: list[np.ndarray] = []
        cycles: list[int] = []
        for row in rows.itertuples():
            values = prepared.data.iloc[int(row.start_row_index):int(row.end_row_index) + 1]["conductance_uS"].to_numpy(dtype=float)
            if len(values) == int(row.expected_pulses) and np.isfinite(values).all():
                arrays.append(values)
                cycles.append(int(row.cycle))
        if len(arrays) < 2:
            continue
        matrix = np.vstack(arrays)
        mean = np.mean(matrix, axis=0)
        std = np.std(matrix, axis=0, ddof=1)
        sem = std / np.sqrt(len(matrix))
        window = min(settings.endpoint_window, max(1, len(mean) // 4))
        g_start = float(np.median(mean[:window]))
        g_end = float(np.median(mean[-window:]))
        selected, candidates = compare_models(
            mean, g_start, g_end, alpha_bound=settings.alpha_bound, robust=settings.robust_fit,
        )
        alpha = selected.parameters.get("alpha", np.nan)
        alpha_se = selected.parameter_se.get("alpha", np.nan)
        alpha_ci = selected.parameter_ci95.get("alpha", (np.nan, np.nan))
        fit_records.append({
            "direction": direction,
            "included_segments": len(matrix),
            "first_cycle": min(cycles),
            "last_cycle": max(cycles),
            "selected_model": selected.model_name,
            "g_start_uS": g_start,
            "g_end_uS": g_end,
            "alpha": alpha,
            "alpha_se": alpha_se,
            "alpha_ci95_low": alpha_ci[0],
            "alpha_ci95_high": alpha_ci[1],
            "r_squared": selected.metrics.get("r_squared", np.nan),
            "rmse_uS": selected.metrics.get("rmse_uS", np.nan),
            "nrmse": selected.metrics.get("nrmse", np.nan),
            "linear_aicc": candidates["linear"].aicc,
            "exponential_aicc": candidates["finite_range_exponential"].aicc,
            "fit_note": selected.note,
            "interpretation_warning": "Averaging can hide cycle-to-cycle drift and variability; individual fits remain primary.",
        })
        for index in range(len(mean)):
            point_records.append({
                "direction": direction,
                "pulse_position": index + 1,
                "included_segments": len(matrix),
                "conductance_mean_uS": mean[index],
                "conductance_std_uS": std[index],
                "conductance_sem_uS": sem[index],
                "conductance_predicted_uS": selected.prediction[index],
                "residual_uS": mean[index] - selected.prediction[index],
            })
    return pd.DataFrame(fit_records), pd.DataFrame(point_records)


def analyse_measurement(
    prepared: PreparedMeasurement,
    settings: AnalysisSettings,
    protocol_suggestions: list[ProtocolSuggestion] | None = None,
) -> AnalysisResult:
    """Segment and analyze one measurement file without altering its data."""

    data = prepared.data.reset_index(drop=True)
    plan = build_segment_plan(prepared, settings)
    selected_plan = plan[plan["selected_for_analysis"]]
    if selected_plan.empty:
        available_cycles = plan.loc[plan["full_cycle_complete"], "cycle"]
        detail = (
            f" Available complete physical cycles: {int(available_cycles.min())} to {int(available_cycles.max())}."
            if len(available_cycles) else " No complete physical cycles were detected."
        )
        raise ValueError("The selected analysis range contains no eligible segments." + detail)

    records: list[dict[str, object]] = []
    prediction_records: list[dict[str, object]] = []
    for _, plan_row in selected_plan.iterrows():
        start = int(plan_row["start_row_index"])
        stop = int(plan_row["end_row_index"]) + 1
        segment = data.iloc[start:stop].copy()
        record, prediction = _fit_segment(segment, plan_row, settings)
        records.append(record)
        if prediction is not None:
            g = segment["conductance_uS"].to_numpy(dtype=float)
            for point_index, (_, point) in enumerate(segment.iterrows()):
                prediction_records.append({
                    "segment_index": int(plan_row["segment_index"]),
                    "half_cycle": int(plan_row["half_cycle"]),
                    "cycle": int(plan_row["cycle"]),
                    "pair_status": str(plan_row["pair_status"]),
                    "direction": str(plan_row["direction"]),
                    "pulse_position": point_index + 1,
                    "pulse_number": point["pulse_number"],
                    "conductance_measured_uS": g[point_index],
                    "conductance_predicted_uS": prediction[point_index],
                    "residual_uS": g[point_index] - prediction[point_index],
                    "selected_model": record["selected_model"],
                    "fit_status": record["status"],
                })

    segments = pd.DataFrame(records)
    predictions = pd.DataFrame(prediction_records)
    eligible_status = {"reliable", "model_inadequate", "direction_mismatch"}
    for direction_name in ("pot", "dep"):
        mask = (segments["direction"] == direction_name) & segments["status"].isin(eligible_status)
        indices = segments.index[mask]
        if len(indices):
            baseline_count = min(len(indices), max(3, int(np.ceil(len(indices) * 0.10))))
            baseline = float(segments.loc[indices[:baseline_count], "dynamic_range_uS"].median())
            if baseline > 0:
                segments.loc[indices, "retention_percent"] = segments.loc[indices, "dynamic_range_uS"] / baseline * 100.0

    average_fits = pd.DataFrame()
    average_predictions = pd.DataFrame()
    if settings.average_selected_cycles:
        average_fits, average_predictions = _average_selected_curves(prepared, segments, settings)

    status_counts = segments["status"].value_counts().to_dict() if len(segments) else {}
    reliable = segments[segments["status"] == "reliable"]
    valid_scientific = segments[segments["status"].isin(eligible_status)]
    paired_cycles = plan.loc[plan["full_cycle_complete"], "cycle"].drop_duplicates()
    selected_cycle_min = int(segments["cycle"].min()) if len(segments) else None
    selected_cycle_max = int(segments["cycle"].max()) if len(segments) else None
    selected_half_min = int(segments["half_cycle"].min()) if len(segments) else None
    selected_half_max = int(segments["half_cycle"].max()) if len(segments) else None
    summary: dict[str, object] = {
        "sample_id": settings.sample_id,
        "segments_detected_all": int(len(plan)),
        "segments_selected_for_analysis": int(len(segments)),
        "segments_excluded_by_scope": int((~plan["selected_for_analysis"]).sum()),
        "effective_selected_cycle_start": selected_cycle_min,
        "effective_selected_cycle_end": selected_cycle_max,
        "effective_selected_half_cycle_start": selected_half_min,
        "effective_selected_half_cycle_end": selected_half_max,
        "retention_reference": "First selected 10% of eligible segments per direction (minimum three when available)",
        "segments_total": int(len(segments)),
        "complete_physical_cycles_detected": int(len(paired_cycles)),
        "physical_cycle_first": int(plan["cycle"].min()),
        "physical_cycle_last": int(plan["cycle"].max()),
        "unpaired_leading_half_cycles": int((plan["pair_status"] == "unpaired_leading").sum()),
        "unpaired_trailing_half_cycles": int((plan["pair_status"] == "unpaired_trailing").sum()),
        "analysis_scope": settings.analysis_scope,
        "range_start": settings.range_start,
        "range_end": settings.range_end,
        "selection_reason": settings.selection_reason,
        "physical_cycle_order": settings.physical_cycle_order,
        "status_counts": {str(key): int(value) for key, value in status_counts.items()},
        "reliable_segments": int(len(reliable)),
        "scientifically_valid_segments": int(len(valid_scientific)),
        "corrupted_segments": int((segments["status"] == "corrupted_data").sum()),
        "incomplete_segments": int((segments["status"] == "incomplete_segment").sum()),
        "model_inadequate_segments": int((segments["status"] == "model_inadequate").sum()),
        "direction_mismatch_segments": int((segments["status"] == "direction_mismatch").sum()),
        "average_curve_fits": int(len(average_fits)),
        "median_r_squared_reliable": float(reliable["r_squared"].median()) if len(reliable) else None,
        "median_dynamic_range_uS_reliable": float(reliable["dynamic_range_uS"].median()) if len(reliable) else None,
        "conductance_source": prepared.conductance_source,
        "read_voltage_V": prepared.read_voltage_V,
    }
    return AnalysisResult(
        prepared=prepared,
        settings=settings,
        segments=segments,
        predictions=predictions,
        segment_plan=plan,
        average_fits=average_fits,
        average_predictions=average_predictions,
        protocol_suggestions=protocol_suggestions or [],
        summary=summary,
    )


def select_cycle_range(
    result: AnalysisResult,
    cycle_start: int,
    cycle_end: int,
    reason: str = "",
) -> dict[str, object]:
    """Create a traceable post-fit view of physical cycles without refitting."""

    if cycle_start > cycle_end:
        raise ValueError("cycle_start cannot be greater than cycle_end.")
    segments = result.segments[result.segments["cycle"].between(cycle_start, cycle_end)].copy()
    predictions = result.predictions[result.predictions["cycle"].between(cycle_start, cycle_end)].copy()
    reliable = segments[segments["status"] == "reliable"]
    return {
        "selection_unit": "physical_cycles",
        "cycle_start": int(cycle_start),
        "cycle_end": int(cycle_end),
        "reason": reason.strip(),
        "segments": segments,
        "predictions": predictions,
        "summary": {
            "segments_total": int(len(segments)),
            "reliable_segments": int(len(reliable)),
            "status_counts": {str(key): int(value) for key, value in segments["status"].value_counts().to_dict().items()},
            "median_dynamic_range_uS_reliable": float(reliable["dynamic_range_uS"].median()) if len(reliable) else None,
            "median_r_squared_reliable": float(reliable["r_squared"].median()) if len(reliable) else None,
        },
    }
