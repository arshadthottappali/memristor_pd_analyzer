"""Interactive previews and publication-ready scientific plots."""

from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import AnalysisResult, AnalysisSettings
from .io import PreparedMeasurement


STATUS_COLORS = {
    "reliable": "#2ca02c",
    "model_inadequate": "#ff7f0e",
    "direction_mismatch": "#9467bd",
    "corrupted_data": "#d62728",
    "incomplete_segment": "#7f7f7f",
}


def segmentation_preview(
    prepared: PreparedMeasurement,
    settings: AnalysisSettings,
    max_shaded_segments: int = 30,
) -> go.Figure:
    """Interactive full-trace preview with the proposed alternating protocol."""

    import plotly.graph_objects as go

    data = prepared.data
    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=data["pulse_number"],
        y=data["conductance_uS"],
        mode="lines",
        name="Measured conductance",
        line={"color": "#1f77b4", "width": 1},
        customdata=np.column_stack([data["source_line"], data["valid_measurement"]]),
        hovertemplate="Pulse %{x}<br>G %{y:.6g} uS<br>Source line %{customdata[0]}<extra></extra>",
    ))
    invalid = data[~data["valid_measurement"]]
    if len(invalid):
        fig.add_trace(go.Scatter(
            x=invalid["pulse_number"],
            y=np.zeros(len(invalid)),
            mode="markers",
            marker={"color": "red", "symbol": "x", "size": 10},
            name="Invalid measurement",
        ))

    cursor = settings.skip_initial_pulses
    direction = settings.first_direction
    shown = 0
    while cursor < len(data) and shown < max_shaded_segments:
        length = settings.pulses_pot if direction == "pot" else settings.pulses_dep
        stop = min(cursor + length, len(data))
        if stop <= cursor:
            break
        color = "rgba(44,160,44,0.13)" if direction == "pot" else "rgba(255,127,14,0.13)"
        fig.add_vrect(
            x0=float(data["pulse_number"].iloc[cursor]),
            x1=float(data["pulse_number"].iloc[stop - 1]),
            fillcolor=color,
            line_width=0,
            layer="below",
        )
        cursor = stop
        direction = "dep" if direction == "pot" else "pot"
        shown += 1
    fig.update_layout(
        title=(
            "Segmentation preview | physical order "
            + settings.physical_cycle_order.replace("_", " -> ")
            + " | scope "
            + settings.analysis_scope.replace("_", " ")
        ),
        xaxis_title="Pulse number",
        yaxis_title="Conductance (uS)",
        hovermode="x unified",
        legend={"orientation": "h"},
        height=520,
    )
    return fig


def complete_cycle_point_data(
    result: AnalysisResult,
    cycle: int,
    segments: pd.DataFrame | None = None,
    predictions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Combine both halves of one complete physical cycle in acquisition order."""

    selected_segments = result.segments if segments is None else segments
    selected_predictions = result.predictions if predictions is None else predictions
    cycle_rows = selected_segments[
        (selected_segments["cycle"] == cycle)
        & selected_segments["full_cycle_complete"].astype(bool)
        & selected_segments["direction"].isin(("pot", "dep"))
    ]
    if set(cycle_rows["direction"].astype(str)) != {"pot", "dep"}:
        raise ValueError(f"Physical cycle {cycle} does not contain both selected complete halves.")

    direction_order = ("pot", "dep") if result.settings.physical_cycle_order == "pot_dep" else ("dep", "pot")
    frames: list[pd.DataFrame] = []
    offset = 0
    for order_position, direction in enumerate(direction_order, start=1):
        row = cycle_rows[cycle_rows["direction"] == direction].iloc[0]
        segment_index = int(row["segment_index"])
        fitted = selected_predictions[selected_predictions["segment_index"] == segment_index].copy()
        if fitted.empty:
            start = int(row["start_row_index"])
            end = int(row["end_row_index"]) + 1
            raw = result.prepared.data.iloc[start:end]
            fitted = pd.DataFrame({
                "pulse_position": np.arange(1, len(raw) + 1),
                "pulse_number": raw["pulse_number"].to_numpy(),
                "conductance_measured_uS": raw["conductance_uS"].to_numpy(),
                "conductance_predicted_uS": np.full(len(raw), np.nan),
                "residual_uS": np.full(len(raw), np.nan),
            })
        point_count = len(fitted)
        fitted = fitted[[
            "pulse_position", "pulse_number", "conductance_measured_uS",
            "conductance_predicted_uS", "residual_uS",
        ]].copy()
        fitted.insert(0, "full_cycle_pulse_position", offset + np.arange(1, point_count + 1))
        fitted.insert(0, "half_order", order_position)
        fitted.insert(0, "direction", direction)
        fitted.insert(0, "half_cycle", int(row["half_cycle"]))
        fitted.insert(0, "segment_index", segment_index)
        fitted.insert(0, "cycle", int(cycle))
        fitted["fit_status"] = str(row["status"])
        fitted["selected_model"] = str(row["selected_model"])
        frames.append(fitted)
        offset += point_count
    return pd.concat(frames, ignore_index=True)


def full_cycle_fit_figure(result: AnalysisResult, cycle: int) -> go.Figure:
    """Interactive full-cycle graph with separate fits for both physical halves."""

    import plotly.graph_objects as go

    data = complete_cycle_point_data(result, cycle)
    fig = go.Figure()
    colors = {"pot": "#1f77b4", "dep": "#ff7f0e"}
    for direction in ("pot", "dep"):
        subset = data[data["direction"] == direction]
        if subset.empty:
            continue
        label = "Potentiation" if direction == "pot" else "Depression"
        fig.add_trace(go.Scatter(
            x=subset["full_cycle_pulse_position"],
            y=subset["conductance_measured_uS"],
            mode="markers",
            name=f"{label} measured",
            marker={"size": 5, "color": colors[direction]},
        ))
        predicted = subset.dropna(subset=["conductance_predicted_uS"])
        if not predicted.empty:
            fig.add_trace(go.Scatter(
                x=predicted["full_cycle_pulse_position"],
                y=predicted["conductance_predicted_uS"],
                mode="lines",
                name=f"{label} fit ({predicted['selected_model'].iloc[0]})",
                line={"width": 2, "color": colors[direction]},
            ))
    first_half = data[data["half_order"] == 1]
    if not first_half.empty:
        fig.add_vline(x=float(first_half["full_cycle_pulse_position"].max()) + 0.5, line_dash="dot", line_color="gray")
    statuses = ", ".join(
        f"{direction}: {data.loc[data['direction'] == direction, 'fit_status'].iloc[0]}"
        for direction in ("pot", "dep")
    )
    fig.update_layout(
        title=f"Complete physical cycle {cycle} | {statuses}",
        xaxis_title="Pulse position through complete physical cycle",
        yaxis_title="Conductance (uS)",
        legend={"orientation": "h"},
        height=560,
    )
    return fig


def fit_detail_figure(result: AnalysisResult, segment_index: int) -> go.Figure:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    segment = result.segments.loc[result.segments["segment_index"] == segment_index]
    prediction = result.predictions.loc[result.predictions["segment_index"] == segment_index]
    if segment.empty:
        raise ValueError(f"Segment {segment_index} was not found.")
    row = segment.iloc[0]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.08)
    if prediction.empty:
        start = int(row["start_row_index"])
        end = int(row["end_row_index"]) + 1
        raw = result.prepared.data.iloc[start:end]
        fig.add_trace(go.Scatter(
            x=np.arange(1, len(raw) + 1),
            y=raw["conductance_uS"],
            mode="markers+lines",
            name="Measured",
        ), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(
            x=prediction["pulse_position"],
            y=prediction["conductance_measured_uS"],
            mode="markers",
            name="Measured",
            marker={"size": 5, "color": "#1f77b4"},
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=prediction["pulse_position"],
            y=prediction["conductance_predicted_uS"],
            mode="lines",
            name=str(row["selected_model"]),
            line={"width": 2, "color": "#d62728"},
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=prediction["pulse_position"],
            y=prediction["residual_uS"],
            mode="markers+lines",
            name="Residual",
            marker={"size": 4, "color": "#555555"},
        ), row=2, col=1)
        fig.add_hline(y=0, line_dash="dash", line_color="black", row=2, col=1)
    fig.update_yaxes(title_text="G (uS)", row=1, col=1)
    fig.update_yaxes(title_text="Residual (uS)", row=2, col=1)
    fig.update_xaxes(title_text="Pulse position in half-cycle", row=2, col=1)
    fig.update_layout(
        title=f"Cycle {int(row['cycle'])} {row['direction']} | {row['status']} | {row['status_reason']}",
        height=650,
        legend={"orientation": "h"},
    )
    return fig


def endurance_figure(segments: pd.DataFrame) -> go.Figure:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    for direction, color in (("pot", "#1f77b4"), ("dep", "#ff7f0e")):
        subset = segments[segments["direction"] == direction]
        fig.add_trace(go.Scatter(
            x=subset["cycle"], y=subset["dynamic_range_uS"], mode="markers+lines",
            name=f"{direction} dynamic range", marker={"color": color, "size": 5},
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=subset["cycle"], y=subset["retention_percent"], mode="markers+lines",
            name=f"{direction} retention", marker={"color": color, "size": 5}, showlegend=False,
        ), row=2, col=1)
        fig.add_trace(go.Scatter(
            x=subset["cycle"], y=subset["alpha"], mode="markers",
            name=f"{direction} alpha", marker={"color": color, "size": 5}, showlegend=False,
        ), row=3, col=1)
    for level in (90, 80, 50):
        fig.add_hline(y=level, line_dash="dot", line_color="gray", opacity=0.5, row=2, col=1)
    fig.update_yaxes(title_text="Dynamic range (uS)", row=1, col=1)
    fig.update_yaxes(title_text="Retention (%)", row=2, col=1)
    fig.update_yaxes(title_text="Nonlinearity alpha", row=3, col=1)
    fig.update_xaxes(title_text="Physical cycle", row=3, col=1)
    fig.update_layout(title="Physical-cycle behavior and endurance", height=850, legend={"orientation": "h"})
    return fig


def _save_figure(fig: plt.Figure) -> dict[str, bytes]:
    outputs: dict[str, bytes] = {}
    for extension in ("png", "svg"):
        buffer = BytesIO()
        fig.savefig(buffer, format=extension, dpi=300 if extension == "png" else None, bbox_inches="tight")
        outputs[extension] = buffer.getvalue()
    plt.close(fig)
    return outputs


def static_figure_package(
    result: AnalysisResult,
    segments: pd.DataFrame | None = None,
    predictions: pd.DataFrame | None = None,
) -> tuple[dict[str, dict[str, bytes]], dict[str, pd.DataFrame]]:
    """Create downloadable PNG/SVG figures and the numerical data behind them."""

    selected_segments = result.segments if segments is None else segments
    selected_predictions = result.predictions if predictions is None else predictions
    figures: dict[str, dict[str, bytes]] = {}
    plot_data: dict[str, pd.DataFrame] = {}

    overview_data = result.prepared.data[[
        "pulse_number", "conductance_uS", "valid_measurement", "issue",
    ]].copy()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(overview_data["pulse_number"], overview_data["conductance_uS"], lw=0.5, color="#1f77b4")
    invalid = overview_data[~overview_data["valid_measurement"]]
    if len(invalid):
        ax.scatter(invalid["pulse_number"], np.zeros(len(invalid)), marker="x", color="red", label="Invalid")
    ax.set(
        title="Full measured conductance trace (fitting scope may be a selected range)",
        xlabel="Pulse number",
        ylabel="Conductance (uS)",
    )
    if len(invalid):
        ax.legend()
    figures["conductance_overview"] = _save_figure(fig)
    plot_data["conductance_overview"] = overview_data

    endurance_columns = [
        "cycle", "direction", "status", "dynamic_range_uS", "retention_percent",
        "G_min_uS", "G_max_uS", "alpha", "r_squared", "nrmse",
    ]
    endurance_data = selected_segments[endurance_columns].copy()
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for direction, color in (("pot", "#1f77b4"), ("dep", "#ff7f0e")):
        subset = endurance_data[endurance_data["direction"] == direction]
        axes[0].plot(subset["cycle"], subset["dynamic_range_uS"], "o-", ms=3, lw=0.7, color=color, label=direction)
        axes[1].plot(subset["cycle"], subset["retention_percent"], "o-", ms=3, lw=0.7, color=color)
        axes[2].plot(subset["cycle"], subset["alpha"], "o", ms=3, color=color)
    axes[0].set_ylabel("Dynamic range (uS)"); axes[0].legend()
    axes[1].set_ylabel("Retention (%)")
    for level in (90, 80, 50):
        axes[1].axhline(level, color="gray", ls=":", lw=0.8)
    axes[2].set_ylabel("Alpha"); axes[2].set_xlabel("Cycle")
    fig.suptitle("Endurance and selected-scope cycle-dependent behavior")
    fig.tight_layout()
    figures["endurance"] = _save_figure(fig)
    plot_data["endurance"] = endurance_data

    reliable = selected_segments[selected_segments["status"] == "reliable"].copy()
    distribution_columns = [
        "cycle", "direction", "alpha", "dynamic_range_uS", "r_squared", "nrmse",
        "G_min_uS", "G_max_uS", "on_off_ratio",
    ]
    distribution_data = reliable[distribution_columns]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for direction, color in (("pot", "#1f77b4"), ("dep", "#ff7f0e")):
        subset = distribution_data[distribution_data["direction"] == direction]
        for ax, column, title in zip(
            axes.flatten(),
            ("alpha", "dynamic_range_uS", "r_squared", "nrmse"),
            ("Nonlinearity alpha", "Operational dynamic range", "R2", "Normalized RMSE"),
        ):
            values = subset[column].dropna()
            if len(values):
                ax.hist(values, bins=20, alpha=0.55, color=color, label=direction)
                ax.set_title(title)
    for ax in axes.flatten():
        ax.legend()
    fig.suptitle("Reliable-fit parameter and quality distributions")
    fig.tight_layout()
    figures["parameter_distributions"] = _save_figure(fig)
    plot_data["parameter_distributions"] = distribution_data

    fit_data = selected_predictions.copy()
    candidate_indices: list[int] = []
    reliable_indices = selected_segments.loc[selected_segments["status"] == "reliable", "segment_index"]
    inadequate_indices = selected_segments.loc[selected_segments["status"] == "model_inadequate", "segment_index"]
    candidate_indices.extend(reliable_indices.head(3).astype(int).tolist())
    candidate_indices.extend(inadequate_indices.head(3).astype(int).tolist())
    candidate_indices = candidate_indices[:6]
    if candidate_indices:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, segment_index in zip(axes.flatten(), candidate_indices):
            subset = fit_data[fit_data["segment_index"] == segment_index]
            row = selected_segments[selected_segments["segment_index"] == segment_index].iloc[0]
            ax.plot(subset["pulse_position"], subset["conductance_measured_uS"], "o", ms=2.5, label="Measured")
            ax.plot(subset["pulse_position"], subset["conductance_predicted_uS"], "-", lw=1.5, label="Model")
            ax.set_title(f"Cycle {int(row['cycle'])} {row['direction']}\n{row['status']}", fontsize=9)
            ax.set_xlabel("Pulse position"); ax.set_ylabel("G (uS)")
        for ax in axes.flatten()[len(candidate_indices):]:
            ax.axis("off")
        axes.flatten()[0].legend()
        fig.suptitle("Representative reliable and model-inadequate fits")
        fig.tight_layout()
        figures["example_fits"] = _save_figure(fig)
    plot_data["example_fits"] = fit_data[fit_data["segment_index"].isin(candidate_indices)].copy()

    complete_rows = selected_segments[
        selected_segments["full_cycle_complete"].astype(bool)
        & selected_segments["direction"].isin(("pot", "dep"))
    ]
    complete_cycles = [
        int(cycle)
        for cycle, rows in complete_rows.groupby("cycle", sort=True)
        if set(rows["direction"].astype(str)) == {"pot", "dep"}
    ]
    combined_frames = [
        complete_cycle_point_data(
            result,
            cycle,
            segments=selected_segments,
            predictions=selected_predictions,
        )
        for cycle in complete_cycles
    ]
    combined_data = pd.concat(combined_frames, ignore_index=True) if combined_frames else pd.DataFrame()
    if complete_cycles:
        representative_count = min(6, len(complete_cycles))
        representative_positions = np.linspace(
            0, len(complete_cycles) - 1, representative_count, dtype=int,
        )
        representative_cycles = [complete_cycles[position] for position in dict.fromkeys(representative_positions)]
        columns = min(3, len(representative_cycles))
        rows = int(np.ceil(len(representative_cycles) / columns))
        fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4 * rows), squeeze=False)
        colors = {"pot": "#1f77b4", "dep": "#ff7f0e"}
        for axis, cycle in zip(axes.flatten(), representative_cycles):
            cycle_data = combined_data[combined_data["cycle"] == cycle]
            for direction in ("pot", "dep"):
                subset = cycle_data[cycle_data["direction"] == direction]
                label = "Potentiation" if direction == "pot" else "Depression"
                axis.plot(
                    subset["full_cycle_pulse_position"], subset["conductance_measured_uS"],
                    "o", ms=2.5, color=colors[direction], label=f"{label} measured",
                )
                predicted = subset.dropna(subset=["conductance_predicted_uS"])
                if not predicted.empty:
                    axis.plot(
                        predicted["full_cycle_pulse_position"], predicted["conductance_predicted_uS"],
                        "-", lw=1.4, color=colors[direction], label=f"{label} fit",
                    )
            first_half = cycle_data[cycle_data["half_order"] == 1]
            if not first_half.empty:
                axis.axvline(
                    float(first_half["full_cycle_pulse_position"].max()) + 0.5,
                    color="gray", ls=":", lw=0.8,
                )
            axis.set_title(f"Physical cycle {cycle}")
            axis.set_xlabel("Full-cycle pulse position")
            axis.set_ylabel("Conductance (uS)")
            axis.grid(alpha=0.2)
        for axis in axes.flatten()[len(representative_cycles):]:
            axis.axis("off")
        axes.flatten()[0].legend(fontsize=7)
        fig.suptitle("Representative complete physical cycles with separate direction fits")
        fig.tight_layout()
        figures["combined_complete_cycle_fits"] = _save_figure(fig)
    plot_data["combined_complete_cycle_fits"] = combined_data

    average_data = result.average_predictions.copy()
    if not average_data.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), squeeze=False)
        for axis, direction, color in zip(axes.flatten(), ("pot", "dep"), ("#1f77b4", "#ff7f0e")):
            subset = average_data[average_data["direction"] == direction]
            if subset.empty:
                axis.set_visible(False)
                continue
            x = subset["pulse_position"].to_numpy(dtype=float)
            mean = subset["conductance_mean_uS"].to_numpy(dtype=float)
            std = subset["conductance_std_uS"].to_numpy(dtype=float)
            axis.plot(x, mean, "o", ms=2.5, color=color, label="Selected-cycle mean")
            axis.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, label="±1 SD")
            axis.plot(x, subset["conductance_predicted_uS"], "-", color="#d62728", lw=1.5, label="Mean-curve fit")
            axis.set(title=direction, xlabel="Pulse position", ylabel="Conductance (uS)")
            axis.legend(fontsize=8)
        fig.suptitle("Secondary selected-cycle average fits")
        fig.tight_layout()
        figures["selected_cycle_averages"] = _save_figure(fig)
    plot_data["selected_cycle_averages"] = average_data

    return figures, plot_data
