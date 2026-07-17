"""Versioned result folders, tables, reports, and ZIP exports."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import zipfile
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .analysis import AnalysisResult, complete_physical_cycle_fit_table
from .plots import static_figure_package


MODEL_INFORMATION = {
    "primary_model": "Finite measured-range normalized exponential",
    "equation": "G(x) = G_start + (G_end - G_start) * expm1(alpha*x) / expm1(alpha), 0 <= x <= 1",
    "linear_limit": "alpha = 0 gives G(x) = G_start + (G_end - G_start) * x",
    "alpha_interpretation": (
        "alpha < 0: front-loaded update; alpha > 0: back-loaded update; "
        "alpha = 0: linear update."
    ),
    "scope": (
        "The model is normalized to measured operational endpoints and does not "
        "extrapolate or estimate a physical saturation asymptote."
    ),
    "selection": (
        "Standard least-squares mode selects the nonlinear model only when its AICc is at least 2 lower "
        "than the required linear baseline."
    ),
    "robust_mode": (
        "Optional soft-L1 mode is exploratory: it uses a predictive NRMSE heuristic and intentionally "
        "omits Gaussian AICc and conventional alpha confidence intervals."
    ),
}


@dataclass
class ArtifactBundle:
    run_directory: Path
    zip_path: Path
    zip_bytes: bytes
    files: list[str]


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._")
    return cleaned or "measurement"


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _next_run_directory(root: Path, sample_id: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    prefix = f"{_safe_name(sample_id)}_run_"
    numbers: list[int] = []
    for path in root.glob(f"{prefix}*"):
        match = re.fullmatch(re.escape(prefix) + r"(\d+)", path.name)
        if match:
            numbers.append(int(match.group(1)))
    run_number = max(numbers, default=0) + 1
    directory = root / f"{prefix}{run_number:03d}"
    directory.mkdir(parents=False, exist_ok=False)
    return directory


def _table_from_mapping(document: Any, title: str, values: dict[str, object]) -> None:
    document.add_heading(title, level=2)
    table = document.add_table(rows=1, cols=2)
    table.style = "Table Grid"
    table.rows[0].cells[0].text = "Item"
    table.rows[0].cells[1].text = "Value"
    for key, value in values.items():
        cells = table.add_row().cells
        cells[0].text = str(key).replace("_", " ").title()
        cells[1].text = json.dumps(value, default=_json_default) if isinstance(value, (dict, list, tuple)) else str(value)


def _write_word_report(
    path: Path,
    result: AnalysisResult,
    segments: pd.DataFrame,
    selection: dict[str, object] | None,
    png_paths: dict[str, Path],
) -> None:
    try:
        from docx import Document
        from docx.shared import Inches
    except ImportError as exc:
        raise RuntimeError("Word export requires the pinned python-docx dependency.") from exc

    document = Document()
    document.add_heading("Memristor Potentiation/Depression Analysis", 0)
    document.add_paragraph(
        "Scientifically traceable finite-range analysis. Raw measurement files were not modified."
    )
    exported_summary = dict(selection.get("summary", {})) if selection else dict(result.summary)
    configured_scope = result.settings.analysis_scope.replace("_", " ")
    if result.settings.analysis_scope != "all":
        configured_scope += f" {result.settings.range_start} to {result.settings.range_end}"
    exported_summary.update({
        "sample_id": result.settings.sample_id,
        "source_file": result.prepared.filename,
        "export_scope": (
            f"post-fit physical cycles {selection.get('cycle_start')} to {selection.get('cycle_end')}"
            if selection else configured_scope
        ),
    })
    _table_from_mapping(document, "Exported result summary", exported_summary)
    if selection:
        _table_from_mapping(document, "Parent full-analysis context", result.summary)
    _table_from_mapping(document, "Analysis settings", result.settings_dict)
    _table_from_mapping(document, "Physical-cycle pairing", {
        "physical_cycle_order": result.settings.physical_cycle_order,
        "first_retained_direction": result.settings.first_direction,
        "analysis_scope": result.settings.analysis_scope,
        "range_start": result.settings.range_start,
        "range_end": result.settings.range_end,
        "selection_reason": result.settings.selection_reason or "Not supplied",
        "unpaired_leading_half_cycles": result.summary.get("unpaired_leading_half_cycles", 0),
        "unpaired_trailing_half_cycles": result.summary.get("unpaired_trailing_half_cycles", 0),
    })
    document.add_paragraph(
        "A leading second-half is not paired with the next first-half. Unpaired and incomplete halves "
        "remain in segmentation_plan.csv even when complete-cycle scope excludes them from fitting."
    )
    document.add_paragraph(
        "Retention percentages are normalized to the median dynamic range of the first selected "
        "10% of eligible segments per direction (at least three when available). For a selected "
        "range, this is a selected-scope baseline rather than the beginning of the full experiment."
    )
    _table_from_mapping(document, "Data quality", result.prepared.qc)
    _table_from_mapping(document, "Raw-data provenance", {
        "original_filename": result.prepared.filename,
        "sha256": result.prepared.sha256,
        "byte_length": len(result.prepared.raw_bytes),
        "encoding": result.prepared.encoding,
        "delimiter": result.prepared.delimiter,
        "header_line": result.prepared.header_line,
        "analyzer_version": __version__,
    })

    document.add_heading("Data-quality warnings", level=2)
    if result.prepared.warnings:
        for warning in result.prepared.warnings:
            document.add_paragraph(warning, style="List Bullet")
    else:
        document.add_paragraph("No parser or measurement-level warnings were generated.")

    if selection:
        _table_from_mapping(document, "Selected cycle subset", {
            "cycle_start": selection.get("cycle_start"),
            "cycle_end": selection.get("cycle_end"),
            "reason": selection.get("reason") or "No reason supplied",
        })
        document.add_paragraph(
            "The selected cycles reuse the parent analysis fits without refitting. "
            "Retention percentages retain the parent run's initial-cycle baseline."
        )

    document.add_heading("Scientific model", level=2)
    for key, value in MODEL_INFORMATION.items():
        document.add_paragraph(f"{key.replace('_', ' ').title()}: {value}")
    document.add_paragraph(
        "The exponential curve is phenomenological. A successful fit does not prove a microscopic "
        "switching mechanism such as ion migration or filament formation."
    )

    document.add_heading("Fit-status accounting", level=2)
    status_counts = segments["status"].value_counts().to_dict()
    status_table = document.add_table(rows=1, cols=2)
    status_table.style = "Table Grid"
    status_table.rows[0].cells[0].text = "Status"
    status_table.rows[0].cells[1].text = "Segments"
    for status, count in status_counts.items():
        cells = status_table.add_row().cells
        cells[0].text = str(status)
        cells[1].text = str(int(count))
    document.add_paragraph(
        "Corrupted measurements are excluded automatically. Valid measurements with poor model "
        "agreement remain reported as model-inadequate and are not silently deleted."
    )

    reliable = segments[segments["status"] == "reliable"]
    document.add_heading("Reliable-fit descriptive statistics", level=2)
    if len(reliable):
        columns = ["direction", "dynamic_range_uS", "alpha", "r_squared", "nrmse", "retention_percent"]
        summary = reliable[columns].groupby("direction").agg(["count", "mean", "std", "median"])
        document.add_paragraph(summary.round(6).to_string())
    else:
        document.add_paragraph("No segments met the configured model-adequacy criteria.")

    cycle_details = complete_physical_cycle_fit_table(segments)
    document.add_heading("Complete physical-cycle fit details", level=2)
    if not cycle_details.empty:
        document.add_paragraph(
            "Potentiation and depression are fitted separately and shown side by side for each complete physical cycle. "
            "The complete parameter set is available in complete_physical_cycle_fit_details.csv and the Excel workbook."
        )
        cycle_table = document.add_table(rows=1, cols=9)
        cycle_table.style = "Table Grid"
        headings = (
            "Cycle", "Pot status", "Pot model", "Pot alpha", "Pot R2",
            "Dep status", "Dep model", "Dep alpha", "Dep R2",
        )
        for cell, label in zip(cycle_table.rows[0].cells, headings):
            cell.text = label
        for _, row in cycle_details.head(25).iterrows():
            cells = cycle_table.add_row().cells
            values = (
                int(row["cycle"]), row["pot_status"], row["pot_selected_model"],
                row["pot_alpha"], row["pot_r_squared"], row["dep_status"],
                row["dep_selected_model"], row["dep_alpha"], row["dep_r_squared"],
            )
            for cell, value in zip(cells, values):
                if isinstance(value, (float, np.floating)):
                    cell.text = "" if not np.isfinite(value) else f"{float(value):.6g}"
                else:
                    cell.text = str(value)
        if len(cycle_details) > 25:
            document.add_paragraph(
                f"The report shows the first 25 of {len(cycle_details)} complete cycles; all rows and parameters "
                "are retained in the CSV and Excel exports."
            )
    else:
        document.add_paragraph("No selected complete physical cycle contained both fitted half-cycle records.")

    document.add_heading("Selected-cycle average fits (secondary)", level=2)
    if not result.average_fits.empty:
        document.add_paragraph(
            "These direction-specific fits describe the mean selected curve. They do not replace individual-cycle "
            "fits because averaging can hide degradation, instability, and cycle-to-cycle variability."
        )
        document.add_paragraph(result.average_fits.round(6).to_string(index=False))
    else:
        document.add_paragraph("Average-curve fitting was not requested or fewer than two eligible segments were available.")

    problematic = segments[segments["status"] != "reliable"]
    document.add_heading("Problematic or nonstandard segments", level=2)
    if len(problematic):
        table = document.add_table(rows=1, cols=4)
        table.style = "Table Grid"
        for cell, label in zip(table.rows[0].cells, ("Cycle", "Direction", "Status", "Reason")):
            cell.text = label
        for _, row in problematic.head(25).iterrows():
            cells = table.add_row().cells
            cells[0].text = str(int(row["cycle"]))
            cells[1].text = str(row["direction"])
            cells[2].text = str(row["status"])
            cells[3].text = str(row["status_reason"])
        if len(problematic) > 25:
            document.add_paragraph(
                f"Only the first 25 of {len(problematic)} problematic segments are shown here; "
                "the complete table is in the Excel and CSV exports."
            )
    else:
        document.add_paragraph("No problematic segments were identified.")

    document.add_heading("Figures", level=2)
    for name, image_path in png_paths.items():
        document.add_heading(name.replace("_", " ").title(), level=3)
        document.add_picture(str(image_path), width=Inches(6.4))
        document.add_paragraph(f"Corresponding numerical data: plot_data/{name}.csv")

    document.add_heading("Interpretation limitations", level=2)
    limitations = [
        "Operational endpoint values describe the measured pulse budget, not an infinite-pulse asymptote.",
        "Cycle-to-cycle variability from one file is not equivalent to device-to-device variability.",
        "Programming-pulse voltage and width remain unknown unless entered by the user.",
        "Poor fits may indicate model inadequacy, device instability, or low signal-to-noise and remain visible.",
        "Physical cycles are paired according to the user-confirmed protocol order; leading and trailing unpaired halves remain explicit.",
        "Selected-range average curves are secondary summaries and can hide cycle-to-cycle drift and variability.",
        "Stage B should use reliable parameter rows while representing observed instability separately.",
    ]
    for limitation in limitations:
        document.add_paragraph(limitation, style="List Bullet")
    document.save(path)


def _write_excel(
    path: Path,
    result: AnalysisResult,
    segments: pd.DataFrame,
    predictions: pd.DataFrame,
    selection: dict[str, object] | None,
) -> None:
    settings_frame = pd.DataFrame({"setting": list(result.settings_dict), "value": list(result.settings_dict.values())})
    qc_frame = pd.DataFrame({"quality_check": list(result.prepared.qc), "value": list(result.prepared.qc.values())})
    warnings_frame = pd.DataFrame({"warning": result.prepared.warnings})
    model_frame = pd.DataFrame({"item": list(MODEL_INFORMATION), "description": list(MODEL_INFORMATION.values())})
    exported_summary = selection.get("summary", {}) if selection else result.summary
    summary_frame = pd.DataFrame({"item": list(exported_summary), "value": list(exported_summary.values())})
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        summary_frame.to_excel(writer, sheet_name="exported_summary", index=False)
        settings_frame.to_excel(writer, sheet_name="settings", index=False)
        qc_frame.to_excel(writer, sheet_name="data_quality", index=False)
        warnings_frame.to_excel(writer, sheet_name="warnings", index=False)
        model_frame.to_excel(writer, sheet_name="model_information", index=False)
        result.segment_plan.to_excel(writer, sheet_name="segmentation_plan", index=False)
        complete_physical_cycle_fit_table(segments).to_excel(
            writer, sheet_name="complete_cycle_fits", index=False,
        )
        segments.to_excel(writer, sheet_name="all_segments", index=False)
        segments[segments["status"] == "reliable"].to_excel(writer, sheet_name="reliable_parameters", index=False)
        segments[segments["status"] != "reliable"].to_excel(writer, sheet_name="flagged_segments", index=False)
        predictions.to_excel(writer, sheet_name="fit_point_data", index=False)
        result.average_fits.to_excel(writer, sheet_name="average_fits", index=False)
        result.average_predictions.to_excel(writer, sheet_name="average_point_data", index=False)
        result.prepared.data.to_excel(writer, sheet_name="cleaned_data", index=False)
        if selection:
            pd.DataFrame([{
                "cycle_start": selection.get("cycle_start"),
                "cycle_end": selection.get("cycle_end"),
                "reason": selection.get("reason", ""),
            }]).to_excel(writer, sheet_name="cycle_selection", index=False)


def create_artifact_bundle(
    result: AnalysisResult,
    results_root: str | Path,
    selection: dict[str, object] | None = None,
) -> ArtifactBundle:
    """Create one versioned, non-overwriting result folder and ZIP archive."""

    root = Path(results_root)
    run_directory = _next_run_directory(root, result.settings.sample_id)
    figures_directory = run_directory / "figures"
    plot_data_directory = run_directory / "plot_data"
    raw_directory = run_directory / "raw_input"
    figures_directory.mkdir()
    plot_data_directory.mkdir()
    raw_directory.mkdir()

    raw_filename = _safe_name(result.prepared.filename)
    raw_path = raw_directory / raw_filename
    raw_path.write_bytes(result.prepared.raw_bytes)
    dependency_names = (
        "numpy", "pandas", "scipy", "matplotlib", "PySide6-Essentials", "python-docx", "openpyxl",
        "plotly", "streamlit",
    )
    dependencies: dict[str, str] = {}
    for dependency in dependency_names:
        try:
            dependencies[dependency] = importlib.metadata.version(dependency)
        except importlib.metadata.PackageNotFoundError:
            dependencies[dependency] = "not installed"
    provenance = {
        "original_filename": result.prepared.filename,
        "raw_copy": str(raw_path.relative_to(run_directory)),
        "sha256": result.prepared.sha256,
        "verified_copy_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "byte_length": len(result.prepared.raw_bytes),
        "encoding": result.prepared.encoding,
        "delimiter": result.prepared.delimiter,
        "header_line": result.prepared.header_line,
        "column_mapping": result.prepared.mapping,
        "declared_units": result.prepared.units,
        "analyzer_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "dependencies": dependencies,
    }
    (run_directory / "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=_json_default), encoding="utf-8"
    )

    segments = selection["segments"].copy() if selection else result.segments.copy()
    predictions = selection["predictions"].copy() if selection else result.predictions.copy()

    (run_directory / "settings.json").write_text(
        json.dumps(result.settings_dict, indent=2, default=_json_default), encoding="utf-8"
    )
    (run_directory / "quality_control.json").write_text(
        json.dumps({"qc": result.prepared.qc, "warnings": result.prepared.warnings}, indent=2, default=_json_default),
        encoding="utf-8",
    )
    (run_directory / "model_information.json").write_text(
        json.dumps(MODEL_INFORMATION, indent=2), encoding="utf-8"
    )
    if selection:
        (run_directory / "cycle_selection.json").write_text(
            json.dumps({
                "cycle_start": selection.get("cycle_start"),
                "cycle_end": selection.get("cycle_end"),
                "reason": selection.get("reason", ""),
                "summary": selection.get("summary", {}),
            }, indent=2, default=_json_default),
            encoding="utf-8",
        )

    result.prepared.data.to_csv(run_directory / "cleaned_data.csv", index=False)
    result.segment_plan.to_csv(run_directory / "segmentation_plan.csv", index=False)
    complete_physical_cycle_fit_table(segments).to_csv(
        run_directory / "complete_physical_cycle_fit_details.csv", index=False,
    )
    segments.to_csv(run_directory / "all_segment_results.csv", index=False)
    segments[segments["status"] == "reliable"].to_csv(run_directory / "reliable_parameters.csv", index=False)
    segments[segments["status"] != "reliable"].to_csv(run_directory / "flagged_segments.csv", index=False)
    predictions.to_csv(run_directory / "fit_point_data.csv", index=False)
    result.average_fits.to_csv(run_directory / "average_fits.csv", index=False)
    result.average_predictions.to_csv(run_directory / "average_point_data.csv", index=False)

    figures, plot_data = static_figure_package(result, segments=segments, predictions=predictions)
    png_paths: dict[str, Path] = {}
    for name, formats in figures.items():
        for extension, content in formats.items():
            figure_path = figures_directory / f"{name}.{extension}"
            figure_path.write_bytes(content)
            if extension == "png":
                png_paths[name] = figure_path
    for name, frame in plot_data.items():
        frame.to_csv(plot_data_directory / f"{name}.csv", index=False)

    _write_excel(run_directory / "analysis_tables.xlsx", result, segments, predictions, selection)
    _write_word_report(run_directory / "scientific_report.docx", result, segments, selection, png_paths)

    summary_lines = [
        "Memristor PD analysis summary",
        f"Sample: {result.settings.sample_id}",
        f"Source file: {result.prepared.filename}",
        f"Raw SHA-256: {result.prepared.sha256}",
        f"Immutable raw copy: raw_input/{raw_filename}",
        f"Read voltage: {result.prepared.read_voltage_V} V",
        f"Conductance source: {result.prepared.conductance_source}",
        f"Physical cycle order: {result.settings.physical_cycle_order}",
        f"Analysis scope: {result.settings.analysis_scope}",
        f"Selected range: {result.settings.range_start} to {result.settings.range_end}",
        f"Selection reason: {result.settings.selection_reason or 'Not supplied'}",
        f"Unpaired leading halves: {result.summary.get('unpaired_leading_half_cycles', 0)}",
        f"Unpaired trailing halves: {result.summary.get('unpaired_trailing_half_cycles', 0)}",
        f"Segments exported: {len(segments)}",
        f"Reliable segments: {(segments['status'] == 'reliable').sum()}",
        f"Status counts: {segments['status'].value_counts().to_dict()}",
        "Raw measurement file modified: No",
    ]
    if selection:
        summary_lines.extend([
            f"Selected cycles: {selection.get('cycle_start')} to {selection.get('cycle_end')}",
            f"Selection reason: {selection.get('reason') or 'Not supplied'}",
        ])
    (run_directory / "summary.txt").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    manifest: dict[str, dict[str, object]] = {}
    for file_path in sorted(path for path in run_directory.rglob("*") if path.is_file()):
        relative = str(file_path.relative_to(run_directory))
        payload = file_path.read_bytes()
        manifest[relative] = {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    (run_directory / "artifact_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    zip_buffer = BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(path for path in run_directory.rglob("*") if path.is_file()):
            archive.write(file_path, file_path.relative_to(run_directory))
    zip_bytes = zip_buffer.getvalue()
    zip_path = run_directory / f"{run_directory.name}.zip"
    zip_path.write_bytes(zip_bytes)
    files = [str(path.relative_to(run_directory)) for path in sorted(run_directory.rglob("*")) if path.is_file()]
    return ArtifactBundle(
        run_directory=run_directory,
        zip_path=zip_path,
        zip_bytes=zip_bytes,
        files=files,
    )
