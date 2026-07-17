"""Streamlit interface for the memristor PD analyzer."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from memristor_pd.analysis import (
    PROTOCOL_AMBIGUITY_MARGIN,
    PROTOCOL_CONFIDENCE_THRESHOLD,
    AnalysisSettings,
    analyse_measurement,
    detect_protocol,
    select_cycle_range,
)
from memristor_pd.io import ROLE_LABELS, auto_read_voltage, parse_measurement, prepare_measurement
from memristor_pd.plots import endurance_figure, fit_detail_figure, segmentation_preview
from memristor_pd.reporting import MODEL_INFORMATION, create_artifact_bundle


APP_DIR = Path(__file__).resolve().parent
RESULTS_DIR = APP_DIR / "results"
NONE_OPTION = "<not present>"

st.set_page_config(page_title="Memristor PD Analyzer", page_icon="M", layout="wide")
st.title("Memristor Potentiation/Depression Analyzer")
st.caption("Raw-preserving, finite measured-range analysis with explicit quality control and reproducible exports.")


def _reset_file_state() -> None:
    """Clear all prior workflow and widget state when the uploaded bytes change."""

    for key in list(st.session_state.keys()):
        del st.session_state[key]


def _column_index(options: list[str], selected: str | None) -> int:
    value = selected if selected in options else NONE_OPTION
    return options.index(value)


def _optional_float(value: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    return float(text)


def _read_download(path: Path) -> bytes:
    return path.read_bytes()


with st.sidebar:
    st.header("Workflow")
    st.markdown(
        "1. Upload one file\n"
        "2. Confirm columns and voltage\n"
        "3. Preview and confirm segmentation\n"
        "4. Review fits and endurance\n"
        "5. Download a versioned report"
    )
    st.info("The uploaded raw file is never overwritten or edited.")

uploaded = st.file_uploader("Upload one measurement file", type=["dat", "txt", "csv", "tsv"])
if uploaded is None:
    st.info("Upload a measurement file to begin.")
    st.stop()

content = uploaded.getvalue()
signature = hashlib.sha256(content).hexdigest()
if st.session_state.get("file_signature") != signature:
    _reset_file_state()
    try:
        parsed_upload = parse_measurement(content)
        parsed_upload.filename = uploaded.name
        st.session_state.parsed = parsed_upload
        st.session_state.sample_id = Path(uploaded.name).stem
        st.session_state.saved_bundles = []
        st.session_state.file_signature = signature
    except Exception as exc:
        _reset_file_state()
        st.error(f"Could not parse the file: {exc}")
        st.stop()

parsed = st.session_state.parsed
st.subheader("1. Confirm measurement columns")
st.write(
    f"Detected delimiter: **{parsed.delimiter}** | Header line: **{parsed.header_line}** | "
    f"Post-header rows retained: **{len(parsed.table):,}**"
)
options = [NONE_OPTION] + parsed.columns

with st.form("column_settings"):
    sample_id = st.text_input("Device/sample ID", value=st.session_state.sample_id)
    mapping: dict[str, str | None] = {}
    mapping_columns = st.columns(4)
    for container, role in zip(mapping_columns, ("pulse_number", "voltage", "current", "resistance")):
        with container:
            selected = st.selectbox(
                ROLE_LABELS[role],
                options,
                index=_column_index(options, parsed.detected_columns.get(role)),
                key=f"mapping_{role}",
            )
            mapping[role] = None if selected == NONE_OPTION else selected

    inferred_voltage = auto_read_voltage(parsed, mapping["voltage"])
    current_is_present = mapping["current"] is not None
    voltage_value = st.number_input(
        "Confirmed read voltage (V)",
        min_value=1e-12,
        value=float(inferred_voltage or 0.05),
        format="%.9g",
        disabled=not current_is_present,
        help="Auto-detected from the selected voltage column. Correct it if necessary.",
    )
    unit_columns = st.columns(3)
    voltage_unit = unit_columns[0].selectbox(
        "Voltage unit handling", ("auto", "V", "mV", "uV", "kV"),
        help="Auto uses the file's unit row; override it when the label is absent or wrong.",
    )
    current_unit = unit_columns[1].selectbox(
        "Current unit handling", ("auto", "A", "mA", "uA", "nA", "pA"),
        help="Auto uses the file's unit row; override it when the label is absent or wrong.",
    )
    resistance_unit = unit_columns[2].selectbox(
        "Resistance unit handling",
        ("auto", "ohm", "kohm", "mohm"),
        help="Auto compares resistance with V/I when current is available.",
    )
    prepare_clicked = st.form_submit_button("Apply columns and validate data", type="primary")

if prepare_clicked:
    for key in ("prepared", "protocol_suggestions", "preview_settings", "analysis_result", "selection"):
        st.session_state.pop(key, None)
    try:
        prepared = prepare_measurement(
            parsed,
            mapping=mapping,
            read_voltage_V=float(voltage_value) if current_is_present else None,
            voltage_unit=voltage_unit,
            current_unit=current_unit,
            resistance_unit=resistance_unit,
        )
        st.session_state.prepared = prepared
        st.session_state.sample_id = sample_id.strip() or Path(uploaded.name).stem
        st.session_state.protocol_suggestions = detect_protocol(prepared)
        for key in ("preview_settings", "analysis_result", "selection"):
            st.session_state.pop(key, None)
        st.session_state.saved_bundles = []
    except Exception as exc:
        st.error(f"Data validation failed: {exc}")

if "prepared" not in st.session_state:
    st.caption("Confirm the detected columns to continue.")
    st.stop()

prepared = st.session_state.prepared
metric_columns = st.columns(5)
metric_columns[0].metric("Pulse rows", f"{prepared.qc['numeric_pulse_rows']:,}")
metric_columns[1].metric("Valid measurements", f"{prepared.qc['valid_measurements']:,}")
metric_columns[2].metric("Invalid measurements", f"{prepared.qc['invalid_measurements']:,}")
metric_columns[3].metric("Read voltage", f"{prepared.read_voltage_V:g} V" if prepared.read_voltage_V else "Unknown")
metric_columns[4].metric(
    "Conductance range",
    f"{prepared.qc['conductance_min_uS']:.4g}–{prepared.qc['conductance_max_uS']:.4g} uS",
)
for warning in prepared.warnings:
    st.warning(warning)

st.subheader("2. Preview and confirm the pulse protocol")
suggestions = st.session_state.get("protocol_suggestions", [])
if suggestions:
    top = suggestions[0]
    runner_up_score = suggestions[1].score if len(suggestions) > 1 else 0.0
    confident_protocol = (
        top.score >= PROTOCOL_CONFIDENCE_THRESHOLD
        and top.score - runner_up_score >= PROTOCOL_AMBIGUITY_MARGIN
    )
    message = (
        f"Detected candidate: {top.pulses_pot} pot + {top.pulses_dep} dep, "
        f"starting with {top.first_direction}. Score: {top.score:.2f}; "
        f"margin: {top.score - runner_up_score:.2f}."
    )
    if confident_protocol:
        st.success(message)
    else:
        st.warning(
            message + " Detection is low-confidence or ambiguous; manually verify the counts and preview."
        )
    with st.expander("See protocol-detection alternatives"):
        st.caption(
            f"Automatic confidence requires score >= {PROTOCOL_CONFIDENCE_THRESHOLD:.2f} "
            f"and margin >= {PROTOCOL_AMBIGUITY_MARGIN:.2f}."
        )
        st.dataframe(pd.DataFrame([vars(item) for item in suggestions[:10]]), use_container_width=True)
else:
    top = None
    confident_protocol = False
    st.warning("No protocol could be detected confidently. Enter the known pulse counts manually.")

protocol_default = top if confident_protocol else None

with st.form("protocol_settings"):
    protocol_columns = st.columns(4)
    pulses_pot = protocol_columns[0].number_input(
        "Potentiation pulses", min_value=3, value=int(protocol_default.pulses_pot if protocol_default else 50), step=1
    )
    pulses_dep = protocol_columns[1].number_input(
        "Depression pulses", min_value=3, value=int(protocol_default.pulses_dep if protocol_default else 50), step=1
    )
    first_direction = protocol_columns[2].selectbox(
        "First retained direction", ("pot", "dep"), index=0 if not protocol_default or protocol_default.first_direction == "pot" else 1
    )
    skip_initial = protocol_columns[3].number_input(
        "Initial rows to ignore in analysis", min_value=0, value=0, step=1,
        help="Rows remain in the raw and cleaned exports; this only changes segmentation.",
    )

    with st.expander("Optional experimental metadata"):
        meta_columns = st.columns(3)
        pot_voltage_text = meta_columns[0].text_input("Potentiation programming voltage (V)", placeholder="Unknown")
        dep_voltage_text = meta_columns[1].text_input("Depression programming voltage (V)", placeholder="Unknown")
        pulse_width_text = meta_columns[2].text_input("Programming pulse width (s)", placeholder="Unknown")
        experiment_notes = st.text_area("Notes", placeholder="Optional experimental context")

    with st.expander("Advanced fitting settings"):
        advanced_columns = st.columns(4)
        endpoint_window = advanced_columns[0].number_input("Endpoint median window", 1, 20, 3, 1)
        nrmse_limit = advanced_columns[1].number_input("NRMSE caution limit", 0.01, 1.0, 0.15, 0.01)
        r2_limit = advanced_columns[2].number_input("R2 caution limit", -1.0, 1.0, 0.50, 0.05)
        residual_limit = advanced_columns[3].number_input("Residual correlation limit", 0.0, 1.0, 0.80, 0.05)
        alpha_bound = st.number_input("Absolute alpha fit bound", 1.0, 100.0, 20.0, 1.0)
        robust_fit = st.checkbox("Use robust soft-L1 fitting", value=False)
        st.caption("Missing measurements are not interpolated; their segment is retained and flagged as corrupted.")

    preview_clicked = st.form_submit_button("Preview segmentation", type="primary")

if preview_clicked:
    try:
        st.session_state.preview_settings = AnalysisSettings(
            sample_id=st.session_state.sample_id,
            pulses_pot=int(pulses_pot),
            pulses_dep=int(pulses_dep),
            first_direction=first_direction,
            skip_initial_pulses=int(skip_initial),
            endpoint_window=int(endpoint_window),
            alpha_bound=float(alpha_bound),
            robust_fit=bool(robust_fit),
            nrmse_limit=float(nrmse_limit),
            r_squared_limit=float(r2_limit),
            residual_correlation_limit=float(residual_limit),
            programming_pot_voltage_V=_optional_float(pot_voltage_text),
            programming_dep_voltage_V=_optional_float(dep_voltage_text),
            programming_pulse_width_s=_optional_float(pulse_width_text),
            notes=experiment_notes,
        )
        st.session_state.pop("analysis_result", None)
        st.session_state.pop("selection", None)
    except Exception as exc:
        st.error(f"Protocol settings are invalid: {exc}")

if "preview_settings" not in st.session_state:
    st.caption("Preview the proposed segmentation before fitting.")
    st.stop()

preview_settings = st.session_state.preview_settings
with st.expander("Active submitted settings", expanded=False):
    st.json(vars(preview_settings))
st.plotly_chart(segmentation_preview(prepared, preview_settings), use_container_width=True)
st.caption("Green shading indicates potentiation; orange shading indicates depression. Zoom and inspect before confirmation.")

if st.button("Confirm segmentation and run analysis", type="primary"):
    with st.spinner("Fitting all half-cycles and creating the versioned report..."):
        try:
            result = analyse_measurement(prepared, preview_settings, suggestions)
            bundle = create_artifact_bundle(result, RESULTS_DIR)
            st.session_state.analysis_result = result
            st.session_state.saved_bundles = [bundle]
            st.session_state.pop("selection", None)
            st.success(f"Analysis completed and saved to {bundle.run_directory.name}.")
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")

if "analysis_result" not in st.session_state:
    st.stop()

result = st.session_state.analysis_result
st.subheader("3. Scientific results")
overview_tab, qc_tab, fits_tab, endurance_tab, science_tab, downloads_tab = st.tabs([
    "Overview", "Data quality", "Individual fits", "Cycles and endurance", "Scientific details", "Downloads",
])

with overview_tab:
    status_counts = result.segments["status"].value_counts()
    columns = st.columns(5)
    columns[0].metric("Segments", len(result.segments))
    columns[1].metric("Reliable", int(status_counts.get("reliable", 0)))
    columns[2].metric("Model inadequate", int(status_counts.get("model_inadequate", 0)))
    columns[3].metric("Corrupted", int(status_counts.get("corrupted_data", 0)))
    columns[4].metric("Direction mismatch", int(status_counts.get("direction_mismatch", 0)))
    st.caption(
        "Only corrupted measurements are automatically excluded. Valid but poorly described behavior remains visible."
    )
    reliable = result.segments[result.segments["status"] == "reliable"]
    if len(reliable):
        st.dataframe(
            reliable.groupby("direction")[["dynamic_range_uS", "alpha", "r_squared", "nrmse"]]
            .agg(["count", "mean", "std", "median"]).round(6),
            use_container_width=True,
        )
    st.dataframe(
        result.segments[[
            "cycle", "direction", "status", "selected_model", "dynamic_range_uS",
            "alpha", "r_squared", "nrmse", "status_reason",
        ]],
        use_container_width=True,
        height=420,
    )

with qc_tab:
    st.write("Measurement-level quality checks")
    st.dataframe(
        pd.DataFrame({"check": list(prepared.qc), "value": list(prepared.qc.values())}),
        use_container_width=True,
    )
    invalid_rows = prepared.data[~prepared.data["valid_measurement"]]
    if len(invalid_rows):
        st.error(f"{len(invalid_rows)} malformed numeric pulse rows were retained and flagged.")
        st.dataframe(invalid_rows, use_container_width=True)
    else:
        st.success("No malformed numeric pulse rows were found.")

with fits_tab:
    statuses = ["All"] + sorted(result.segments["status"].unique().tolist())
    selected_status = st.selectbox("Filter fit status", statuses)
    available = result.segments if selected_status == "All" else result.segments[result.segments["status"] == selected_status]
    if len(available):
        labels = {
            int(row.segment_index): f"Cycle {int(row.cycle)} {row.direction} | {row.status}"
            for row in available.itertuples()
        }
        selected_segment = st.selectbox(
            "Select a half-cycle",
            list(labels),
            format_func=lambda value: labels[value],
        )
        st.plotly_chart(fit_detail_figure(result, int(selected_segment)), use_container_width=True)
        st.dataframe(
            result.segments[result.segments["segment_index"] == selected_segment].T,
            use_container_width=True,
        )

with endurance_tab:
    st.plotly_chart(endurance_figure(result.segments), use_container_width=True)
    minimum_cycle = int(result.segments["cycle"].min())
    maximum_cycle = int(result.segments["cycle"].max())
    cycle_range = st.slider(
        "Cycles to view or continue with",
        min_value=minimum_cycle,
        max_value=maximum_cycle,
        value=(minimum_cycle, maximum_cycle),
    )
    viewed = result.segments[result.segments["cycle"].between(*cycle_range)]
    full_reliable = int((result.segments["status"] == "reliable").sum())
    selected_reliable = int((viewed["status"] == "reliable").sum())
    compare_columns = st.columns(2)
    compare_columns[0].metric("Reliable segments in full analysis", full_reliable)
    compare_columns[1].metric("Reliable segments in selected range", selected_reliable)
    selection_reason = st.text_input(
        "Reason for selecting this cycle range",
        placeholder="Example: stable operating region or aged-device behavior",
    )
    if st.button("Save selected cycles as a new result"):
        selection = select_cycle_range(result, cycle_range[0], cycle_range[1], selection_reason)
        with st.spinner("Creating the selected-range report..."):
            bundle = create_artifact_bundle(result, RESULTS_DIR, selection=selection)
        st.session_state.selection = selection
        st.session_state.saved_bundles.append(bundle)
        st.success(f"Selected cycles saved separately as {bundle.run_directory.name}.")
    st.dataframe(viewed, use_container_width=True, height=350)

with science_tab:
    st.markdown("### Model used")
    for key, value in MODEL_INFORMATION.items():
        st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
    st.markdown("### Interpretation")
    st.write(
        "The model quantifies the shape of conductance change inside the measured pulse range. "
        "It does not estimate conductance beyond the experiment and does not by itself prove a microscopic switching mechanism."
    )
    st.markdown("### Status policy")
    st.write(
        "Corrupted data are excluded from fitting. Valid model-inadequate or direction-mismatched cycles remain in the scientific record. "
        "Reliable parameter exports contain only segments meeting the configured criteria."
    )

with downloads_tab:
    bundles = st.session_state.get("saved_bundles", [])
    if not bundles:
        st.warning("No saved result bundle is available.")
    else:
        names = [bundle.run_directory.name for bundle in bundles]
        selected_name = st.selectbox("Saved result version", names, index=len(names) - 1)
        bundle = bundles[names.index(selected_name)]
        st.success(f"Saved locally: {bundle.run_directory}")
        st.download_button(
            "Download all results (ZIP)",
            data=bundle.zip_bytes,
            file_name=bundle.zip_path.name,
            mime="application/zip",
            type="primary",
        )
        download_files = [
            ("Download Word report", "scientific_report.docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            ("Download Excel tables", "analysis_tables.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            ("Download reliable parameters", "reliable_parameters.csv", "text/csv"),
            ("Download cleaned data", "cleaned_data.csv", "text/csv"),
        ]
        for label, relative_path, mime in download_files:
            path = bundle.run_directory / relative_path
            if path.exists():
                st.download_button(label, _read_download(path), file_name=path.name, mime=mime, key=f"{selected_name}_{relative_path}")
        st.markdown("### Individual figures")
        for image_path in sorted((bundle.run_directory / "figures").glob("*.png")):
            data_path = bundle.run_directory / "plot_data" / f"{image_path.stem}.csv"
            columns = st.columns([3, 1, 1])
            columns[0].image(str(image_path), caption=image_path.stem.replace("_", " ").title())
            columns[1].download_button(
                "Image",
                _read_download(image_path),
                file_name=image_path.name,
                mime="image/png",
                key=f"image_{selected_name}_{image_path.stem}",
            )
            if data_path.exists():
                columns[2].download_button(
                    "Data",
                    _read_download(data_path),
                    file_name=data_path.name,
                    mime="text/csv",
                    key=f"data_{selected_name}_{image_path.stem}",
                )
