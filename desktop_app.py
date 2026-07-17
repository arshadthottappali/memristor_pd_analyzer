"""Native PySide6 desktop interface for the memristor PD analyzer."""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, Qt, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QCloseEvent, QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from memristor_pd import __version__
from memristor_pd.analysis import (
    PROTOCOL_AMBIGUITY_MARGIN,
    PROTOCOL_CONFIDENCE_THRESHOLD,
    AnalysisResult,
    AnalysisSettings,
    ProtocolSuggestion,
    analyse_measurement,
    build_segment_plan,
    complete_physical_cycle_fit_table,
    detect_protocol,
)
from memristor_pd.io import (
    ROLE_LABELS,
    ParsedMeasurement,
    PreparedMeasurement,
    auto_read_voltage,
    parse_measurement,
    prepare_measurement,
)
from memristor_pd.plots import complete_cycle_point_data
from memristor_pd.reporting import ArtifactBundle, MODEL_INFORMATION, create_artifact_bundle


NONE_OPTION = "<not present>"


def _application_directory() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _default_results_directory() -> Path:
    if getattr(sys, "frozen", False):
        documents = Path(os.environ.get("USERPROFILE", Path.home())) / "Documents"
        return documents / "Memristor PD Analyzer Results"
    return _application_directory() / "results"


def _display_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        return f"{float(value):.7g}"
    if isinstance(value, (dict, list, tuple)):
        return str(value)
    return str(value)


class DataFrameModel(QAbstractTableModel):
    """Small read-only pandas model suitable for scientific result tables."""

    def __init__(self, frame: pd.DataFrame | None = None) -> None:
        super().__init__()
        self._frame = pd.DataFrame() if frame is None else frame.copy()

    def set_frame(self, frame: pd.DataFrame | None) -> None:
        self.beginResetModel()
        self._frame = pd.DataFrame() if frame is None else frame.copy()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._frame)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self._frame.columns)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> object:
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        return _display_value(self._frame.iat[index.row(), index.column()])

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole) -> object:  # noqa: N802
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal and section < len(self._frame.columns):
            return str(self._frame.columns[section])
        return str(section + 1)


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, height: float = 5.0) -> None:
        self.figure = Figure(figsize=(9, height), constrained_layout=True)
        super().__init__(self.figure)


class FunctionWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, function: Callable[[], object]) -> None:
        super().__init__()
        self.function = function

    @Slot()
    def run(self) -> None:
        try:
            self.finished.emit(self.function())
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Memristor PD Analyzer {__version__}")
        self.resize(1380, 900)
        self.setMinimumSize(1050, 700)

        self.source_path: Path | None = None
        self.parsed: ParsedMeasurement | None = None
        self.prepared: PreparedMeasurement | None = None
        self.suggestions: list[ProtocolSuggestion] = []
        self.preview_settings: AnalysisSettings | None = None
        self.preview_plan = pd.DataFrame()
        self.result: AnalysisResult | None = None
        self.last_bundle: ArtifactBundle | None = None
        self._background: list[tuple[QThread, FunctionWorker]] = []

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.data_tab = self._build_data_tab()
        self.protocol_tab = self._build_protocol_tab()
        self.results_tab = self._build_results_tab()
        self.tabs.addTab(self.data_tab, "1. Measurement data")
        self.tabs.addTab(self.protocol_tab, "2. Protocol and range")
        self.tabs.addTab(self.results_tab, "3. Results and export")
        self.tabs.setTabEnabled(1, False)
        self.tabs.setTabEnabled(2, False)
        self.statusBar().showMessage("Select one measurement file. Raw input is never modified.")
        self._apply_style()

    def _apply_style(self) -> None:
        self.setStyleSheet(
            "QMainWindow { background: #f5f7fa; }"
            "QGroupBox { font-weight: 600; border: 1px solid #cbd5e1; border-radius: 5px; "
            "margin-top: 10px; padding-top: 10px; background: white; }"
            "QGroupBox::title { subcontrol-origin: margin; left: 9px; padding: 0 4px; }"
            "QPushButton { padding: 7px 12px; }"
            "QPushButton#primary { background: #1d4ed8; color: white; font-weight: 600; border-radius: 4px; }"
            "QLabel#notice { color: #334155; }"
        )

    def _scrollable(self, content: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        return scroll

    def _build_data_tab(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        title = QLabel("Load and validate one measurement file")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        layout.addWidget(title)
        notice = QLabel("The original file is read as immutable bytes. Cleaned and derived data are saved separately.")
        notice.setObjectName("notice")
        layout.addWidget(notice)

        file_row = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setReadOnly(True)
        choose_button = QPushButton("Select measurement file…")
        choose_button.clicked.connect(self._select_file)
        file_row.addWidget(self.file_path_edit, 1)
        file_row.addWidget(choose_button)
        layout.addLayout(file_row)
        self.file_info_label = QLabel("No file selected")
        layout.addWidget(self.file_info_label)

        mapping_group = QGroupBox("Confirm columns and units")
        mapping_layout = QGridLayout(mapping_group)
        self.sample_id_edit = QLineEdit()
        mapping_layout.addWidget(QLabel("Device/sample ID"), 0, 0)
        mapping_layout.addWidget(self.sample_id_edit, 0, 1, 1, 3)
        self.mapping_combos: dict[str, QComboBox] = {}
        for column, role in enumerate(("pulse_number", "voltage", "current", "resistance")):
            combo = QComboBox()
            self.mapping_combos[role] = combo
            mapping_layout.addWidget(QLabel(ROLE_LABELS[role]), 1, column)
            mapping_layout.addWidget(combo, 2, column)

        self.read_voltage_spin = QDoubleSpinBox()
        self.read_voltage_spin.setDecimals(9)
        self.read_voltage_spin.setRange(1e-12, 1e6)
        self.read_voltage_spin.setValue(0.05)
        self.read_voltage_spin.setSuffix(" V")
        self.voltage_unit_combo = QComboBox(); self.voltage_unit_combo.addItems(("auto", "V", "mV", "uV", "kV"))
        self.current_unit_combo = QComboBox(); self.current_unit_combo.addItems(("auto", "A", "mA", "uA", "nA", "pA"))
        self.resistance_unit_combo = QComboBox(); self.resistance_unit_combo.addItems(("auto", "ohm", "kohm", "mohm"))
        mapping_layout.addWidget(QLabel("Confirmed read voltage"), 3, 0)
        mapping_layout.addWidget(self.read_voltage_spin, 4, 0)
        mapping_layout.addWidget(QLabel("Voltage unit"), 3, 1)
        mapping_layout.addWidget(self.voltage_unit_combo, 4, 1)
        mapping_layout.addWidget(QLabel("Current unit"), 3, 2)
        mapping_layout.addWidget(self.current_unit_combo, 4, 2)
        mapping_layout.addWidget(QLabel("Resistance unit"), 3, 3)
        mapping_layout.addWidget(self.resistance_unit_combo, 4, 3)
        self.apply_columns_button = QPushButton("Apply columns and validate data")
        self.apply_columns_button.setObjectName("primary")
        self.apply_columns_button.setEnabled(False)
        self.apply_columns_button.clicked.connect(self._prepare_data)
        mapping_layout.addWidget(self.apply_columns_button, 5, 0, 1, 4)
        layout.addWidget(mapping_group)

        qc_group = QGroupBox("Data-quality result")
        qc_layout = QVBoxLayout(qc_group)
        self.qc_summary = QTextEdit()
        self.qc_summary.setReadOnly(True)
        self.qc_summary.setMaximumHeight(190)
        qc_layout.addWidget(self.qc_summary)
        self.invalid_table = QTableView()
        self.invalid_model = DataFrameModel()
        self.invalid_table.setModel(self.invalid_model)
        self.invalid_table.setAlternatingRowColors(True)
        qc_layout.addWidget(self.invalid_table)
        layout.addWidget(qc_group, 1)
        return self._scrollable(content)

    def _build_protocol_tab(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        title = QLabel("Confirm segmentation, physical pairing, and fitting range")
        title.setStyleSheet("font-size: 18px; font-weight: 700;")
        layout.addWidget(title)
        self.detection_label = QLabel("Protocol detection has not run.")
        self.detection_label.setWordWrap(True)
        layout.addWidget(self.detection_label)

        settings_group = QGroupBox("Protocol and analysis scope")
        grid = QGridLayout(settings_group)
        self.pot_pulses_spin = QSpinBox(); self.pot_pulses_spin.setRange(3, 1_000_000); self.pot_pulses_spin.setValue(50)
        self.dep_pulses_spin = QSpinBox(); self.dep_pulses_spin.setRange(3, 1_000_000); self.dep_pulses_spin.setValue(50)
        self.first_direction_combo = QComboBox(); self.first_direction_combo.addItem("Potentiation", "pot"); self.first_direction_combo.addItem("Depression", "dep")
        self.physical_order_combo = QComboBox(); self.physical_order_combo.addItem("Potentiation → Depression", "pot_dep"); self.physical_order_combo.addItem("Depression → Potentiation", "dep_pot")
        controls = (
            ("Potentiation pulses", self.pot_pulses_spin),
            ("Depression pulses", self.dep_pulses_spin),
            ("First retained half", self.first_direction_combo),
            ("Physical full-cycle order", self.physical_order_combo),
        )
        for column, (label, widget) in enumerate(controls):
            grid.addWidget(QLabel(label), 0, column)
            grid.addWidget(widget, 1, column)

        self.scope_combo = QComboBox()
        self.scope_combo.addItem("Analyze all half-cycles", "all")
        self.scope_combo.addItem("Fit selected complete physical cycles", "full_cycles")
        self.scope_combo.addItem("Fit selected half-cycles", "half_cycles")
        self.scope_combo.currentIndexChanged.connect(self._scope_changed)
        self.range_start_spin = QSpinBox(); self.range_start_spin.setRange(1, 1_000_000); self.range_start_spin.setValue(1)
        self.range_end_spin = QSpinBox(); self.range_end_spin.setRange(1, 1_000_000); self.range_end_spin.setValue(100)
        self.average_checkbox = QCheckBox("Also fit direction-specific selected-cycle averages (secondary result)")
        grid.addWidget(QLabel("Fitting scope"), 2, 0, 1, 2)
        grid.addWidget(self.scope_combo, 3, 0, 1, 2)
        grid.addWidget(QLabel("Range start"), 2, 2)
        grid.addWidget(self.range_start_spin, 3, 2)
        grid.addWidget(QLabel("Range end"), 2, 3)
        grid.addWidget(self.range_end_spin, 3, 3)
        self.selection_reason_edit = QLineEdit()
        self.selection_reason_edit.setPlaceholderText("Example: stable region, aged behavior, or comparison interval")
        grid.addWidget(QLabel("Selection reason"), 4, 0)
        grid.addWidget(self.selection_reason_edit, 4, 1, 1, 3)
        grid.addWidget(self.average_checkbox, 5, 0, 1, 4)
        layout.addWidget(settings_group)

        advanced_group = QGroupBox("Advanced settings and experimental metadata")
        advanced_grid = QGridLayout(advanced_group)
        self.skip_spin = QSpinBox(); self.skip_spin.setRange(0, 100_000_000)
        self.endpoint_spin = QSpinBox(); self.endpoint_spin.setRange(1, 20); self.endpoint_spin.setValue(3)
        self.alpha_spin = QDoubleSpinBox(); self.alpha_spin.setRange(1, 100); self.alpha_spin.setValue(20)
        self.nrmse_spin = QDoubleSpinBox(); self.nrmse_spin.setRange(0.01, 1); self.nrmse_spin.setValue(0.15); self.nrmse_spin.setSingleStep(0.01)
        self.r2_spin = QDoubleSpinBox(); self.r2_spin.setRange(-1, 1); self.r2_spin.setValue(0.5); self.r2_spin.setSingleStep(0.05)
        self.residual_spin = QDoubleSpinBox(); self.residual_spin.setRange(0, 1); self.residual_spin.setValue(0.8); self.residual_spin.setSingleStep(0.05)
        self.robust_checkbox = QCheckBox("Exploratory robust soft-L1 fit")
        advanced_controls = (
            ("Initial rows ignored", self.skip_spin), ("Endpoint median window", self.endpoint_spin),
            ("Absolute alpha bound", self.alpha_spin), ("NRMSE caution limit", self.nrmse_spin),
            ("R² caution limit", self.r2_spin), ("Residual correlation limit", self.residual_spin),
        )
        for index, (label, widget) in enumerate(advanced_controls):
            row, column = divmod(index, 3)
            advanced_grid.addWidget(QLabel(label), row * 2, column)
            advanced_grid.addWidget(widget, row * 2 + 1, column)
        advanced_grid.addWidget(self.robust_checkbox, 4, 0, 1, 3)
        self.pot_voltage_edit = QLineEdit(); self.pot_voltage_edit.setPlaceholderText("Unknown")
        self.dep_voltage_edit = QLineEdit(); self.dep_voltage_edit.setPlaceholderText("Unknown")
        self.pulse_width_edit = QLineEdit(); self.pulse_width_edit.setPlaceholderText("Unknown")
        advanced_grid.addWidget(QLabel("Programming pot voltage (V)"), 5, 0)
        advanced_grid.addWidget(QLabel("Programming dep voltage (V)"), 5, 1)
        advanced_grid.addWidget(QLabel("Pulse width (s)"), 5, 2)
        advanced_grid.addWidget(self.pot_voltage_edit, 6, 0)
        advanced_grid.addWidget(self.dep_voltage_edit, 6, 1)
        advanced_grid.addWidget(self.pulse_width_edit, 6, 2)
        self.notes_edit = QTextEdit(); self.notes_edit.setMaximumHeight(70); self.notes_edit.setPlaceholderText("Optional experiment notes")
        advanced_grid.addWidget(self.notes_edit, 7, 0, 1, 3)
        layout.addWidget(advanced_group)

        action_row = QHBoxLayout()
        self.preview_button = QPushButton("Preview segmentation and pairing")
        self.preview_button.setObjectName("primary")
        self.preview_button.clicked.connect(self._preview_segmentation)
        self.run_button = QPushButton("Confirm preview and run analysis")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self._run_analysis)
        action_row.addWidget(self.preview_button)
        action_row.addWidget(self.run_button)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        splitter = QSplitter(Qt.Vertical)
        self.preview_canvas = PlotCanvas(4.2)
        splitter.addWidget(self.preview_canvas)
        self.plan_table = QTableView()
        self.plan_model = DataFrameModel()
        self.plan_table.setModel(self.plan_model)
        self.plan_table.setAlternatingRowColors(True)
        splitter.addWidget(self.plan_table)
        splitter.setSizes([430, 250])
        layout.addWidget(splitter, 1)
        self.plan_summary_label = QLabel("Preview is required before fitting.")
        self.plan_summary_label.setWordWrap(True)
        layout.addWidget(self.plan_summary_label)
        self._scope_changed()
        return self._scrollable(content)

    def _build_results_tab(self) -> QWidget:
        widget = QWidget()
        outer = QVBoxLayout(widget)
        self.result_summary_label = QLabel("No completed analysis.")
        self.result_summary_label.setWordWrap(True)
        self.result_summary_label.setStyleSheet("font-weight: 600;")
        outer.addWidget(self.result_summary_label)
        self.result_pages = QTabWidget()
        outer.addWidget(self.result_pages, 1)

        overview = QWidget(); overview_layout = QVBoxLayout(overview)
        self.result_table = QTableView(); self.result_model = DataFrameModel(); self.result_table.setModel(self.result_model)
        self.result_table.setAlternatingRowColors(True); self.result_table.setSortingEnabled(False)
        overview_layout.addWidget(self.result_table)
        self.result_pages.addTab(overview, "Overview")

        fits = QWidget(); fits_layout = QVBoxLayout(fits)
        fit_row = QHBoxLayout(); fit_row.addWidget(QLabel("Half-cycle"))
        self.fit_segment_combo = QComboBox(); self.fit_segment_combo.currentIndexChanged.connect(self._draw_selected_fit)
        fit_row.addWidget(self.fit_segment_combo, 1); fits_layout.addLayout(fit_row)
        self.fit_canvas = PlotCanvas(5.8); fits_layout.addWidget(self.fit_canvas, 1)
        self.fit_detail_text = QTextEdit(); self.fit_detail_text.setReadOnly(True); self.fit_detail_text.setMaximumHeight(135)
        fits_layout.addWidget(self.fit_detail_text)
        self.result_pages.addTab(fits, "Individual fits")

        full_cycles = QWidget(); full_cycles_layout = QVBoxLayout(full_cycles)
        full_cycle_notice = QLabel(
            "Each graph joins one complete physical cycle in acquisition order. Potentiation and depression "
            "are still fitted separately; the table reports both fits side by side."
        )
        full_cycle_notice.setWordWrap(True); full_cycles_layout.addWidget(full_cycle_notice)
        cycle_row = QHBoxLayout(); cycle_row.addWidget(QLabel("Complete physical cycle"))
        self.full_cycle_combo = QComboBox(); self.full_cycle_combo.currentIndexChanged.connect(self._draw_selected_full_cycle)
        cycle_row.addWidget(self.full_cycle_combo, 1); full_cycles_layout.addLayout(cycle_row)
        full_cycle_splitter = QSplitter(Qt.Vertical)
        self.full_cycle_canvas = PlotCanvas(5.8); full_cycle_splitter.addWidget(self.full_cycle_canvas)
        self.full_cycle_table = QTableView(); self.full_cycle_model = DataFrameModel(); self.full_cycle_table.setModel(self.full_cycle_model)
        self.full_cycle_table.setAlternatingRowColors(True); self.full_cycle_table.setSortingEnabled(False)
        full_cycle_splitter.addWidget(self.full_cycle_table); full_cycle_splitter.setSizes([520, 260])
        full_cycles_layout.addWidget(full_cycle_splitter, 1)
        self.result_pages.addTab(full_cycles, "Combined physical cycles")

        endurance = QWidget(); endurance_layout = QVBoxLayout(endurance)
        self.endurance_canvas = PlotCanvas(7.5); endurance_layout.addWidget(self.endurance_canvas)
        self.result_pages.addTab(endurance, "Physical cycles and endurance")

        averages = QWidget(); averages_layout = QVBoxLayout(averages)
        average_notice = QLabel("Average curves are secondary summaries; individual-cycle fits remain the scientific primary result.")
        average_notice.setWordWrap(True); averages_layout.addWidget(average_notice)
        self.average_canvas = PlotCanvas(4.8); averages_layout.addWidget(self.average_canvas)
        self.average_table = QTableView(); self.average_model = DataFrameModel(); self.average_table.setModel(self.average_model)
        averages_layout.addWidget(self.average_table)
        self.result_pages.addTab(averages, "Selected-cycle averages")

        science = QWidget(); science_layout = QVBoxLayout(science)
        science_text = QTextEdit(); science_text.setReadOnly(True)
        science_text.setPlainText("\n\n".join(f"{key.replace('_', ' ').title()}:\n{value}" for key, value in MODEL_INFORMATION.items()))
        science_layout.addWidget(science_text)
        self.result_pages.addTab(science, "Scientific model")

        export = QWidget(); export_layout = QFormLayout(export)
        self.results_dir_edit = QLineEdit(str(_default_results_directory()))
        browse_results = QPushButton("Choose…"); browse_results.clicked.connect(self._choose_results_directory)
        results_row = QWidget(); results_row_layout = QHBoxLayout(results_row); results_row_layout.setContentsMargins(0, 0, 0, 0)
        results_row_layout.addWidget(self.results_dir_edit, 1); results_row_layout.addWidget(browse_results)
        export_layout.addRow("Results location", results_row)
        self.export_button = QPushButton("Create versioned Word, Excel, CSV, figures, and ZIP")
        self.export_button.setObjectName("primary"); self.export_button.clicked.connect(self._export_results)
        export_layout.addRow(self.export_button)
        self.open_results_button = QPushButton("Open saved result folder")
        self.open_results_button.setEnabled(False); self.open_results_button.clicked.connect(self._open_last_result)
        export_layout.addRow(self.open_results_button)
        self.export_status_label = QLabel("No result bundle saved yet."); self.export_status_label.setWordWrap(True)
        export_layout.addRow(self.export_status_label)
        self.result_pages.addTab(export, "Save and export")
        return widget

    def _select_file(self) -> None:
        path_text, _ = QFileDialog.getOpenFileName(
            self,
            "Select measurement file",
            str(Path.home()),
            "Measurement files (*.dat *.txt *.csv *.tsv);;All files (*)",
        )
        if not path_text:
            return
        try:
            path = Path(path_text)
            parsed = parse_measurement(path)
            self.source_path = path
            self.parsed = parsed
            self.prepared = None
            self.result = None
            self.last_bundle = None
            self.file_path_edit.setText(str(path))
            self.sample_id_edit.setText(path.stem)
            self.file_info_label.setText(
                f"Delimiter: {parsed.delimiter} | header line: {parsed.header_line} | "
                f"post-header rows: {len(parsed.table):,} | SHA-256: {parsed.sha256[:16]}…"
            )
            options = [NONE_OPTION] + parsed.columns
            for role, combo in self.mapping_combos.items():
                combo.clear(); combo.addItems(options)
                detected = parsed.detected_columns.get(role)
                combo.setCurrentText(detected if detected in parsed.columns else NONE_OPTION)
            inferred = auto_read_voltage(parsed, parsed.detected_columns.get("voltage"))
            if inferred is not None and inferred > 0:
                self.read_voltage_spin.setValue(inferred)
            self.apply_columns_button.setEnabled(True)
            self.qc_summary.clear(); self.invalid_model.set_frame(pd.DataFrame())
            self.tabs.setTabEnabled(1, False); self.tabs.setTabEnabled(2, False)
            self.statusBar().showMessage("File parsed. Confirm columns, units, and read voltage.")
        except Exception as exc:
            self._show_error("Could not parse the selected file", str(exc))

    def _mapping(self) -> dict[str, str | None]:
        return {
            role: (None if combo.currentText() == NONE_OPTION else combo.currentText())
            for role, combo in self.mapping_combos.items()
        }

    def _prepare_data(self) -> None:
        if self.parsed is None:
            return
        try:
            mapping = self._mapping()
            prepared = prepare_measurement(
                self.parsed,
                mapping=mapping,
                read_voltage_V=self.read_voltage_spin.value() if mapping["current"] else None,
                voltage_unit=self.voltage_unit_combo.currentText(),
                current_unit=self.current_unit_combo.currentText(),
                resistance_unit=self.resistance_unit_combo.currentText(),
            )
            self.prepared = prepared
            self.suggestions = detect_protocol(prepared)
            self.result = None
            self.last_bundle = None
            qc_lines = [
                f"Retained measurement rows: {prepared.qc['measurement_rows_retained']:,}",
                f"Valid measurements: {prepared.qc['valid_measurements']:,}",
                f"Invalid measurements: {prepared.qc['invalid_measurements']:,}",
                f"Read voltage: {_display_value(prepared.read_voltage_V)} V",
                f"Conductance source: {prepared.conductance_source}",
                f"Conductance range: {prepared.qc['conductance_min_uS']:.6g} to {prepared.qc['conductance_max_uS']:.6g} uS",
            ]
            if prepared.warnings:
                qc_lines.append("\nWarnings:\n- " + "\n- ".join(prepared.warnings))
            self.qc_summary.setPlainText("\n".join(qc_lines))
            self.invalid_model.set_frame(prepared.data[~prepared.data["valid_measurement"]])
            self.invalid_table.resizeColumnsToContents()
            self._apply_protocol_suggestion()
            self.tabs.setTabEnabled(1, True)
            self.tabs.setTabEnabled(2, False)
            self.tabs.setCurrentIndex(1)
            self.statusBar().showMessage("Data validated. Confirm the protocol, physical order, and fitting scope.")
        except Exception as exc:
            self._show_error("Data validation failed", str(exc))

    def _apply_protocol_suggestion(self) -> None:
        if not self.suggestions:
            self.detection_label.setText("No protocol candidate was detected. Enter the known pulse counts manually.")
            return
        top = self.suggestions[0]
        runner = self.suggestions[1].score if len(self.suggestions) > 1 else 0.0
        margin = top.score - runner
        confident = top.score >= PROTOCOL_CONFIDENCE_THRESHOLD and margin >= PROTOCOL_AMBIGUITY_MARGIN
        state = "confident" if confident else "low-confidence or ambiguous"
        self.detection_label.setText(
            f"Advisory detection: {top.pulses_pot} pot + {top.pulses_dep} dep, first retained "
            f"{top.first_direction}; score {top.score:.3f}, margin {margin:.3f} ({state}). "
            "Visually confirm the preview. Physical cycle order is a separate experimental setting."
        )
        if confident:
            self.pot_pulses_spin.setValue(top.pulses_pot)
            self.dep_pulses_spin.setValue(top.pulses_dep)
            self.first_direction_combo.setCurrentIndex(0 if top.first_direction == "pot" else 1)

    def _scope_changed(self) -> None:
        selected = self.scope_combo.currentData() != "all"
        self.range_start_spin.setEnabled(selected)
        self.range_end_spin.setEnabled(selected)
        self.selection_reason_edit.setEnabled(selected)

    @staticmethod
    def _optional_number(edit: QLineEdit) -> float | None:
        text = edit.text().strip()
        return None if not text else float(text)

    def _current_settings(self) -> AnalysisSettings:
        scope = str(self.scope_combo.currentData())
        return AnalysisSettings(
            sample_id=self.sample_id_edit.text().strip() or (self.source_path.stem if self.source_path else "measurement"),
            pulses_pot=self.pot_pulses_spin.value(),
            pulses_dep=self.dep_pulses_spin.value(),
            first_direction=str(self.first_direction_combo.currentData()),
            physical_cycle_order=str(self.physical_order_combo.currentData()),
            analysis_scope=scope,
            range_start=self.range_start_spin.value() if scope != "all" else None,
            range_end=self.range_end_spin.value() if scope != "all" else None,
            selection_reason=self.selection_reason_edit.text().strip(),
            average_selected_cycles=self.average_checkbox.isChecked(),
            skip_initial_pulses=self.skip_spin.value(),
            endpoint_window=self.endpoint_spin.value(),
            alpha_bound=self.alpha_spin.value(),
            robust_fit=self.robust_checkbox.isChecked(),
            nrmse_limit=self.nrmse_spin.value(),
            r_squared_limit=self.r2_spin.value(),
            residual_correlation_limit=self.residual_spin.value(),
            programming_pot_voltage_V=self._optional_number(self.pot_voltage_edit),
            programming_dep_voltage_V=self._optional_number(self.dep_voltage_edit),
            programming_pulse_width_s=self._optional_number(self.pulse_width_edit),
            notes=self.notes_edit.toPlainText().strip(),
        )

    def _preview_segmentation(self) -> None:
        if self.prepared is None:
            return
        try:
            settings = self._current_settings()
            plan = build_segment_plan(self.prepared, settings)
            self.preview_settings = settings
            self.preview_plan = plan
            display_columns = [
                "half_cycle", "cycle", "direction", "pair_status", "full_cycle_complete",
                "expected_pulses", "observed_rows", "selected_for_analysis", "start_pulse_number", "end_pulse_number",
            ]
            self.plan_model.set_frame(plan[display_columns])
            self.plan_table.resizeColumnsToContents()
            self._draw_preview(plan, settings)
            selected = plan[plan["selected_for_analysis"]]
            complete_cycles = plan.loc[plan["full_cycle_complete"], "cycle"].drop_duplicates()
            range_text = (
                f"{int(complete_cycles.min())}–{int(complete_cycles.max())}"
                if len(complete_cycles) else "none"
            )
            if selected.empty:
                effective_text = "none"
            elif settings.analysis_scope == "half_cycles":
                effective_text = f"half-cycles {int(selected['half_cycle'].min())}–{int(selected['half_cycle'].max())}"
            else:
                effective_text = f"physical cycles {int(selected['cycle'].min())}–{int(selected['cycle'].max())}"
            self.plan_summary_label.setText(
                f"Detected {len(plan)} half-cycles and {len(complete_cycles)} complete physical cycles "
                f"(available cycle numbers {range_text}). Selected for fitting: {len(selected)} half-cycles "
                f"({effective_text}). "
                f"Unpaired leading: {(plan['pair_status'] == 'unpaired_leading').sum()}; "
                f"unpaired trailing: {(plan['pair_status'] == 'unpaired_trailing').sum()}. "
                "Review the trace and table before confirmation."
            )
            self.run_button.setEnabled(not selected.empty)
            self.statusBar().showMessage("Preview updated. Confirm only after checking direction and physical cycle order.")
        except Exception as exc:
            self.run_button.setEnabled(False)
            self._show_error("Invalid protocol or range", str(exc))

    def _draw_preview(self, plan: pd.DataFrame, settings: AnalysisSettings) -> None:
        if self.prepared is None:
            return
        figure = self.preview_canvas.figure; figure.clear()
        axis = figure.add_subplot(111)
        data = self.prepared.data
        axis.plot(data["pulse_number"], data["conductance_uS"], lw=0.55, color="#1f77b4")
        invalid = data[~data["valid_measurement"]]
        if len(invalid):
            axis.scatter(invalid["pulse_number"], np.zeros(len(invalid)), marker="x", color="#d62728", label="Invalid")
        for row in plan.head(40).itertuples():
            color = "#86efac" if row.direction == "pot" else "#fdba74"
            alpha = 0.23 if row.selected_for_analysis else 0.07
            axis.axvspan(row.start_pulse_number, row.end_pulse_number, color=color, alpha=alpha)
        axis.set_title(
            f"Physical order {settings.physical_cycle_order.replace('_', ' → ')} | "
            f"scope {settings.analysis_scope.replace('_', ' ')} | first 40 halves shaded"
        )
        axis.set_xlabel("Pulse number"); axis.set_ylabel("Conductance (uS)"); axis.grid(alpha=0.2)
        self.preview_canvas.draw_idle()

    def _run_analysis(self) -> None:
        if self.prepared is None or self.preview_settings is None:
            return
        try:
            current = self._current_settings()
        except Exception as exc:
            self._show_error("Invalid analysis settings", str(exc)); return
        if current != self.preview_settings:
            QMessageBox.warning(self, "Preview changed", "Settings changed after the preview. Preview again before fitting.")
            self.run_button.setEnabled(False)
            return
        self.run_button.setEnabled(False); self.preview_button.setEnabled(False)
        prepared = self.prepared; settings = self.preview_settings; suggestions = list(self.suggestions)
        self._run_background(
            lambda: analyse_measurement(prepared, settings, suggestions),
            self._analysis_finished,
            "Fitting selected half-cycles…",
        )

    def _analysis_finished(self, value: object) -> None:
        self.preview_button.setEnabled(True); self.run_button.setEnabled(True)
        self.result = value if isinstance(value, AnalysisResult) else None
        if self.result is None:
            return
        self.last_bundle = None
        self.tabs.setTabEnabled(2, True); self.tabs.setCurrentIndex(2)
        self._populate_results()
        self.statusBar().showMessage("Analysis complete. Review results, then create a versioned export bundle.")

    def _populate_results(self) -> None:
        if self.result is None:
            return
        result = self.result; counts = result.segments["status"].value_counts()
        self.result_summary_label.setText(
            f"Analyzed {len(result.segments)} selected half-cycles from {result.summary['segments_detected_all']} detected; "
            f"reliable {int(counts.get('reliable', 0))}, model-inadequate {int(counts.get('model_inadequate', 0))}, "
            f"corrupted {int(counts.get('corrupted_data', 0))}, direction mismatch {int(counts.get('direction_mismatch', 0))}. "
            f"Effective physical-cycle span: {result.summary['effective_selected_cycle_start']}–"
            f"{result.summary['effective_selected_cycle_end']}; physical order: "
            f"{result.settings.physical_cycle_order.replace('_', ' → ')}."
        )
        columns = [
            "half_cycle", "cycle", "direction", "pair_status", "status", "selected_model",
            "dynamic_range_uS", "alpha", "r_squared", "nrmse", "retention_percent", "status_reason",
        ]
        self.result_model.set_frame(result.segments[columns])
        self.result_table.resizeColumnsToContents()
        self.fit_segment_combo.blockSignals(True); self.fit_segment_combo.clear()
        for row in result.segments.itertuples():
            self.fit_segment_combo.addItem(
                f"Half {int(row.half_cycle)} | cycle {int(row.cycle)} {row.direction} | {row.status}",
                int(row.segment_index),
            )
        self.fit_segment_combo.blockSignals(False)
        if self.fit_segment_combo.count():
            self.fit_segment_combo.setCurrentIndex(0); self._draw_selected_fit()

        cycle_details = complete_physical_cycle_fit_table(result.segments)
        cycle_display_columns = [
            "cycle",
            "pot_half_cycle", "pot_status", "pot_selected_model", "pot_dynamic_range_uS",
            "pot_alpha", "pot_alpha_se", "pot_alpha_ci95_low", "pot_alpha_ci95_high",
            "pot_r_squared", "pot_rmse_uS", "pot_nrmse",
            "dep_half_cycle", "dep_status", "dep_selected_model", "dep_dynamic_range_uS",
            "dep_alpha", "dep_alpha_se", "dep_alpha_ci95_low", "dep_alpha_ci95_high",
            "dep_r_squared", "dep_rmse_uS", "dep_nrmse",
        ]
        self.full_cycle_model.set_frame(cycle_details[cycle_display_columns])
        self.full_cycle_table.resizeColumnsToContents()
        self.full_cycle_combo.blockSignals(True); self.full_cycle_combo.clear()
        for row in cycle_details.itertuples():
            self.full_cycle_combo.addItem(
                f"Cycle {int(row.cycle)} | pot: {row.pot_status} | dep: {row.dep_status}",
                int(row.cycle),
            )
        self.full_cycle_combo.blockSignals(False)
        if self.full_cycle_combo.count():
            self.full_cycle_combo.setCurrentIndex(0); self._draw_selected_full_cycle()
        else:
            figure = self.full_cycle_canvas.figure; figure.clear()
            axis = figure.add_subplot(111)
            axis.text(0.5, 0.5, "No selected complete physical cycle contains both halves.",
                      ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off(); self.full_cycle_canvas.draw_idle()

        self._draw_endurance(); self._draw_averages()
        self.average_model.set_frame(result.average_fits)
        self.average_table.resizeColumnsToContents()
        self.export_status_label.setText("Analysis is in memory. Create a versioned result bundle when ready.")
        self.open_results_button.setEnabled(False)

    def _draw_selected_fit(self) -> None:
        if self.result is None or self.fit_segment_combo.count() == 0:
            return
        segment_index = int(self.fit_segment_combo.currentData())
        row_frame = self.result.segments[self.result.segments["segment_index"] == segment_index]
        if row_frame.empty:
            return
        row = row_frame.iloc[0]
        prediction = self.result.predictions[self.result.predictions["segment_index"] == segment_index]
        figure = self.fit_canvas.figure; figure.clear()
        top = figure.add_subplot(211); bottom = figure.add_subplot(212, sharex=top)
        if prediction.empty:
            raw = self.result.prepared.data.iloc[int(row["start_row_index"]):int(row["end_row_index"]) + 1]
            top.plot(np.arange(1, len(raw) + 1), raw["conductance_uS"], "o-", ms=3, label="Measured")
            bottom.text(0.5, 0.5, "Segment was retained but not fitted", ha="center", va="center", transform=bottom.transAxes)
        else:
            top.plot(prediction["pulse_position"], prediction["conductance_measured_uS"], "o", ms=3, label="Measured")
            top.plot(prediction["pulse_position"], prediction["conductance_predicted_uS"], "-", lw=1.5, label=str(row["selected_model"]))
            bottom.plot(prediction["pulse_position"], prediction["residual_uS"], "o-", ms=2.5, lw=0.8)
            bottom.axhline(0, color="black", ls="--", lw=0.8)
        top.set_ylabel("Conductance (uS)"); top.legend(); top.grid(alpha=0.2)
        bottom.set_ylabel("Residual (uS)"); bottom.set_xlabel("Pulse position in half-cycle"); bottom.grid(alpha=0.2)
        top.set_title(f"Physical cycle {int(row['cycle'])} {row['direction']} | {row['status']}")
        self.fit_canvas.draw_idle()
        details = {key: row[key] for key in (
            "pair_status", "status", "status_reason", "selected_model", "alpha", "alpha_se",
            "r_squared", "rmse_uS", "nrmse", "residual_lag1", "fit_note",
        )}
        self.fit_detail_text.setPlainText("\n".join(f"{key}: {_display_value(value)}" for key, value in details.items()))

    def _draw_selected_full_cycle(self) -> None:
        if self.result is None or self.full_cycle_combo.count() == 0:
            return
        cycle = int(self.full_cycle_combo.currentData())
        try:
            point_data = complete_cycle_point_data(self.result, cycle)
        except ValueError:
            return

        figure = self.full_cycle_canvas.figure; figure.clear()
        axis = figure.add_subplot(111)
        colors = {"pot": "#1f77b4", "dep": "#ff7f0e"}
        labels = {"pot": "Potentiation", "dep": "Depression"}
        status_parts: list[str] = []
        for direction in ("pot", "dep"):
            subset = point_data[point_data["direction"] == direction]
            if subset.empty:
                continue
            label = labels[direction]
            axis.plot(
                subset["full_cycle_pulse_position"], subset["conductance_measured_uS"],
                "o", ms=3, color=colors[direction], label=f"{label} measured",
            )
            predicted = subset.dropna(subset=["conductance_predicted_uS"])
            if not predicted.empty:
                model = str(predicted["selected_model"].iloc[0])
                axis.plot(
                    predicted["full_cycle_pulse_position"], predicted["conductance_predicted_uS"],
                    "-", lw=1.7, color=colors[direction], label=f"{label} fit ({model})",
                )
            status_parts.append(f"{direction}: {subset['fit_status'].iloc[0]}")

        first_half = point_data[point_data["half_order"] == 1]
        if not first_half.empty:
            boundary = float(first_half["full_cycle_pulse_position"].max()) + 0.5
            axis.axvline(boundary, color="gray", ls=":", lw=1.0, label="Half-cycle boundary")
        order_label = self.result.settings.physical_cycle_order.replace("_", " → ")
        axis.set_title(f"Complete physical cycle {cycle} ({order_label}) | {', '.join(status_parts)}")
        axis.set_xlabel("Pulse position through complete physical cycle")
        axis.set_ylabel("Conductance (uS)")
        axis.grid(alpha=0.2); axis.legend(fontsize=8, ncol=2)
        self.full_cycle_canvas.draw_idle()
        self.full_cycle_table.selectRow(self.full_cycle_combo.currentIndex())

    def _draw_endurance(self) -> None:
        if self.result is None:
            return
        figure = self.endurance_canvas.figure; figure.clear()
        axes = figure.subplots(3, 1, sharex=True)
        for direction, color in (("pot", "#1f77b4"), ("dep", "#ff7f0e")):
            subset = self.result.segments[self.result.segments["direction"] == direction]
            axes[0].plot(subset["cycle"], subset["dynamic_range_uS"], "o-", ms=3, lw=0.8, color=color, label=direction)
            axes[1].plot(subset["cycle"], subset["retention_percent"], "o-", ms=3, lw=0.8, color=color)
            axes[2].plot(subset["cycle"], subset["alpha"], "o", ms=3, color=color)
        axes[0].set_ylabel("Dynamic range (uS)"); axes[0].legend(); axes[0].grid(alpha=0.2)
        axes[1].set_ylabel("Retention (%)"); axes[1].grid(alpha=0.2)
        for level in (90, 80, 50): axes[1].axhline(level, color="gray", ls=":", lw=0.7)
        axes[2].set_ylabel("Alpha"); axes[2].set_xlabel("Physical cycle"); axes[2].grid(alpha=0.2)
        axes[0].set_title("Selected physical-cycle behavior and endurance")
        self.endurance_canvas.draw_idle()

    def _draw_averages(self) -> None:
        figure = self.average_canvas.figure; figure.clear()
        if self.result is None or self.result.average_predictions.empty:
            axis = figure.add_subplot(111)
            axis.text(0.5, 0.5, "Average fitting not requested or fewer than two eligible segments", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off(); self.average_canvas.draw_idle(); return
        axes = figure.subplots(1, 2, squeeze=False).flatten()
        for axis, direction, color in zip(axes, ("pot", "dep"), ("#1f77b4", "#ff7f0e")):
            subset = self.result.average_predictions[self.result.average_predictions["direction"] == direction]
            if subset.empty:
                axis.set_visible(False); continue
            x = subset["pulse_position"].to_numpy(dtype=float)
            mean = subset["conductance_mean_uS"].to_numpy(dtype=float)
            std = subset["conductance_std_uS"].to_numpy(dtype=float)
            axis.plot(x, mean, "o", ms=3, color=color, label="Mean")
            axis.fill_between(x, mean - std, mean + std, color=color, alpha=0.18, label="±1 SD")
            axis.plot(x, subset["conductance_predicted_uS"], "-", color="#d62728", lw=1.5, label="Fit")
            axis.set_title(direction); axis.set_xlabel("Pulse position"); axis.set_ylabel("Conductance (uS)")
            axis.legend(); axis.grid(alpha=0.2)
        self.average_canvas.draw_idle()

    def _choose_results_directory(self) -> None:
        selected = QFileDialog.getExistingDirectory(self, "Choose results location", self.results_dir_edit.text())
        if selected:
            self.results_dir_edit.setText(selected)

    def _export_results(self) -> None:
        if self.result is None:
            return
        root = Path(self.results_dir_edit.text().strip())
        result = self.result
        self.export_button.setEnabled(False)
        self._run_background(
            lambda: create_artifact_bundle(result, root),
            self._export_finished,
            "Creating versioned reports, figures, and ZIP…",
        )

    def _export_finished(self, value: object) -> None:
        self.export_button.setEnabled(True)
        self.last_bundle = value if isinstance(value, ArtifactBundle) else None
        if self.last_bundle is None:
            return
        self.export_status_label.setText(
            f"Saved {len(self.last_bundle.files)} files to:\n{self.last_bundle.run_directory}\n"
            f"Portable ZIP: {self.last_bundle.zip_path.name}"
        )
        self.open_results_button.setEnabled(True)
        self.statusBar().showMessage("Versioned result bundle created successfully.")

    def _open_last_result(self) -> None:
        if self.last_bundle is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_bundle.run_directory)))

    def _run_background(self, function: Callable[[], object], callback: Callable[[object], None], message: str) -> None:
        thread = QThread(self); worker = FunctionWorker(function); worker.moveToThread(thread)
        self._background.append((thread, worker))
        thread.started.connect(worker.run)
        worker.finished.connect(callback)
        worker.finished.connect(thread.quit)
        worker.failed.connect(self._background_failed)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater); worker.failed.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(lambda: self._forget_background(thread))
        self.statusBar().showMessage(message)
        thread.start()

    def _forget_background(self, thread: QThread) -> None:
        self._background = [pair for pair in self._background if pair[0] is not thread]

    def _background_failed(self, trace: str) -> None:
        self.preview_button.setEnabled(True); self.run_button.setEnabled(True); self.export_button.setEnabled(True)
        summary = trace.strip().splitlines()[-1] if trace.strip() else "Unknown error"
        self._show_error("Operation failed", summary, trace)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._background:
            QMessageBox.information(
                self,
                "Operation still running",
                "An analysis or export is still running. Wait for it to finish before closing the application.",
            )
            event.ignore()
            return
        event.accept()

    def _show_error(self, title: str, message: str, detail: str = "") -> None:
        box = QMessageBox(self); box.setIcon(QMessageBox.Critical); box.setWindowTitle(title); box.setText(message)
        if detail: box.setDetailedText(detail)
        box.exec()
        self.statusBar().showMessage(message)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Memristor PD Analyzer")
    app.setOrganizationName("Memristor PD Analyzer")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
