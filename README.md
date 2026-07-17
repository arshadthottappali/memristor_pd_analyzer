# Memristor PD Analyzer

A native Windows desktop application for scientifically traceable analysis of memristor potentiation/depression pulse measurements. The interface is built with PySide6 and runs locally without a browser or localhost server.

The analyzer preserves raw files, validates measurement structure, previews segmentation and physical cycle pairing, compares finite measured-range models, reports uncertainty and limitations, analyzes endurance, and creates versioned report bundles.

## Easiest Windows use: portable application

Download and extract `MemristorPDAnalyzer-portable-windows.zip`, keep the extracted folder together, and double-click:

```text
MemristorPDAnalyzer.exe
```

The portable build does not install software, modify the registry, or normally require administrator permission. It includes Python and the required libraries. Results default to:

```text
Documents\Memristor PD Analyzer Results
```

The executable is not digitally signed. Windows SmartScreen, antivirus software, or an organizational application-control policy may warn about or block it. This is separate from administrator installation permission. On a managed work computer, ask IT to approve the executable if policy blocks it.

## Run from source on Windows

Python 3.11 or newer is required.

1. Run `setup_windows.bat` once.
2. Run `start_app.bat` whenever you want to open the desktop application.

The setup uses a short virtual-environment path under the current user profile to avoid Windows long-path problems and does not require system-wide package installation.

## Analysis workflow

1. Select one `.dat`, `.txt`, `.csv`, or `.tsv` file.
2. Confirm the detected pulse, voltage, current, optional resistance columns, units, and read voltage.
3. Review data-quality warnings and advisory protocol detection.
4. Confirm potentiation/depression pulse counts and the first retained half-cycle.
5. Confirm the physical full-cycle order and inspect the segmentation/pairing preview.
6. Choose all data, a complete physical-cycle range, or a half-cycle range to fit.
7. Run the analysis, inspect individual fits and endurance, and save a versioned result bundle.

Raw input bytes are never modified. Missing values are not silently interpolated.

## Physical cycles and selected ranges

The application separates two concepts:

- **First retained half-cycle:** the direction observed at the beginning of the loaded analysis data.
- **Physical cycle order:** either potentiation → depression or depression → potentiation, based on the experimental protocol.

This prevents a leading second-half from being incorrectly paired with the following first-half. Leading and trailing unpaired halves remain explicit in `segmentation_plan.csv`.

Available fitting scopes are:

- **All half-cycles:** analyze every segmented half, including explicit incomplete or unpaired halves.
- **Selected complete physical cycles:** fit both halves only when the physical pair is structurally complete and its inclusive cycle number is inside the requested range.
- **Selected half-cycles:** fit an inclusive range based on acquisition-order half-cycle numbers.

For example, requesting complete physical cycles 50–250 fits only the overlap with complete cycles actually available in the file. The preview reports the available and selected counts before confirmation.

Each potentiation and depression half is fitted separately. A single monotonic model is not fitted across an up-and-down full cycle. Full-cycle grouping is used for pairing, range selection, endurance, and comparison.

An optional secondary output fits direction-specific mean curves over the selected range. Individual-cycle fits remain primary because averaging can hide drift, degradation, instability, and cycle-to-cycle variability.

Retention is normalized separately for each direction to the median dynamic range of the first selected 10% of eligible segments (at least three when available). When a selected range is analyzed, this is a selected-scope baseline, not the beginning of the full experiment.

## Scientific model

The required baseline is a linear finite-range update. It is compared with the signed normalized exponential:

```text
G(x) = G_start + (G_end - G_start) * expm1(alpha*x) / expm1(alpha), 0 <= x <= 1
```

Negative `alpha` is front-loaded, positive `alpha` is back-loaded, and `alpha = 0` is the linear limit. Operational endpoints are robust medians within the measured pulse interval. The model does not extrapolate beyond measured pulses and does not establish a microscopic switching mechanism.

Standard least-squares mode uses AICc to determine whether the nonlinear parameter is supported relative to the linear baseline. Optional soft-L1 mode is exploratory and intentionally omits Gaussian AICc and conventional alpha confidence intervals.

Valid but poorly described behavior remains visible as model-inadequate or direction-mismatched. Only corrupted measurements are excluded automatically from fitting.

## Versioned outputs

Every saved run is non-overwriting and includes:

- Immutable raw-input copy and SHA-256 provenance
- Cleaned data retaining malformed measurement positions
- Complete segmentation and physical-pairing plan
- Selected all/reliable/flagged segment tables
- Point-level measured values, predictions, and residuals
- Optional selected-cycle average fits and point data
- Word scientific report and Excel workbook
- PNG and SVG figures with corresponding CSV plot data
- Settings, quality-control, model, dependency, and platform metadata
- Artifact SHA-256 manifest and a ZIP archive

## Build the portable Windows package

Run:

```text
build_portable_windows.bat
```

The exact build dependencies are pinned in `requirements-build.txt`. The build creates:

```text
dist\MemristorPDAnalyzer\MemristorPDAnalyzer.exe
dist\MemristorPDAnalyzer-portable-windows.zip
```

The one-folder form is intentional: it starts faster and is less likely to trigger security software than a self-extracting one-file executable.

## Optional legacy Streamlit interface

The earlier browser interface remains in `app.py` for comparison. Install `requirements-streamlit.txt` and run Streamlit manually if needed. The supported primary interface is `desktop_app.py`.

## Important limitations

- Cycle-to-cycle variation from one file is not device-to-device variation.
- Programming voltage and pulse width remain unknown unless entered by the user.
- Resistance is optional and is mainly a consistency check when current and read voltage are available.
- Selected-range average curves can hide nonstationarity and must not replace individual-cycle evidence.
- The application is a characterization tool, not proof of a material-switching mechanism.
- Generated results, build folders, portable binaries, and measurement files should not be committed to source control.
