"""Finite measured-range conductance models and fit diagnostics.

The models describe only the observed pulse interval. They do not extrapolate or label
an operational endpoint as a physical asymptote.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares


@dataclass
class ModelFit:
    model_name: str
    success: bool
    prediction: np.ndarray
    parameters: dict[str, float] = field(default_factory=dict)
    parameter_se: dict[str, float] = field(default_factory=dict)
    parameter_ci95: dict[str, tuple[float, float]] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    aicc: float = np.nan
    note: str = ""


def linear_progression(x: np.ndarray) -> np.ndarray:
    """Progress from measured start to measured end with constant update size."""

    return np.asarray(x, dtype=float)


def exponential_progression(x: np.ndarray, alpha: float) -> np.ndarray:
    """Finite-range normalized exponential progression.

    F(x, alpha) = expm1(alpha*x) / expm1(alpha), for x in [0, 1].
    alpha = 0 is the linear limit. Positive alpha is back-loaded (convex), while
    negative alpha is front-loaded (concave). F(0)=0 and F(1)=1, so no behavior
    beyond the measured pulse range is claimed.
    """

    x_array = np.asarray(x, dtype=float)
    if abs(alpha) < 1e-7:
        # First-order expansion around the removable singularity at alpha=0.
        return x_array + 0.5 * alpha * x_array * (x_array - 1.0)
    return np.expm1(alpha * x_array) / np.expm1(alpha)


def conductance_curve(
    x: np.ndarray,
    g_start: float,
    g_end: float,
    progression: np.ndarray,
) -> np.ndarray:
    return g_start + (g_end - g_start) * progression


def _metrics(observed: np.ndarray, predicted: np.ndarray, dynamic_range: float) -> dict[str, float]:
    residual = observed - predicted
    ss_res = float(np.sum(residual**2))
    centered = observed - float(np.mean(observed))
    ss_tot = float(np.sum(centered**2))
    rmse = float(np.sqrt(np.mean(residual**2)))
    mae = float(np.mean(np.abs(residual)))
    scale = max(abs(dynamic_range), float(np.ptp(observed)), np.finfo(float).eps)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > np.finfo(float).eps else np.nan
    if len(residual) > 2 and np.std(residual[:-1]) > 0 and np.std(residual[1:]) > 0:
        lag1 = float(np.corrcoef(residual[:-1], residual[1:])[0, 1])
    else:
        lag1 = np.nan
    durbin_watson = float(np.sum(np.diff(residual) ** 2) / ss_res) if ss_res > 0 else np.nan
    return {
        "r_squared": float(r_squared),
        "rmse_uS": rmse,
        "nrmse": rmse / scale,
        "mae_uS": mae,
        "residual_lag1": lag1,
        "durbin_watson": durbin_watson,
        "rss": ss_res,
    }


def _aicc(rss: float, n_points: int, n_parameters: int) -> float:
    if n_points <= n_parameters + 1:
        return np.inf
    safe_rss = max(float(rss), np.finfo(float).tiny)
    aic = n_points * np.log(safe_rss / n_points) + 2 * n_parameters
    return float(aic + (2 * n_parameters * (n_parameters + 1)) / (n_points - n_parameters - 1))


def fit_linear(observed: np.ndarray, g_start: float, g_end: float) -> ModelFit:
    g = np.asarray(observed, dtype=float)
    x = np.linspace(0.0, 1.0, len(g))
    prediction = conductance_curve(x, g_start, g_end, linear_progression(x))
    metrics = _metrics(g, prediction, g_end - g_start)
    # Both operational endpoint levels are estimated from the measured data.
    aicc = _aicc(metrics["rss"], len(g), n_parameters=2)
    return ModelFit(
        model_name="linear",
        success=True,
        prediction=prediction,
        parameters={"alpha": np.nan},
        parameter_se={"alpha": np.nan},
        parameter_ci95={"alpha": (np.nan, np.nan)},
        metrics=metrics,
        aicc=aicc,
        note="Linear finite-range baseline selected; nonlinear alpha was not estimated.",
    )


def fit_normalized_exponential(
    observed: np.ndarray,
    g_start: float,
    g_end: float,
    alpha_bound: float = 20.0,
    robust: bool = False,
) -> ModelFit:
    """Fit one signed nonlinearity parameter inside the measured interval."""

    g = np.asarray(observed, dtype=float)
    x = np.linspace(0.0, 1.0, len(g))
    loss = "soft_l1" if robust else "linear"

    def residual(theta: np.ndarray) -> np.ndarray:
        progression = exponential_progression(x, float(theta[0]))
        return conductance_curve(x, g_start, g_end, progression) - g

    best = None
    for initial in (-8.0, -3.0, -0.5, 0.0, 0.5, 3.0, 8.0):
        initial_clipped = float(np.clip(initial, -alpha_bound + 1e-6, alpha_bound - 1e-6))
        candidate = least_squares(
            residual,
            x0=np.array([initial_clipped]),
            bounds=(-alpha_bound, alpha_bound),
            loss=loss,
            max_nfev=4000,
        )
        candidate_rss = float(np.sum(residual(candidate.x) ** 2))
        if best is None or candidate_rss < best[0]:
            best = (candidate_rss, candidate)

    assert best is not None
    _, result = best
    alpha = float(result.x[0])
    prediction = conductance_curve(x, g_start, g_end, exponential_progression(x, alpha))
    metrics = _metrics(g, prediction, g_end - g_start)
    aicc = np.nan if robust else _aicc(metrics["rss"], len(g), n_parameters=3)

    alpha_se = np.nan
    ci = (np.nan, np.nan)
    dof = len(g) - 3
    if not robust and result.success and result.jac.size and dof > 0:
        information = float(result.jac[:, 0] @ result.jac[:, 0])
        if information > np.finfo(float).eps:
            variance = metrics["rss"] / dof / information
            alpha_se = float(np.sqrt(max(variance, 0.0)))
            ci = (alpha - 1.96 * alpha_se, alpha + 1.96 * alpha_se)

    at_bound = abs(alpha) >= alpha_bound * 0.999
    note = result.message
    if robust:
        note = (
            "Exploratory robust soft-L1 fit; Gaussian AICc and conventional parameter "
            "confidence intervals are intentionally omitted. " + note
        )
    if at_bound:
        note = f"{note} Nonlinearity reached the configured bound."
    return ModelFit(
        model_name="finite_range_exponential",
        success=bool(result.success and np.isfinite(alpha)),
        prediction=prediction,
        parameters={"alpha": alpha},
        parameter_se={"alpha": alpha_se},
        parameter_ci95={"alpha": ci},
        metrics=metrics,
        aicc=aicc,
        note=note,
    )


def compare_models(
    observed: np.ndarray,
    g_start: float,
    g_end: float,
    alpha_bound: float = 20.0,
    robust: bool = False,
    aicc_improvement: float = 2.0,
) -> tuple[ModelFit, dict[str, ModelFit]]:
    """Compare the nonlinear model with the required linear baseline.

    The exponential model is selected only when its AICc is at least
    ``aicc_improvement`` lower than the linear model. This avoids reporting
    nonlinearity when the extra parameter is not supported by the data.
    """

    linear = fit_linear(observed, g_start, g_end)
    exponential = fit_normalized_exponential(
        observed,
        g_start,
        g_end,
        alpha_bound=alpha_bound,
        robust=robust,
    )
    if robust:
        # Robust mode is explicitly exploratory: likelihood-based AICc values and
        # conventional confidence intervals are not reported for either candidate.
        linear.aicc = np.nan
        linear.note = "Exploratory robust comparison; Gaussian AICc is intentionally omitted."
        # Use a transparent predictive-error heuristic without inferential claims.
        selected = (
            exponential
            if exponential.success
            and exponential.metrics["nrmse"] < linear.metrics["nrmse"] * 0.98
            else linear
        )
    else:
        selected = (
            exponential
            if exponential.success and exponential.aicc + aicc_improvement < linear.aicc
            else linear
        )
    return selected, {"linear": linear, "finite_range_exponential": exponential}
