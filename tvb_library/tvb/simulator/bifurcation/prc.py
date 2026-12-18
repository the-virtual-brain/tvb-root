# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Scientific Package. This package holds all simulators, and
# analysers necessary to run brain-simulations. You can use it stand alone or
# in conjunction with TheVirtualBrain-Framework Package. See content of the
# documentation-folder for more details. See also http://www.thevirtualbrain.org
#
# (c) 2012-2025, Baycrest Centre for Geriatric Care ("Baycrest") and others
#
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
# either version 3 of the License, or (at your option) any later version.
# This program is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
# PARTICULAR PURPOSE.  See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this
# program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#   CITATION:
# When using The Virtual Brain for scientific publications, please cite it as explained here:
# https://www.thevirtualbrain.org/tvb/zwei/neuroscience-publications
#
#

"""Infinitesimal Phase Response Curve (Malkin adjoint) and weakly coupled reduction."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.interpolate import CubicSpline

from tvb.simulator.bifurcation._ext import bif_ext
from tvb.simulator.bifurcation.api import (
    _extract_model_spec,
    _fd_jacobian,
    _make_python_rhs,
)
from tvb.simulator.bifurcation.types import (
    ObservableSpec,
    SpecialPoint,
    _to_json_value,
    eval_observable,
)

_PRC_FIELDS = frozenset({"z_phase", "z_time", "dz_dt", "u"})
_TWO_PI = 2.0 * math.pi
_MIN_GRID = 17
_KNOT_EPS = 1e-12
_ZERO_TOL = 1e-12


def _periodic_phase_spline(phase: np.ndarray, values: np.ndarray) -> CubicSpline:
    """Build a 2*pi-periodic cubic spline for *values* sampled at *phase*."""
    x_per = np.append(phase, float(phase[0]) + _TWO_PI)
    if values.ndim == 1:
        y_per = np.append(values, values[0])
    else:
        y_per = np.vstack([values, values[0:1]])
    return CubicSpline(x_per, y_per, axis=0, bc_type="periodic")


def _eval_coupling_mean(
    coupling_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    u_shifted: np.ndarray,
    u_ref: np.ndarray,
    z_phase: np.ndarray,
) -> float:
    """Evaluate ``mean_k z_phase[k] . coupling_fn(u_shifted[k], u_ref[k])``."""
    n_grid, ndim = u_ref.shape
    acc = 0.0
    for k_idx in range(n_grid):
        g_vec = np.asarray(
            coupling_fn(u_shifted[k_idx], u_ref[k_idx]), dtype=np.float64
        ).ravel()
        if g_vec.size != ndim:
            raise ValueError(
                f"coupling_fn must return a vector of length {ndim}, got size {g_vec.size}."
            )
        acc += float(np.dot(z_phase[k_idx], g_vec))
    return acc / float(n_grid)


@dataclass
class PhaseResponseCurve:
    """Malkin adjoint infinitesimal phase response curve (iPRC) along a limit cycle."""

    model_name: str
    state_names: tuple[str, ...]
    period: float
    omega: float
    t: np.ndarray
    phase: np.ndarray
    u: np.ndarray
    f: np.ndarray
    z_time: np.ndarray
    z_phase: np.ndarray
    dz_dt: np.ndarray
    invariant_error: float
    params: dict[str, float]

    def __post_init__(self) -> None:
        self.model_name = str(self.model_name)
        self.state_names = tuple(str(s) for s in self.state_names)
        self.period = float(self.period)
        self.omega = float(self.omega)
        self.t = np.asarray(self.t, dtype=np.float64).ravel()
        self.phase = np.asarray(self.phase, dtype=np.float64).ravel()
        self.u = np.asarray(self.u, dtype=np.float64)
        self.f = np.asarray(self.f, dtype=np.float64)
        self.z_time = np.asarray(self.z_time, dtype=np.float64)
        self.z_phase = np.asarray(self.z_phase, dtype=np.float64)
        self.dz_dt = np.asarray(self.dz_dt, dtype=np.float64)
        self.invariant_error = float(self.invariant_error)
        self.params = {str(k): float(v) for k, v in self.params.items()}

    def evaluate(
        self,
        phase_rad: float | np.ndarray,
        *,
        field: str = "z_phase",
    ) -> np.ndarray:
        """Evaluate periodic cubic spline of *field* at arbitrary phase(s) modulo 2*pi."""
        if field not in _PRC_FIELDS:
            raise ValueError(
                f"field must be one of {sorted(_PRC_FIELDS)}, got {field!r}."
            )
        data = getattr(self, field)
        spline = _periodic_phase_spline(self.phase, data)
        phase_arr = np.asarray(phase_rad, dtype=np.float64)
        is_scalar = phase_arr.ndim == 0
        phase0 = float(self.phase[0])
        wrapped = phase0 + np.mod(phase_arr.ravel() - phase0, _TWO_PI)
        vals = np.asarray(spline(wrapped), dtype=np.float64)
        if is_scalar:
            return vals[0]
        if phase_arr.ndim == 1:
            return vals
        return vals.reshape(*phase_arr.shape, data.shape[1])

    def interaction_function(
        self,
        coupling_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
        *,
        delay: float = 0.0,
    ) -> dict[str, np.ndarray]:
        """Compute weakly coupled oscillator interaction H(alpha) and odd coupling Gamma(psi)."""
        if not callable(coupling_fn):
            raise TypeError("coupling_fn must be callable as coupling_fn(u_other, u_self).")
        if isinstance(delay, bool):
            raise ValueError(f"delay must be a non-negative finite number, got {delay!r}.")
        delay_val = float(delay)
        if not math.isfinite(delay_val) or delay_val < 0.0:
            raise ValueError(f"delay must be finite and non-negative, got {delay!r}.")

        n_grid = int(self.u.shape[0])
        u_spline = _periodic_phase_spline(self.phase, self.u)
        phase0 = float(self.phase[0])
        alpha = np.linspace(0.0, _TWO_PI, n_grid, endpoint=False)
        h_vals = np.empty(n_grid, dtype=np.float64)
        for m_idx, alpha_m in enumerate(alpha):
            shifted_phase = phase0 + np.mod((self.phase + float(alpha_m)) - phase0, _TWO_PI)
            u_shifted = np.asarray(u_spline(shifted_phase), dtype=np.float64)
            h_vals[m_idx] = _eval_coupling_mean(coupling_fn, u_shifted, self.u, self.z_phase)

        psi = alpha.copy()
        h_spline = _periodic_phase_spline(alpha, h_vals)
        delay_rad = self.omega * delay_val
        h_minus = np.asarray(h_spline(np.mod(-psi - delay_rad, _TWO_PI)), dtype=np.float64)
        h_plus = np.asarray(h_spline(np.mod(psi - delay_rad, _TWO_PI)), dtype=np.float64)
        return {
            "phase": psi,
            "h": h_vals,
            "gamma": h_minus - h_plus,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize this phase response curve to a JSON-compatible dictionary."""
        return {
            "model_name": self.model_name,
            "state_names": list(self.state_names),
            "period": _to_json_value(self.period),
            "omega": _to_json_value(self.omega),
            "t": _to_json_value(self.t),
            "phase": _to_json_value(self.phase),
            "u": _to_json_value(self.u),
            "f": _to_json_value(self.f),
            "z_time": _to_json_value(self.z_time),
            "z_phase": _to_json_value(self.z_phase),
            "dz_dt": _to_json_value(self.dz_dt),
            "invariant_error": _to_json_value(self.invariant_error),
            "params": _to_json_value(self.params),
        }


def _normalize_grid_size(n_grid: int) -> int:
    """Validate and enforce an odd spectral grid size >= 17."""
    if isinstance(n_grid, bool) or not isinstance(n_grid, (int, np.integer)):
        raise ValueError(f"n_grid must be an integer >= {_MIN_GRID}, got {n_grid!r}.")
    n_val = int(n_grid)
    if n_val < _MIN_GRID:
        raise ValueError(f"n_grid must be >= {_MIN_GRID}, got {n_val}.")
    return n_val + (1 if (n_val % 2) == 0 else 0)


def _validate_period(period_val: Any) -> float:
    """Validate that *period_val* is a finite strictly positive real number."""
    err_msg = f"Orbit period must be positive and finite, got {period_val!r}."
    if isinstance(period_val, bool):
        raise ValueError(err_msg)
    try:
        period = float(period_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(err_msg) from exc
    if not math.isfinite(period) or period <= 0.0:
        raise ValueError(err_msg)
    return period


def _validate_orbit_arrays(
    t_raw: Any,
    u_raw: Any,
    ndim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and coerce raw orbit time and state arrays to float64."""
    t_arr = np.asarray(t_raw, dtype=np.float64).ravel()
    u_arr = np.asarray(u_raw, dtype=np.float64)
    if t_arr.size < 4:
        raise ValueError(f"Orbit time grid must contain at least 4 points, got {t_arr.size}.")
    if u_arr.ndim != 2 or u_arr.shape != (t_arr.size, ndim):
        raise ValueError(
            f"Orbit state array must have shape ({t_arr.size}, {ndim}), got {u_arr.shape}."
        )
    if not (np.all(np.isfinite(t_arr)) and np.all(np.isfinite(u_arr))):
        raise ValueError("Orbit time and state arrays must contain only finite numbers.")
    if np.any(np.diff(t_arr) < -_KNOT_EPS):
        raise ValueError("Orbit time grid must be non-decreasing.")
    return t_arr, u_arr


def _looks_half_open_orbit(
    t_arr: np.ndarray,
    u_arr: np.ndarray,
    t_span: float,
    target_period: float,
) -> bool:
    """Return True if *t_arr* stops just shy of *target_period* without closing."""
    if not (0.5 * target_period < t_span < target_period):
        return False
    step_disp = float(np.median(np.linalg.norm(np.diff(u_arr, axis=0), axis=1)))
    close_disp = float(np.linalg.norm(u_arr[-1] - u_arr[0]))
    if close_disp <= 0.25 * step_disp:
        return False
    diffs_t = np.diff(t_arr)
    dt_med = float(np.median(diffs_t))
    dt_max = float(np.max(diffs_t))
    gap = target_period - t_span
    return (
        abs(gap - dt_med) <= 0.5 * dt_med
        or gap <= max(2.5 * dt_max, 0.03 * target_period)
    )


def _normalize_orbit_time(
    t_arr: np.ndarray,
    u_arr: np.ndarray,
    period: float,
    *,
    is_mesh: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize orbit timestamps onto ``[0, 1]`` and close half-open tuple grids."""
    t_span = float(t_arr[-1] - t_arr[0])
    if t_span <= _ZERO_TOL:
        raise ValueError("Orbit time span must be strictly positive.")
    if is_mesh or abs(t_span - 1.0) <= 1e-4:
        return (t_arr - t_arr[0]) / t_span, u_arr

    if _looks_half_open_orbit(t_arr, u_arr, t_span, period):
        t_closed = np.append((t_arr - t_arr[0]) / period, 1.0)
        return t_closed, np.vstack([u_arr, u_arr[0:1]])

    if _looks_half_open_orbit(t_arr, u_arr, t_span, 1.0):
        return np.append(t_arr - t_arr[0], 1.0), np.vstack([u_arr, u_arr[0:1]])

    if abs(t_span - period) <= 0.02 * period:
        return (t_arr - t_arr[0]) / t_span, u_arr

    raise ValueError(
        f"Orbit time span ({t_span:.6g}) is incompatible with period ({period:.6g})."
    )


def _extract_sp_param_overrides(
    orbit: SpecialPoint,
    parm_names: tuple[str, ...],
) -> dict[str, float]:
    """Extract parameter overrides from a continuation SpecialPoint."""
    overrides: dict[str, float] = {}
    if not orbit.param_names:
        return overrides
    p0 = orbit.param_names[0]
    if p0 not in parm_names:
        raise ValueError(f"Orbit parameter {p0!r} is not in model parameters {parm_names}.")
    overrides[p0] = float(orbit.param1)
    if orbit.param2 is not None and len(orbit.param_names) >= 2:
        p1 = orbit.param_names[1]
        if p1 not in parm_names:
            raise ValueError(f"Orbit parameter {p1!r} is not in model parameters {parm_names}.")
        overrides[p1] = float(orbit.param2)
    return overrides


def _extract_special_point_orbit(
    orbit: SpecialPoint,
    ndim: int,
    parm_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    """Extract normalized orbit arrays and overrides from a periodic SpecialPoint."""
    if not orbit._restart or not bool(orbit._restart.get("has_mesh", False)):
        raise ValueError(
            "SpecialPoint orbit must carry periodic-orbit mesh data (_restart['has_mesh']=True)."
        )
    period_raw = orbit.period if orbit.period is not None else orbit._restart.get("period")
    period = _validate_period(period_raw)
    t_raw = orbit._restart.get("t")
    u_raw = orbit._restart.get("ups")
    if t_raw is None or u_raw is None:
        raise ValueError("SpecialPoint._restart is missing 't' or 'ups' mesh arrays.")
    u_sliced = np.asarray(u_raw, dtype=np.float64)
    if u_sliced.ndim == 2 and u_sliced.shape[1] in (2 * ndim, 3 * ndim):
        # 2-param LC restarts (LPC2, PD2, TR2) store [u(t), v(t), ...] in ups.
        u_sliced = u_sliced[:, :ndim]
    t_arr, u_arr = _validate_orbit_arrays(t_raw, u_sliced, ndim)
    t_norm, u_closed = _normalize_orbit_time(t_arr, u_arr, period, is_mesh=True)
    overrides = _extract_sp_param_overrides(orbit, parm_names)
    return t_norm, u_closed, period, overrides


def _extract_orbit_data(
    orbit: Any,
    ndim: int,
    parm_names: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, float, dict[str, float]]:
    """Extract normalized orbit arrays, period, and parameter overrides from *orbit*."""
    if isinstance(orbit, SpecialPoint):
        return _extract_special_point_orbit(orbit, ndim, parm_names)
    if isinstance(orbit, (tuple, list)) and len(orbit) == 3:
        t_in, u_in, period_in = orbit
        period = _validate_period(period_in)
        t_arr, u_arr = _validate_orbit_arrays(t_in, u_in, ndim)
        t_norm, u_closed = _normalize_orbit_time(t_arr, u_arr, period, is_mesh=False)
        return t_norm, u_closed, period, {}
    raise ValueError(
        "orbit must be a periodic-orbit SpecialPoint (with mesh data) or a "
        "(t_orbit, u_orbit, period) 3-tuple."
    )


def _resample_periodic_orbit(
    t_norm: np.ndarray,
    u_raw: np.ndarray,
    n_grid: int,
) -> np.ndarray:
    """Deduplicate mesh knots and interpolate periodically onto *n_grid* uniform points."""
    keep_idx = [0]
    last_t = float(t_norm[0])
    for idx in range(1, int(t_norm.size)):
        if float(t_norm[idx]) - last_t > _KNOT_EPS:
            keep_idx.append(idx)
            last_t = float(t_norm[idx])
    t_unique = t_norm[keep_idx].copy()
    u_unique = u_raw[keep_idx].copy()
    if t_unique.size < 4:
        raise ValueError("Orbit must contain at least 4 distinct time points.")
    t_unique[0] = 0.0
    t_unique[-1] = 1.0
    u_unique[-1] = u_unique[0]
    spline = CubicSpline(t_unique, u_unique, axis=0, bc_type="periodic")
    tau = np.linspace(0.0, 1.0, n_grid, endpoint=False)
    return np.asarray(spline(tau), dtype=np.float64)


def _apply_param_overrides(
    spec: Any,
    overrides: dict[str, float],
) -> tuple[dict[str, float], np.ndarray | None]:
    """Apply active continuation parameter overrides to parameter dict and C++ vector."""
    params_dict = dict(spec.params_dict)
    params_vec = None if spec.params_vec is None else spec.params_vec.copy()
    for pname, pval in overrides.items():
        params_dict[pname] = float(pval)
        if params_vec is not None and pname in spec.parm_names:
            params_vec[spec.parm_names.index(pname)] = float(pval)
    return params_dict, params_vec


def _eval_orbit_field_and_jac(
    spec: Any,
    u_grid: np.ndarray,
    params_vec: np.ndarray | None,
    overrides: dict[str, float],
    use_analytic_jac: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate vector field and state Jacobian along *u_grid*."""
    n_grid, ndim = u_grid.shape
    f_grid = np.empty((n_grid, ndim), dtype=np.float64)
    jac_grid = np.empty((n_grid, ndim, ndim), dtype=np.float64)

    if spec.use_cpp and use_analytic_jac:
        if hasattr(bif_ext, "eval_node_jac_batch"):
            fg, jg = bif_ext.eval_node_jac_batch(
                spec.model_name,
                u_grid,
                params_vec,
                spec.coupling_cpp,
                spec.local_coupling_cpp,
                spec.nu,
                spec.nv,
                spec.neural_ode_spec,
            )
            return np.asarray(fg, dtype=np.float64), np.asarray(jg, dtype=np.float64)
        for k_idx in range(n_grid):
            fk, jk, _ = bif_ext.eval_node_jac(
                spec.model_name,
                u_grid[k_idx],
                params_vec,
                (),
                spec.coupling_cpp,
                spec.local_coupling_cpp,
                spec.nu,
                spec.nv,
                spec.neural_ode_spec,
            )
            f_grid[k_idx] = fk
            jac_grid[k_idx] = jk
        return f_grid, jac_grid

    active_names = tuple(overrides.keys())
    _, rhs_raw = _make_python_rhs(spec, active_params=active_names)
    if active_names:
        active_vals = np.array([overrides[k] for k in active_names], dtype=np.float64)
        rhs_raw(u_grid[0], active_vals)

    def _rhs_fixed(state: np.ndarray) -> np.ndarray:
        return rhs_raw(state, None)

    for k_idx in range(n_grid):
        u_pt = u_grid[k_idx]
        f_grid[k_idx] = _rhs_fixed(u_pt)
        jac_grid[k_idx] = _fd_jacobian(_rhs_fixed, u_pt)
    return f_grid, jac_grid


def _fourier_diff_matrix(n_grid: int) -> np.ndarray:
    """Build the odd-N Fourier spectral differentiation matrix on [0, 1)."""
    idx = np.arange(n_grid, dtype=np.int64)
    diff_idx = idx[:, None] - idx[None, :]
    sign = np.where((diff_idx % 2) == 0, 1.0, -1.0)
    sin_term = np.sin(math.pi * diff_idx / float(n_grid))
    np.fill_diagonal(sin_term, 1.0)
    diff_mat = math.pi * sign / sin_term
    np.fill_diagonal(diff_mat, 0.0)
    return diff_mat


def _orient_orbit_forward(
    u_grid: np.ndarray,
    f_grid: np.ndarray,
    jac_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-orient backwards-parametrized tuple orbits so phase increases along +f."""
    diff_mat = _fourier_diff_matrix(int(u_grid.shape[0]))
    if float(np.sum((diff_mat @ u_grid) * f_grid)) >= 0.0:
        return u_grid, f_grid, jac_grid
    return (
        np.concatenate([u_grid[:1], u_grid[:0:-1]], axis=0),
        np.concatenate([f_grid[:1], f_grid[:0:-1]], axis=0),
        np.concatenate([jac_grid[:1], jac_grid[:0:-1]], axis=0),
    )


def _solve_adjoint_prc(
    u_grid: np.ndarray,
    f_grid: np.ndarray,
    jac_grid: np.ndarray,
    period: float,
) -> np.ndarray:
    """Solve the scale-invariant bordered Fourier adjoint system for ``z_time``."""
    n_grid, ndim = u_grid.shape
    diff_mat = _fourier_diff_matrix(n_grid)

    op_adj = np.kron(diff_mat, np.eye(ndim, dtype=np.float64))
    for k_idx in range(n_grid):
        sl = slice(k_idx * ndim, (k_idx + 1) * ndim)
        op_adj[sl, sl] += period * jac_grid[k_idx].T

    c_vec = f_grid.reshape(-1) / float(n_grid)
    c_norm2 = float(np.dot(c_vec, c_vec))
    if c_norm2 <= 1e-30:
        raise ValueError("Vector field along the orbit is near zero; cannot compute PRC.")
    reg_scale = float(np.dot(op_adj.ravel(), op_adj.ravel())) / c_norm2
    lhs = op_adj.T @ op_adj + reg_scale * np.outer(c_vec, c_vec)
    z_vec = np.linalg.solve(lhs, reg_scale * c_vec)
    z_time = z_vec.reshape(n_grid, ndim)
    mean_dot = float(np.mean(np.sum(z_time * f_grid, axis=1)))
    if abs(mean_dot) <= _ZERO_TOL:
        raise ValueError("Adjoint PRC normalization failed (z . f is near zero).")
    z_time /= mean_dot
    return z_time


def _try_cpp_adjoint_prc(
    spec: Any,
    u_grid: np.ndarray,
    f_grid: np.ndarray,
    period: float,
    params_vec: np.ndarray | None,
) -> np.ndarray | None:
    """Compute Malkin adjoint ``z_time`` in C++ when converged; else return None."""
    if not (spec.use_cpp and hasattr(bif_ext, "compute_adjoint_prc")):
        return None
    n_grid = int(u_grid.shape[0])
    try:
        cfg = bif_ext.PrcConfig()
        cfg.n_phase = n_grid
        res = bif_ext.compute_adjoint_prc(
            spec.model_name,
            u_grid,
            n_grid,
            float(period),
            cfg,
            params_vec,
            spec.coupling_cpp,
            spec.local_coupling_cpp,
            spec.nu,
            spec.nv,
            spec.neural_ode_spec,
        )
    except (RuntimeError, ValueError) as exc:
        warnings.warn(
            f"C++ adjoint PRC unavailable ({exc}); falling back to Python.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
    if float(res.max_cycle_drift) > 1e-5 or not np.all(np.isfinite(res.Z)):
        return None
    z_time = np.asarray(res.Z, dtype=np.float64) / float(res.omega)
    inv_err = float(np.max(np.abs(np.sum(z_time * f_grid, axis=1) - 1.0)))
    return z_time if inv_err <= 1e-4 else None


def compute_prc(
    model: Any,
    orbit: SpecialPoint | tuple[np.ndarray, np.ndarray, float],
    *,
    n_grid: int = 129,
    align_max: ObservableSpec | None = None,
    coupling: Any = None,
    local_coupling: Any = None,
    use_analytic_jac: bool = True,
) -> PhaseResponseCurve:
    """Compute the Malkin adjoint infinitesimal Phase Response Curve of a periodic orbit.

    Parameters
    ----------
    model : tvb.simulator.models.Model
        TVB neural mass model instance.
    orbit : SpecialPoint or (t_orbit, u_orbit, period)
        Periodic-orbit restart ``SpecialPoint`` carrying mesh arrays, or a
        3-tuple of time array, ``(n_pts, ndim)`` trajectory array, and period.
    n_grid : int, optional
        Spectral collocation grid size (forced odd and >= 17; default ``129``).
    align_max : int, str, or callable, optional
        Observable whose peak defines phase ``0`` (default ``None``).
    coupling, local_coupling : float or sequence, optional
        Optional constant coupling values matching continuation settings.
    use_analytic_jac : bool, optional
        Use exact C++ ``Dual<double>`` Jacobians when available (default ``True``).

    Returns
    -------
    PhaseResponseCurve
        Adjoint PRC container with ``z_time``, ``z_phase``, derivative PRC ``dz_dt``
        (``dz_time / dt``), interpolation via ``evaluate()``, and weakly coupled
        ``interaction_function()``.
    """
    n_eff = _normalize_grid_size(n_grid)
    spec = _extract_model_spec(model, coupling=coupling, local_coupling=local_coupling)
    t_norm, u_raw, period, overrides = _extract_orbit_data(
        orbit, spec.ndim, spec.parm_names
    )
    u_grid = _resample_periodic_orbit(t_norm, u_raw, n_eff)

    params_dict, params_vec = _apply_param_overrides(spec, overrides)
    f_grid, jac_grid = _eval_orbit_field_and_jac(
        spec, u_grid, params_vec, overrides, bool(use_analytic_jac)
    )
    u_grid, f_grid, jac_grid = _orient_orbit_forward(u_grid, f_grid, jac_grid)
    shift = (
        int(np.argmax(eval_observable(u_grid, spec.state_names, align_max)))
        if align_max is not None
        else 0
    )
    z_time = (
        _try_cpp_adjoint_prc(spec, u_grid, f_grid, period, params_vec)
        if use_analytic_jac
        else None
    )
    if z_time is None:
        z_time = _solve_adjoint_prc(u_grid, f_grid, jac_grid, period)

    if shift > 0:
        u_grid = np.roll(u_grid, -shift, axis=0)
        f_grid = np.roll(f_grid, -shift, axis=0)
        jac_grid = np.roll(jac_grid, -shift, axis=0)
        z_time = np.roll(z_time, -shift, axis=0)

    tau = np.linspace(0.0, 1.0, n_eff, endpoint=False)
    omega = _TWO_PI / period
    z_phase = omega * z_time
    dz_dt = -np.einsum("kji,kj->ki", jac_grid, z_time)
    inv_err = float(np.max(np.abs(np.sum(z_time * f_grid, axis=1) - 1.0)))

    return PhaseResponseCurve(
        model_name=spec.model_name,
        state_names=spec.state_names,
        period=period,
        omega=omega,
        t=tau * period,
        phase=_TWO_PI * tau,
        u=u_grid,
        f=f_grid,
        z_time=z_time,
        z_phase=z_phase,
        dz_dt=dz_dt,
        invariant_error=inv_err,
        params=params_dict,
    )


__all__ = ["PhaseResponseCurve", "compute_prc"]
