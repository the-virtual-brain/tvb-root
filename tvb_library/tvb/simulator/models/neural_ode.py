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
# This program is free software: you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software Foundation,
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

"""Small MLP Neural ODE neural mass model.

Represents node-level local dynamics as a small feedforward neural network
taking all state variables, long-range coupling inputs, optional surface local
coupling inputs, and optional conditioning parameters and outputting the
time-derivatives of all state variables:

.. math::
    \\dot{x} = s_{\\mathrm{out}} \\odot \\mathrm{MLP}_\\theta\\!
        \\big((u - \\mu_{\\mathrm{in}}) \\odot \\sigma^{-1}_{\\mathrm{in}}\\big)
        + b_{\\mathrm{out}},
    \\qquad u = [x, c, \\ell, p].

Supports pure-NumPy execution (``backend="python"``) as well as native C++17
SIMD execution, parallel parameter sweeps (``SweepRunner``), exact forward-mode
Jacobians, and single-pass analytical reverse-mode adjoint training
(``AdjointRunner`` / ``tvb.simulator.fit``).
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .base import Model


_ACTIVATION_NAMES = ("tanh", "silu", "leaky_relu", "softplus", "elu")
_MAX_HIDDEN_LAYERS = 7
_MAX_WIDTH = 128
_MAX_IN_DIM = 64
_MAX_OUT_DIM = 32
_RESERVED_ATTRS = frozenset(
    {
        "state_variables",
        "variables_of_interest",
        "cvar",
        "stvar",
        "coupling_terms",
        "state_variable_range",
        "state_variable_boundaries",
        "state_variable_mask",
        "non_integrated_variables",
        "number_of_modes",
        "parameter_names",
        "param_names",
        "param_values",
        "hidden_dims",
        "activation",
        "leaky_slope",
        "n_lc_channels",
        "weights",
        "in_mean",
        "in_inv_std",
        "out_scale",
        "out_bias",
        "dfun",
        "observe",
        "configure",
    }
)
_INIT_OPTION_DEFAULTS: Dict[str, Any] = {
    "stvar": None,
    "variables_of_interest": None,
    "state_variable_range": None,
    "state_variable_boundaries": None,
    "leaky_slope": 0.01,
    "n_lc_channels": 0,
    "hidden_init_scale": None,
    "output_init_scale": 0.05,
    "in_mean": None,
    "in_inv_std": None,
    "out_scale": None,
    "out_bias": None,
    "number_of_modes": 1,
}


def _pop_known_options(
    fn_name: str, options: Dict[str, Any], defaults: Mapping[str, Any]
) -> Dict[str, Any]:
    """Validate optional keyword arguments against *defaults* and apply fallbacks."""
    resolved = dict(defaults)
    for key, val in options.items():
        if key not in defaults:
            raise TypeError(f"{fn_name}() got an unexpected keyword argument {key!r}")
        resolved[key] = val
    return resolved


def _apply_activation_np(z: np.ndarray, activation: str, leaky_slope: float) -> np.ndarray:
    """Apply MLP hidden activation in NumPy (matching C++ kernel formulas)."""
    zf = np.asarray(z, dtype=np.float32)
    if activation == "tanh":
        return np.tanh(zf).astype(np.float32, copy=False)
    if activation == "silu":
        with np.errstate(over="ignore", under="ignore"):
            sig = np.where(
                zf >= 0.0,
                1.0 / (1.0 + np.exp(-zf)),
                np.exp(zf) / (1.0 + np.exp(zf)),
            )
        return (zf * sig).astype(np.float32, copy=False)
    if activation == "leaky_relu":
        return np.where(zf > 0.0, zf, np.float32(leaky_slope) * zf).astype(
            np.float32, copy=False
        )
    if activation == "softplus":
        with np.errstate(over="ignore", under="ignore"):
            out = np.where(
                zf > 30.0,
                zf,
                np.where(zf < -30.0, np.exp(zf), np.log1p(np.exp(zf))),
            )
        return out.astype(np.float32, copy=False)
    if activation == "elu":
        with np.errstate(over="ignore", under="ignore"):
            out = np.where(zf > 0.0, zf, np.expm1(zf))
        return out.astype(np.float32, copy=False)
    raise ValueError(
        f"Unsupported NeuralODE activation {activation!r}; "
        f"expected one of {_ACTIVATION_NAMES}"
    )


def _init_mlp_weights(
    layer_dims: Sequence[int],
    *,
    activation: str,
    seed: int = 42,
    hidden_init_scale: Optional[float] = None,
    output_init_scale: float = 0.05,
) -> np.ndarray:
    """Initialize flat float32 MLP weights ``[W_0, b_0, ..., W_{L-1}, b_{L-1}]``.

    Uses Xavier/Glorot (or Kaiming for ``leaky_relu``) on hidden layers and a
    small scale on the output layer with zero biases so untrained Neural ODEs
    start near ``dx = 0`` and remain stable over initial rollout horizons.
    """
    rng = np.random.default_rng(int(seed))
    parts: List[np.ndarray] = []
    n_layers = len(layer_dims) - 1
    for li in range(n_layers):
        in_d = int(layer_dims[li])
        out_d = int(layer_dims[li + 1])
        is_last = li == n_layers - 1
        if is_last:
            std = float(output_init_scale) / max(np.sqrt(float(in_d)), 1.0)
        elif hidden_init_scale is not None:
            std = float(hidden_init_scale)
        elif activation == "leaky_relu":
            std = float(np.sqrt(2.0 / max(in_d, 1)))
        else:
            std = float(np.sqrt(2.0 / max(in_d + out_d, 1)))
        w_mat = rng.normal(0.0, std, size=(out_d, in_d)).astype(np.float32)
        b_vec = np.zeros((out_d,), dtype=np.float32)
        parts.append(w_mat.ravel())
        parts.append(b_vec)
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


def _validate_state_variables(state_variables: Sequence[str]) -> Tuple[str, ...]:
    svars = tuple(str(s) for s in state_variables)
    if not svars or len(svars) > _MAX_OUT_DIM:
        raise ValueError(
            f"NeuralODE requires 1..{_MAX_OUT_DIM} state variables, got {len(svars)}"
        )
    if len(set(svars)) != len(svars):
        raise ValueError(f"Duplicate state_variables in NeuralODE: {svars}")
    for sv in svars:
        if not sv.isidentifier():
            raise ValueError(
                f"NeuralODE state variable {sv!r} must be a valid Python identifier"
            )
    return svars


def _validate_index_array(
    indices: Optional[Sequence[int]],
    n_svar: int,
    name: str,
    fallback: Optional[np.ndarray] = None,
) -> np.ndarray:
    if indices is None:
        if fallback is not None:
            return fallback.copy()
        arr = np.array([0], dtype=np.int32)
    else:
        arr = np.asarray(indices, dtype=np.int32).ravel()
    if arr.size > 0 and (int(np.min(arr)) < 0 or int(np.max(arr)) >= n_svar):
        raise ValueError(
            f"{name} indices {arr.tolist()} out of range for nvar={n_svar}"
        )
    return arr


def _normalize_sv_range(
    state_variable_range: Optional[Mapping[str, Any]], svars: Tuple[str, ...]
) -> Dict[str, np.ndarray]:
    if state_variable_range is None:
        return {sv: np.array([-1.0, 1.0], dtype=np.float64) for sv in svars}
    out = {
        str(k): np.asarray(v, dtype=np.float64).copy()
        for k, v in state_variable_range.items()
    }
    for sv in svars:
        out.setdefault(sv, np.array([-1.0, 1.0], dtype=np.float64))
    return out


def _resolve_param_names(param_names: Sequence[str]) -> Tuple[str, ...]:
    pnames = tuple(str(p) for p in param_names)
    if len(set(pnames)) != len(pnames):
        raise ValueError(f"Duplicate param_names in NeuralODE: {pnames}")
    for pn in pnames:
        if pn in _RESERVED_ATTRS:
            raise ValueError(
                f"Conditioning parameter name {pn!r} collides with a reserved NeuralODE attribute"
            )
    return pnames


def _resolve_param_values(
    pnames: Tuple[str, ...],
    param_values: Optional[Union[Mapping[str, Any], Sequence[Any]]],
) -> Dict[str, np.ndarray]:
    if param_values is None:
        return {pn: np.array([0.0], dtype=np.float64) for pn in pnames}
    if isinstance(param_values, Mapping):
        unknown = set(param_values.keys()) - set(pnames)
        if unknown:
            raise ValueError(
                f"Unknown param_values keys {sorted(unknown)} not in param_names={pnames}"
            )
        return {
            pn: np.atleast_1d(np.asarray(param_values.get(pn, 0.0), dtype=np.float64)).copy()
            for pn in pnames
        }
    seq = list(param_values)
    if len(seq) != len(pnames):
        raise ValueError(
            f"param_values length ({len(seq)}) != len(param_names) ({len(pnames)})"
        )
    return {
        pn: np.atleast_1d(np.asarray(v, dtype=np.float64)).copy()
        for pn, v in zip(pnames, seq)
    }


def _validate_mlp_architecture(
    hidden_dims: Sequence[int],
    activation: str,
    leaky_slope: float,
    n_lc_channels: int,
) -> Tuple[Tuple[int, ...], str, float, int]:
    hdims = tuple(int(h) for h in hidden_dims)
    if not hdims or len(hdims) > _MAX_HIDDEN_LAYERS:
        raise ValueError(
            f"hidden_dims must have 1..{_MAX_HIDDEN_LAYERS} entries, got {hdims}"
        )
    if any(h < 1 or h > _MAX_WIDTH for h in hdims):
        raise ValueError(f"hidden_dims width must be in [1, {_MAX_WIDTH}], got {hdims}")
    act = str(activation).lower()
    if act not in _ACTIVATION_NAMES:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {_ACTIVATION_NAMES}"
        )
    lslope = float(leaky_slope)
    if not np.isfinite(lslope):
        raise ValueError("leaky_slope must be finite")
    nlc = int(n_lc_channels)
    if nlc < 0 or nlc > 8:
        raise ValueError(f"n_lc_channels must be in [0, 8], got {nlc}")
    return hdims, act, lslope, nlc


def _infer_unique_weights_entry(
    params_map: Mapping[str, Any], expected_size: int
) -> Optional[Any]:
    matches: List[str] = []
    for k, v in params_map.items():
        if str(k).endswith(".weights") and np.asarray(v).size == expected_size:
            matches.append(str(k))
    if len(matches) == 1:
        return params_map[matches[0]]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous NeuralODE weight entries {matches}; specify subnet_name= or weights_path=."
        )
    return None


def _find_weights_in_params_map(
    params_map: Mapping[str, Any],
    expected_size: int,
    subnet_name: Optional[str],
    weights_path: Optional[str],
) -> Optional[Any]:
    if weights_path is not None:
        if weights_path not in params_map:
            raise KeyError(f"weights_path {weights_path!r} not found in result params")
        return params_map[weights_path]
    candidates = [f"{subnet_name}.weights"] if subnet_name is not None else []
    candidates.extend(["model.weights", "classic.weights"])
    for cand in candidates:
        if cand in params_map:
            return params_map[cand]
    return _infer_unique_weights_entry(params_map, expected_size)


def _lookup_param_in_map(
    params_map: Mapping[str, Any], pname: str, prefixes: Sequence[str]
) -> Tuple[bool, Any]:
    for pref in prefixes:
        key = f"{pref}{pname}"
        if key in params_map:
            return True, params_map[key]
    suffix = f".{pname}"
    matches = [k for k in params_map if str(k).endswith(suffix)]
    if len(matches) == 1:
        return True, params_map[matches[0]]
    return False, None


def _resolve_input_normalization(
    in_dim: int,
    in_mean: Optional[np.ndarray],
    in_std: Optional[np.ndarray],
    in_inv_std: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    mean_arr = (
        np.zeros((in_dim,), dtype=np.float32)
        if in_mean is None
        else np.ascontiguousarray(in_mean, dtype=np.float32).ravel()
    )
    if mean_arr.size != in_dim or not np.all(np.isfinite(mean_arr)):
        raise ValueError(f"in_mean must have length {in_dim} with finite values")
    if in_std is not None:
        std_arr = np.ascontiguousarray(in_std, dtype=np.float32).ravel()
        if std_arr.size != in_dim or not np.all(np.isfinite(std_arr)) or np.any(std_arr <= 0.0):
            raise ValueError(
                f"in_std must have length {in_dim} with finite positive values"
            )
        inv_s = (1.0 / std_arr).astype(np.float32)
        return mean_arr.copy(), inv_s.copy()
    if in_inv_std is not None:
        inv_s = np.ascontiguousarray(in_inv_std, dtype=np.float32).ravel()
        if inv_s.size != in_dim or not np.all(np.isfinite(inv_s)) or np.any(inv_s <= 0.0):
            raise ValueError(
                f"in_inv_std must have length {in_dim} with finite positive values"
            )
        return mean_arr.copy(), inv_s.copy()
    return mean_arr.copy(), np.ones((in_dim,), dtype=np.float32)


def _resolve_output_normalization(
    n_svar: int,
    out_scale: Optional[np.ndarray],
    out_bias: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    scale_arr = (
        np.ones((n_svar,), dtype=np.float32)
        if out_scale is None
        else np.ascontiguousarray(out_scale, dtype=np.float32).ravel()
    )
    bias_arr = (
        np.zeros((n_svar,), dtype=np.float32)
        if out_bias is None
        else np.ascontiguousarray(out_bias, dtype=np.float32).ravel()
    )
    if scale_arr.size != n_svar or not np.all(np.isfinite(scale_arr)):
        raise ValueError(f"out_scale must have length {n_svar} with finite values")
    if bias_arr.size != n_svar or not np.all(np.isfinite(bias_arr)):
        raise ValueError(f"out_bias must have length {n_svar} with finite values")
    return scale_arr.copy(), bias_arr.copy()


def _validate_npz_tuple_field(data: Any, key: str, expected: Tuple[str, ...]) -> None:
    if key not in data:
        return
    saved = tuple(str(x) for x in data[key].tolist())
    if saved != expected:
        raise ValueError(f"Saved {key} {saved} != model {key} {expected}")


def _validate_npz_layout(model: "NeuralODE", data: Any) -> None:
    _validate_npz_tuple_field(data, "state_variables", model.state_variables)
    _validate_npz_tuple_field(data, "param_names", model.param_names)
    if "cvar" in data:
        cvar_saved = np.asarray(data["cvar"], dtype=np.int32).ravel()
        if not np.array_equal(cvar_saved, model.cvar):
            raise ValueError(
                f"Saved cvar {cvar_saved.tolist()} != model cvar {model.cvar.tolist()}"
            )
    if "n_lc_channels" in data:
        nlc_saved = int(np.asarray(data["n_lc_channels"]).ravel()[0])
        if nlc_saved != model.n_lc_channels:
            raise ValueError(
                f"Saved n_lc_channels {nlc_saved} != model n_lc_channels {model.n_lc_channels}"
            )


def _validate_npz_mlp(model: "NeuralODE", data: Any) -> None:
    if "hidden_dims" in data:
        hd_saved = tuple(int(x) for x in data["hidden_dims"].tolist())
        if hd_saved != model.hidden_dims:
            raise ValueError(
                f"Saved hidden_dims {hd_saved} != model hidden_dims {model.hidden_dims}"
            )
    if "activation" in data:
        act_saved = str(np.asarray(data["activation"]).ravel()[0])
        if act_saved != model.activation:
            raise ValueError(
                f"Saved activation {act_saved!r} != model activation {model.activation!r}"
            )
    if "leaky_slope" in data and model.activation == "leaky_relu":
        ls_saved = float(np.asarray(data["leaky_slope"]).ravel()[0])
        if not np.isclose(ls_saved, model.leaky_slope, rtol=1e-5, atol=1e-6):
            raise ValueError(
                f"Saved leaky_slope {ls_saved} != model leaky_slope {model.leaky_slope}"
            )


def _read_npz_pair_dict(
    data: Any, keys_field: str, vals_field: str
) -> Optional[Dict[str, np.ndarray]]:
    if keys_field not in data or vals_field not in data:
        return None
    keys = [str(x) for x in data[keys_field].tolist()]
    vals = np.asarray(data[vals_field], dtype=np.float64)
    return {k: vals[i].copy() for i, k in enumerate(keys)}


def _read_npz_scalar(data: Any, field: str, default: Any, cast: Any) -> Any:
    if field not in data:
        return default
    return cast(np.asarray(data[field]).ravel()[0])


def _read_npz_tuple(
    data: Any, key: str, default: Optional[Tuple[str, ...]] = None
) -> Optional[Tuple[str, ...]]:
    if key not in data:
        return default
    return tuple(str(x) for x in data[key].tolist())


def _read_npz_copy_or_none(data: Any, key: str) -> Optional[np.ndarray]:
    return data[key].copy() if key in data else None


def _restore_npz_normalization(model: "NeuralODE", data: Any) -> None:
    if "in_mean" in data and "in_inv_std" in data:
        model.set_normalization(in_mean=data["in_mean"], in_inv_std=data["in_inv_std"])
    else:
        model.in_mean = None
        model.in_inv_std = None
    if "out_scale" in data and "out_bias" in data:
        model.set_normalization(out_scale=data["out_scale"], out_bias=data["out_bias"])
    else:
        model.out_scale = None
        model.out_bias = None


def _prepare_dfun_coupling(
    n_cvar: int, coupling: Any, n_nodes: int, n_modes: int
) -> np.ndarray:
    nm = n_nodes * n_modes
    if coupling is None or np.asarray(coupling).size == 0:
        return np.zeros((n_cvar, nm), dtype=np.float32)
    c_arr = np.asarray(coupling, dtype=np.float32)
    if c_arr.ndim == 2:
        c_arr = c_arr[:, :, np.newaxis]
    if c_arr.ndim != 3 or c_arr.shape[0] < n_cvar:
        raise ValueError(
            f"NeuralODE.dfun: expected coupling shape (>={n_cvar}, n_nodes, n_modes), "
            f"got {c_arr.shape}"
        )
    return np.broadcast_to(c_arr[:n_cvar], (n_cvar, n_nodes, n_modes)).reshape(n_cvar, nm)


def _prepare_dfun_local_coupling(
    n_lc: int, n_svar: int, local_coupling: Any, x3: np.ndarray, nm: int
) -> np.ndarray:
    lc_mat = np.zeros((n_lc, nm), dtype=np.float32)
    is_scalar = np.isscalar(local_coupling)
    if is_scalar and not (abs(float(local_coupling)) > 0.0):
        return lc_mat
    lc_factor = float(local_coupling) if is_scalar else local_coupling
    for l_idx in range(n_lc):
        sv_idx = l_idx if l_idx < n_svar else 0
        lc_v = lc_factor * x3[sv_idx]
        lc_mat[l_idx] = np.asarray(lc_v, dtype=np.float32).reshape(nm)
    return lc_mat


def _eval_mlp_layers_np(
    layers: Sequence[Tuple[np.ndarray, np.ndarray]],
    h: np.ndarray,
    activation: str,
    leaky_slope: float,
) -> np.ndarray:
    n_layers = len(layers)
    cur = h
    for li, (w_mat, b_vec) in enumerate(layers):
        cur = (w_mat @ cur) + b_vec[:, np.newaxis]
        if li + 1 < n_layers:
            cur = _apply_activation_np(cur, activation, leaky_slope)
    return cur


class NeuralODE(Model):
    """Small feedforward Neural ODE neural mass model.

    Parameters
    ----------
    state_variables : sequence of str, optional
        Names of the state variables (must be valid Python identifiers).
        Defaults to ``("x0", "x1")``.
    cvar : array-like of int, optional
        Indices of state variables coupled across regions. Defaults to
        ``np.array([0], dtype=np.int32)``.
    stvar : array-like of int, optional
        Indices of state variables receiving external stimuli. Defaults to a
        copy of ``cvar``.
    variables_of_interest : sequence of str, optional
        Observed monitor expressions (default: all ``state_variables``).
    state_variable_range : dict, optional
        Mapping ``{svar_name: np.array([lo, hi])}`` for initial condition
        sampling. Defaults to ``[-1.0, 1.0]`` per state variable.
    state_variable_boundaries : dict or None, optional
        Optional mapping ``{svar_name: np.array([lo, hi])}`` enforcing state
        clamping during integration (e.g., ``{"r": np.array([0.0, np.inf])}``).
    param_names : sequence of str, optional
        Names of external/conditioning parameters fed into the MLP alongside
        states and coupling (e.g., ``("tau",)``). Defaults to ``()``.
    param_values : dict or sequence, optional
        Initial values for ``param_names`` (either a dict ``{name: array}`` or
        a sequence aligned with ``param_names``). Each entry may be scalar /
        length-1 (uniform) or length ``n_nodes`` (spatially heterogeneous).
    hidden_dims : sequence of int, optional
        Hidden layer widths, length in ``[1, 7]``, each width in ``[1, 128]``
        (typical regime: ``(16, 16)`` or ``(32, 32)``). Defaults to ``(16, 16)``.
    activation : str, optional
        Hidden activation: ``"silu"`` (default), ``"tanh"``, ``"leaky_relu"``,
        ``"softplus"``, or ``"elu"``.
    leaky_slope : float, optional
        Negative slope for ``"leaky_relu"`` (default ``0.01``).
    n_lc_channels : int, optional
        Number of surface local-coupling channels fed into the MLP (default ``0``).
    weights : array-like or None, optional
        Flat 1D ``float32`` vector packing ``[W_0, b_0, ..., W_{L-1}, b_{L-1}]``.
        If ``None``, initialized reproducibly using ``seed``.
    seed : int, optional
        RNG seed used when ``weights is None`` (default ``42``).
    hidden_init_scale : float or None, optional
        Optional explicit std for hidden layer weight init (default Xavier/He).
    output_init_scale : float, optional
        Scale factor for final layer weight init (default ``0.05``).
    in_mean, in_inv_std, out_scale, out_bias : array-like or None, optional
        Optional fixed affine input/output standardization arrays.
    number_of_modes : int, optional
        Number of state modes (default ``1``).
    """

    def __init__(
        self,
        *,
        state_variables: Sequence[str] = ("x0", "x1"),
        cvar: Optional[Sequence[int]] = None,
        param_names: Sequence[str] = (),
        param_values: Optional[Union[Mapping[str, Any], Sequence[Any]]] = None,
        hidden_dims: Sequence[int] = (16, 16),
        activation: str = "silu",
        weights: Optional[np.ndarray] = None,
        seed: int = 42,
        **options: Any,
    ):
        super().__init__()
        opts = _pop_known_options("NeuralODE", options, _INIT_OPTION_DEFAULTS)

        svars = _validate_state_variables(state_variables)
        self.state_variables = svars
        self._nvar = len(svars)
        self._nintvar = self._nvar

        n_modes = int(opts["number_of_modes"])
        if n_modes < 1:
            raise ValueError(f"number_of_modes must be >= 1, got {n_modes}")
        self.number_of_modes = n_modes

        self.cvar = _validate_index_array(cvar, self._nvar, "cvar")
        self.stvar = _validate_index_array(
            opts["stvar"], self._nvar, "stvar", fallback=self.cvar
        )
        self.coupling_terms = [f"Coupling_Term_{svars[int(ci)]}" for ci in self.cvar]

        vois = opts["variables_of_interest"]
        self.variables_of_interest = (
            tuple(svars) if vois is None else tuple(str(v) for v in vois)
        )
        self.state_variable_range = _normalize_sv_range(
            opts["state_variable_range"], svars
        )
        bnd = opts["state_variable_boundaries"]
        self.state_variable_boundaries = (
            {str(k): np.asarray(v, dtype=np.float64).copy() for k, v in bnd.items()}
            if bnd is not None
            else None
        )

        pnames = _resolve_param_names(param_names)
        self.param_names = pnames
        self.parameter_names = list(pnames)
        pvals = _resolve_param_values(pnames, param_values)
        self.param_values = pvals
        for pn, arr in pvals.items():
            setattr(self, pn, arr)

        self.hidden_dims, self.activation, self.leaky_slope, self.n_lc_channels = (
            _validate_mlp_architecture(
                hidden_dims, activation, opts["leaky_slope"], opts["n_lc_channels"]
            )
        )
        if self.in_dim < 1 or self.in_dim > _MAX_IN_DIM:
            raise ValueError(
                f"NeuralODE total input dim ({self.in_dim}) must be in [1, {_MAX_IN_DIM}]"
            )

        self._init_weights_and_normalization(weights, seed, opts)

    def _init_weights_and_normalization(
        self, weights: Optional[np.ndarray], seed: int, opts: Mapping[str, Any]
    ) -> None:
        if weights is None:
            self.weights = _init_mlp_weights(
                self.layer_dims,
                activation=self.activation,
                seed=seed,
                hidden_init_scale=opts["hidden_init_scale"],
                output_init_scale=opts["output_init_scale"],
            )
        else:
            self.set_weights(weights)

        self.in_mean = None
        self.in_inv_std = None
        self.out_scale = None
        self.out_bias = None
        norm_vals = (
            opts["in_mean"],
            opts["in_inv_std"],
            opts["out_scale"],
            opts["out_bias"],
        )
        if any(v is not None for v in norm_vals):
            self.set_normalization(
                in_mean=opts["in_mean"],
                in_inv_std=opts["in_inv_std"],
                out_scale=opts["out_scale"],
                out_bias=opts["out_bias"],
            )

    # ------------------------------------------------------------------ #
    # Geometry & Weight Management
    # ------------------------------------------------------------------ #

    @property
    def n_cvar(self) -> int:
        return int(self.cvar.size)

    @property
    def n_parm(self) -> int:
        return len(self.param_names)

    @property
    def in_dim(self) -> int:
        return self._nvar + self.n_cvar + self.n_lc_channels + self.n_parm

    @property
    def layer_dims(self) -> Tuple[int, ...]:
        return (self.in_dim,) + self.hidden_dims + (self._nvar,)

    @property
    def layer_shapes(self) -> List[Tuple[Tuple[int, int], Tuple[int,]]]:
        dims = self.layer_dims
        return [((dims[i + 1], dims[i]), (dims[i + 1],)) for i in range(len(dims) - 1)]

    @property
    def n_layers(self) -> int:
        """Number of affine layers (``len(hidden_dims) + 1``)."""
        return len(self.layer_dims) - 1

    @property
    def total_weights(self) -> int:
        dims = self.layer_dims
        return sum(dims[i + 1] * dims[i] + dims[i + 1] for i in range(len(dims) - 1))

    def layer_weight_slice(self, layer_idx: int) -> slice:
        """Return the ``slice`` into flat :attr:`weights` for affine layer ``layer_idx``.

        Supports negative indexing (e.g., ``-1`` for the output head).
        """
        nl = self.n_layers
        idx = int(layer_idx)
        if idx < 0:
            idx += nl
        if idx < 0 or idx >= nl:
            raise IndexError(f"layer_idx={layer_idx} out of range for {nl} affine layers")
        dims = self.layer_dims
        off = 0
        for i in range(idx):
            off += dims[i + 1] * dims[i] + dims[i + 1]
        size = dims[idx + 1] * dims[idx] + dims[idx + 1]
        return slice(off, off + size)

    def layer_weight_indices(self, layers: Sequence[int]) -> List[int]:
        """Return sorted flat indices into :attr:`weights` belonging to ``layers``."""
        idx_set = set()
        for l_idx in layers:
            sl = self.layer_weight_slice(int(l_idx))
            idx_set.update(range(sl.start, sl.stop))
        return sorted(idx_set)

    def apply_fit_result(
        self,
        result: Any,
        *,
        subnet_name: Optional[str] = None,
        weights_path: Optional[str] = None,
    ) -> "NeuralODE":
        """Copy fitted weights and conditioning parameters from a ``FitResult`` onto ``self``.

        Accepts either a :class:`~tvb.simulator.fit.FitResult` or a plain ``params`` dict.
        """
        params_map = result.params if hasattr(result, "params") else result
        if not isinstance(params_map, Mapping):
            raise TypeError(f"Expected FitResult or mapping of parameters, got {type(result)!r}")

        w_val = _find_weights_in_params_map(
            params_map, self.total_weights, subnet_name, weights_path
        )
        if w_val is not None:
            self.set_weights(np.asarray(w_val, dtype=np.float32))

        prefixes = [f"{subnet_name}."] if subnet_name is not None else []
        prefixes.extend(["model.", "classic."])
        for pn in self.param_names:
            found, val = _lookup_param_in_map(params_map, pn, prefixes)
            if found:
                self.set_param(pn, val)
        return self

    def set_weights(self, weights: np.ndarray) -> None:
        w = np.ascontiguousarray(weights, dtype=np.float32).ravel()
        if w.size != self.total_weights:
            raise ValueError(
                f"NeuralODE weights size ({w.size}) != expected ({self.total_weights})"
            )
        if not np.all(np.isfinite(w)):
            raise ValueError("NeuralODE weights must contain only finite values")
        self.weights = w.copy()

    def unpack_layers(
        self, weights: Optional[np.ndarray] = None
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        w = self.weights if weights is None else np.asarray(weights, dtype=np.float32).ravel()
        if w.size != self.total_weights:
            raise ValueError(
                f"weights size ({w.size}) != expected ({self.total_weights})"
            )
        layers: List[Tuple[np.ndarray, np.ndarray]] = []
        off = 0
        for (out_d, in_d), (b_d,) in self.layer_shapes:
            w_mat = w[off : off + out_d * in_d].reshape((out_d, in_d))
            off += out_d * in_d
            b_vec = w[off : off + b_d]
            off += b_d
            layers.append((w_mat, b_vec))
        return layers

    def pack_layers(self, layers: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        expected = self.layer_shapes
        if len(layers) != len(expected):
            raise ValueError(f"Expected {len(expected)} layers, got {len(layers)}")
        parts: List[np.ndarray] = []
        for (w_mat, b_vec), (w_sh, b_sh) in zip(layers, expected):
            w_arr = np.asarray(w_mat, dtype=np.float32)
            ba = np.asarray(b_vec, dtype=np.float32).ravel()
            if w_arr.shape != w_sh or ba.shape != b_sh:
                raise ValueError(
                    f"Layer shape mismatch: got ({w_arr.shape}, {ba.shape}), expected ({w_sh}, {b_sh})"
                )
            parts.append(w_arr.ravel())
            parts.append(ba)
        return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)

    def set_normalization(
        self,
        *,
        in_mean: Optional[np.ndarray] = None,
        in_std: Optional[np.ndarray] = None,
        in_inv_std: Optional[np.ndarray] = None,
        out_scale: Optional[np.ndarray] = None,
        out_bias: Optional[np.ndarray] = None,
    ) -> None:
        if in_std is not None and in_inv_std is not None:
            raise ValueError("Pass either in_std or in_inv_std, not both")
        if in_mean is not None or in_std is not None or in_inv_std is not None:
            self.in_mean, self.in_inv_std = _resolve_input_normalization(
                self.in_dim, in_mean, in_std, in_inv_std
            )
        if out_scale is not None or out_bias is not None:
            self.out_scale, self.out_bias = _resolve_output_normalization(
                self._nvar, out_scale, out_bias
            )

    def clear_normalization(self) -> None:
        self.in_mean = None
        self.in_inv_std = None
        self.out_scale = None
        self.out_bias = None

    def get_param(self, name: str) -> np.ndarray:
        if name not in self.param_names:
            raise KeyError(f"Unknown conditioning parameter {name!r}")
        return np.atleast_1d(np.asarray(getattr(self, name), dtype=np.float64))

    def set_param(self, name: str, value: Any) -> None:
        if name not in self.param_names:
            raise KeyError(f"Unknown conditioning parameter {name!r}")
        arr = np.atleast_1d(np.asarray(value, dtype=np.float64)).copy()
        self.param_values[name] = arr
        setattr(self, name, arr)

    def pack_conditioning_params(self, n_nodes: int) -> np.ndarray:
        """Pack conditioning parameters to canonical ``(n_nodes, n_parm)`` float32."""
        nn = int(n_nodes)
        np_cnt = self.n_parm
        out = np.empty((nn, np_cnt), dtype=np.float32)
        for col, name in enumerate(self.param_names):
            raw = np.asarray(getattr(self, name), dtype=np.float32)
            flat = raw.ravel()
            if flat.size == 1:
                out[:, col] = float(flat[0])
            elif flat.size == nn and (raw.ndim <= 1 or raw.squeeze().ndim <= 1):
                out[:, col] = flat
            else:
                raise ValueError(
                    f"NeuralODE.{name}: expected size 1 or n_nodes={nn}, got shape {raw.shape}"
                )
        return np.ascontiguousarray(out, dtype=np.float32)

    def clone(self, **param_overrides: Any) -> "NeuralODE":
        """Return an independent deep copy of this :class:`NeuralODE`.

        Preserves architecture, weights, input/output normalization, state
        ranges/boundaries, variables of interest, modes, and conditioning
        parameters. Optional keyword arguments override conditioning parameters
        on the cloned instance (e.g. ``node.clone(tau=1.5)``).
        """
        unknown = set(param_overrides.keys()) - set(self.param_names)
        if unknown:
            raise ValueError(
                f"Unknown conditioning parameter override(s) {sorted(unknown)}; "
                f"available: {self.param_names}"
            )
        pvals = {pn: self.get_param(pn).copy() for pn in self.param_names}
        for pn, val in param_overrides.items():
            pvals[pn] = np.atleast_1d(np.asarray(val, dtype=np.float64)).copy()
        return type(self)(
            state_variables=self.state_variables,
            cvar=self.cvar.copy(),
            stvar=self.stvar.copy(),
            variables_of_interest=self.variables_of_interest,
            state_variable_range=copy.deepcopy(self.state_variable_range),
            state_variable_boundaries=copy.deepcopy(self.state_variable_boundaries),
            param_names=self.param_names,
            param_values=pvals if self.param_names else None,
            hidden_dims=self.hidden_dims,
            activation=self.activation,
            leaky_slope=self.leaky_slope,
            n_lc_channels=self.n_lc_channels,
            weights=self.weights.copy(),
            in_mean=self.in_mean.copy() if self.in_mean is not None else None,
            in_inv_std=self.in_inv_std.copy() if self.in_inv_std is not None else None,
            out_scale=self.out_scale.copy() if self.out_scale is not None else None,
            out_bias=self.out_bias.copy() if self.out_bias is not None else None,
            number_of_modes=self.number_of_modes,
        )

    def save_weights(self, path: str) -> None:
        """Save architecture metadata, weights, normalization, and conditioning params to ``.npz``."""
        payload: Dict[str, Any] = {
            "state_variables": np.array(self.state_variables, dtype=str),
            "variables_of_interest": np.array(self.variables_of_interest, dtype=str),
            "cvar": self.cvar.astype(np.int32),
            "stvar": self.stvar.astype(np.int32),
            "number_of_modes": np.array([self.number_of_modes], dtype=np.int32),
            "param_names": np.array(self.param_names, dtype=str),
            "hidden_dims": np.array(self.hidden_dims, dtype=np.int32),
            "activation": np.array([self.activation], dtype=str),
            "leaky_slope": np.array([self.leaky_slope], dtype=np.float32),
            "n_lc_channels": np.array([self.n_lc_channels], dtype=np.int32),
            "weights": self.weights.astype(np.float32),
        }
        if self.state_variable_range:
            sv_range_keys = sorted(self.state_variable_range.keys())
            payload["sv_range_keys"] = np.array(sv_range_keys, dtype=str)
            payload["sv_range_vals"] = np.stack(
                [np.asarray(self.state_variable_range[k], dtype=np.float64).ravel()[:2] for k in sv_range_keys],
                axis=0,
            )
        if self.state_variable_boundaries:
            sv_bnd_keys = sorted(self.state_variable_boundaries.keys())
            payload["sv_bound_keys"] = np.array(sv_bnd_keys, dtype=str)
            payload["sv_bound_vals"] = np.stack(
                [np.asarray(self.state_variable_boundaries[k], dtype=np.float64).ravel()[:2] for k in sv_bnd_keys],
                axis=0,
            )
        if self.in_mean is not None and self.in_inv_std is not None:
            payload["in_mean"] = self.in_mean.astype(np.float32)
            payload["in_inv_std"] = self.in_inv_std.astype(np.float32)
        if self.out_scale is not None and self.out_bias is not None:
            payload["out_scale"] = self.out_scale.astype(np.float32)
            payload["out_bias"] = self.out_bias.astype(np.float32)
        for pn in self.param_names:
            payload[f"param__{pn}"] = self.get_param(pn)
        np.savez(path, **payload)

    def load_weights(self, path: str) -> "NeuralODE":
        """Load weights (and optional normalization) from a ``.npz`` saved by :meth:`save_weights`.

        Validates that any architecture metadata stored in the archive matches
        ``self`` and clears normalization fields when they are absent from the
        archive so stale statistics cannot silently persist.
        """
        with np.load(path, allow_pickle=False) as data:
            _validate_npz_layout(self, data)
            _validate_npz_mlp(self, data)
            self.set_weights(data["weights"])
            _restore_npz_normalization(self, data)
            for pn in self.param_names:
                key = f"param__{pn}"
                if key in data:
                    self.set_param(pn, data[key])
        return self

    @classmethod
    def from_npz(cls, path: str) -> "NeuralODE":
        """Reconstruct a complete :class:`NeuralODE` directly from a ``.npz`` saved by :meth:`save_weights`."""
        with np.load(path, allow_pickle=False) as data:
            sv = _read_npz_tuple(data, "state_variables")
            vois = _read_npz_tuple(data, "variables_of_interest")
            cvar = np.asarray(data["cvar"], dtype=np.int32).ravel()
            stvar = (
                np.asarray(data["stvar"], dtype=np.int32).ravel()
                if "stvar" in data
                else cvar.copy()
            )
            n_modes = _read_npz_scalar(data, "number_of_modes", 1, int)
            sv_range = _read_npz_pair_dict(data, "sv_range_keys", "sv_range_vals")
            sv_bounds = _read_npz_pair_dict(data, "sv_bound_keys", "sv_bound_vals")
            pnames = _read_npz_tuple(data, "param_names", ())
            pvals = {
                pn: np.atleast_1d(np.asarray(data[f"param__{pn}"], dtype=np.float64)).copy()
                for pn in pnames
                if f"param__{pn}" in data
            }
            hdims = tuple(int(x) for x in data["hidden_dims"].tolist())
            act = str(np.asarray(data["activation"]).ravel()[0])
            lslope = _read_npz_scalar(data, "leaky_slope", 0.01, float)
            nlc = _read_npz_scalar(data, "n_lc_channels", 0, int)
            in_mean = _read_npz_copy_or_none(data, "in_mean")
            in_inv_std = _read_npz_copy_or_none(data, "in_inv_std")
            out_scale = _read_npz_copy_or_none(data, "out_scale")
            out_bias = _read_npz_copy_or_none(data, "out_bias")
            weights = data["weights"].copy()

        return cls(
            state_variables=sv,
            cvar=cvar,
            stvar=stvar,
            variables_of_interest=vois,
            state_variable_range=sv_range,
            state_variable_boundaries=sv_bounds,
            param_names=pnames,
            param_values=pvals if pvals else None,
            hidden_dims=hdims,
            activation=act,
            leaky_slope=lslope,
            n_lc_channels=nlc,
            weights=weights,
            in_mean=in_mean,
            in_inv_std=in_inv_std,
            out_scale=out_scale,
            out_bias=out_bias,
            number_of_modes=n_modes,
        )

    # ------------------------------------------------------------------ #
    # Factory from an existing TVB Model
    # ------------------------------------------------------------------ #

    @classmethod
    def from_model(
        cls,
        ref_model: Model,
        *,
        param_names: Sequence[str] = (),
        hidden_dims: Sequence[int] = (16, 16),
        activation: str = "silu",
        leaky_slope: float = 0.01,
        cvar: Optional[Sequence[int]] = None,
        n_lc_channels: int = 0,
        seed: int = 42,
        output_init_scale: float = 0.05,
        inherit_boundaries: bool = True,
    ) -> "NeuralODE":
        """Create a :class:`NeuralODE` matching an existing TVB model's state/coupling layout."""
        if getattr(ref_model, "stvar", None) is None:
            ref_model.configure()
        pnames = tuple(str(p) for p in param_names)
        pvals: Dict[str, np.ndarray] = {}
        for pn in pnames:
            if not hasattr(ref_model, pn):
                raise ValueError(
                    f"Reference model {type(ref_model).__name__} has no attribute {pn!r}"
                )
            pvals[pn] = np.atleast_1d(np.asarray(getattr(ref_model, pn), dtype=np.float64)).copy()

        ref_bounds = (
            copy.deepcopy(getattr(ref_model, "state_variable_boundaries", None))
            if inherit_boundaries
            else None
        )
        ref_cvar = (
            np.asarray(cvar, dtype=np.int32).ravel()
            if cvar is not None
            else np.asarray(ref_model.cvar, dtype=np.int32).ravel().copy()
        )
        ref_stvar = (
            np.asarray(ref_model.stvar, dtype=np.int32).ravel().copy()
            if getattr(ref_model, "stvar", None) is not None
            else ref_cvar.copy()
        )
        return cls(
            state_variables=tuple(ref_model.state_variables),
            cvar=ref_cvar,
            stvar=ref_stvar,
            variables_of_interest=tuple(ref_model.variables_of_interest),
            state_variable_range=copy.deepcopy(ref_model.state_variable_range),
            state_variable_boundaries=ref_bounds,
            param_names=pnames,
            param_values=pvals,
            hidden_dims=hidden_dims,
            activation=activation,
            leaky_slope=leaky_slope,
            n_lc_channels=n_lc_channels,
            seed=seed,
            output_init_scale=output_init_scale,
            number_of_modes=int(getattr(ref_model, "number_of_modes", 1)),
        )

    # ------------------------------------------------------------------ #
    # C++ IR Lowering Helper
    # ------------------------------------------------------------------ #

    def to_neural_ode_spec(self):
        """Lower this model into a ``_cpp.ir.NeuralOdeSpec`` descriptor."""
        from tvb.simulator.backend.cpp import _cpp

        ir = _cpp.ir
        act_map = {
            "tanh": ir.NeuralOdeActivation.Tanh,
            "silu": ir.NeuralOdeActivation.SiLU,
            "leaky_relu": ir.NeuralOdeActivation.LeakyReLU,
            "softplus": ir.NeuralOdeActivation.Softplus,
            "elu": ir.NeuralOdeActivation.ELU,
        }
        return ir.NeuralOdeSpec(
            n_svar=int(self._nvar),
            n_cvar=int(self.n_cvar),
            n_lc=int(self.n_lc_channels),
            n_parm=int(self.n_parm),
            hidden_dims=list(self.hidden_dims),
            activation=act_map[self.activation],
            leaky_slope=float(self.leaky_slope),
            weights=np.ascontiguousarray(self.weights, dtype=np.float32),
            parm_names=list(self.param_names),
            in_mean=(
                np.ascontiguousarray(self.in_mean, dtype=np.float32)
                if self.in_mean is not None
                else None
            ),
            in_inv_std=(
                np.ascontiguousarray(self.in_inv_std, dtype=np.float32)
                if self.in_inv_std is not None
                else None
            ),
            out_scale=(
                np.ascontiguousarray(self.out_scale, dtype=np.float32)
                if self.out_scale is not None
                else None
            ),
            out_bias=(
                np.ascontiguousarray(self.out_bias, dtype=np.float32)
                if self.out_bias is not None
                else None
            ),
        )

    # ------------------------------------------------------------------ #
    # TVB Simulator Hooks & Pure-NumPy dfun
    # ------------------------------------------------------------------ #

    def _spatialize_model_parameters(self, sim):
        """Spatialize ONLY declared conditioning parameters (never MLP weights)."""
        spatial_reshape = self.spatial_param_reshape
        for pname in self.param_names:
            region_parameters = np.asarray(getattr(self, pname), dtype=np.float64)
            if sim.surface is not None and region_parameters.size == sim.connectivity.number_of_regions:
                region_parameters = region_parameters.ravel()[sim.surface.region_mapping].reshape(
                    spatial_reshape
                )
            elif region_parameters.size == sim.number_of_nodes:
                region_parameters = region_parameters.reshape(spatial_reshape)
            self.param_values[pname] = region_parameters
            setattr(self, pname, region_parameters)

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        """Evaluate ``dx = NeuralODE(x, c, lc, p)`` in pure NumPy."""
        sv_arr = np.asarray(state_variables)
        out_dtype = sv_arr.dtype if np.issubdtype(sv_arr.dtype, np.floating) else np.float64
        x = sv_arr.astype(np.float32, copy=False)
        squeezed = x.ndim == 2
        x3 = x[:, :, np.newaxis] if squeezed else x
        n_svar, n_nodes, n_modes = x3.shape
        if n_svar != self._nvar:
            raise ValueError(
                f"NeuralODE.dfun: expected {self._nvar} state variables, got {n_svar}"
            )
        nm = n_nodes * n_modes

        parts: List[np.ndarray] = [x3.reshape(n_svar, nm)]
        if self.n_cvar > 0:
            parts.append(_prepare_dfun_coupling(self.n_cvar, coupling, n_nodes, n_modes))
        if self.n_lc_channels > 0:
            parts.append(
                _prepare_dfun_local_coupling(
                    self.n_lc_channels, self._nvar, local_coupling, x3, nm
                )
            )
        if self.n_parm > 0:
            p_nodes = self.pack_conditioning_params(n_nodes)
            parts.append(np.repeat(p_nodes.T, n_modes, axis=1))

        h = np.vstack(parts).astype(np.float32, copy=False)
        if self.in_mean is not None and self.in_inv_std is not None:
            h = (h - self.in_mean[:, np.newaxis]) * self.in_inv_std[:, np.newaxis]

        h = _eval_mlp_layers_np(
            self.unpack_layers(), h, self.activation, self.leaky_slope
        )
        if self.out_scale is not None and self.out_bias is not None:
            h = h * self.out_scale[:, np.newaxis] + self.out_bias[:, np.newaxis]

        out = h.reshape(n_svar, n_nodes, n_modes).astype(out_dtype, copy=False)
        return out[:, :, 0] if squeezed else out
