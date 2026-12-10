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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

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
        W = rng.normal(0.0, std, size=(out_d, in_d)).astype(np.float32)
        b = np.zeros((out_d,), dtype=np.float32)
        parts.append(W.ravel())
        parts.append(b)
    return np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)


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
    """

    def __init__(
        self,
        *,
        state_variables: Sequence[str] = ("x0", "x1"),
        cvar: Optional[Sequence[int]] = None,
        stvar: Optional[Sequence[int]] = None,
        variables_of_interest: Optional[Sequence[str]] = None,
        state_variable_range: Optional[Mapping[str, Any]] = None,
        state_variable_boundaries: Optional[Mapping[str, Any]] = None,
        param_names: Sequence[str] = (),
        param_values: Optional[Union[Mapping[str, Any], Sequence[Any]]] = None,
        hidden_dims: Sequence[int] = (16, 16),
        activation: str = "silu",
        leaky_slope: float = 0.01,
        n_lc_channels: int = 0,
        weights: Optional[np.ndarray] = None,
        seed: int = 42,
        hidden_init_scale: Optional[float] = None,
        output_init_scale: float = 0.05,
        in_mean: Optional[np.ndarray] = None,
        in_inv_std: Optional[np.ndarray] = None,
        out_scale: Optional[np.ndarray] = None,
        out_bias: Optional[np.ndarray] = None,
        number_of_modes: int = 1,
    ):
        super().__init__()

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

        self.state_variables = svars
        self._nvar = len(svars)
        self._nintvar = self._nvar
        self.number_of_modes = int(number_of_modes)
        if self.number_of_modes < 1:
            raise ValueError(f"number_of_modes must be >= 1, got {self.number_of_modes}")

        if cvar is None:
            cvar_arr = np.array([0], dtype=np.int32)
        else:
            cvar_arr = np.asarray(cvar, dtype=np.int32).ravel()
        if cvar_arr.size > 0 and (
            int(np.min(cvar_arr)) < 0 or int(np.max(cvar_arr)) >= self._nvar
        ):
            raise ValueError(
                f"cvar indices {cvar_arr.tolist()} out of range for nvar={self._nvar}"
            )
        self.cvar = cvar_arr

        if stvar is None:
            self.stvar = self.cvar.copy()
        else:
            stvar_arr = np.asarray(stvar, dtype=np.int32).ravel()
            if stvar_arr.size > 0 and (
                int(np.min(stvar_arr)) < 0 or int(np.max(stvar_arr)) >= self._nvar
            ):
                raise ValueError(
                    f"stvar indices {stvar_arr.tolist()} out of range for nvar={self._nvar}"
                )
            self.stvar = stvar_arr

        if variables_of_interest is None:
            self.variables_of_interest = tuple(svars)
        else:
            self.variables_of_interest = tuple(str(v) for v in variables_of_interest)

        if state_variable_range is None:
            self.state_variable_range = {
                sv: np.array([-1.0, 1.0], dtype=np.float64) for sv in svars
            }
        else:
            self.state_variable_range = {
                str(k): np.asarray(v, dtype=np.float64).copy()
                for k, v in state_variable_range.items()
            }
            for sv in svars:
                self.state_variable_range.setdefault(
                    sv, np.array([-1.0, 1.0], dtype=np.float64)
                )

        if state_variable_boundaries is not None:
            self.state_variable_boundaries = {
                str(k): np.asarray(v, dtype=np.float64).copy()
                for k, v in state_variable_boundaries.items()
            }
        else:
            self.state_variable_boundaries = None

        pnames = tuple(str(p) for p in param_names)
        if len(set(pnames)) != len(pnames):
            raise ValueError(f"Duplicate param_names in NeuralODE: {pnames}")
        for pn in pnames:
            if pn in _RESERVED_ATTRS:
                raise ValueError(
                    f"Conditioning parameter name {pn!r} collides with a reserved NeuralODE attribute"
                )
        self.param_names = pnames
        self.parameter_names = list(pnames)

        # Resolve initial conditioning parameter values
        pvals: Dict[str, np.ndarray] = {}
        if param_values is None:
            for pn in pnames:
                pvals[pn] = np.array([0.0], dtype=np.float64)
        elif isinstance(param_values, Mapping):
            unknown = set(param_values.keys()) - set(pnames)
            if unknown:
                raise ValueError(
                    f"Unknown param_values keys {sorted(unknown)} not in param_names={pnames}"
                )
            for pn in pnames:
                v = param_values.get(pn, 0.0)
                pvals[pn] = np.atleast_1d(np.asarray(v, dtype=np.float64)).copy()
        else:
            seq = list(param_values)
            if len(seq) != len(pnames):
                raise ValueError(
                    f"param_values length ({len(seq)}) != len(param_names) ({len(pnames)})"
                )
            for pn, v in zip(pnames, seq):
                pvals[pn] = np.atleast_1d(np.asarray(v, dtype=np.float64)).copy()
        self.param_values = pvals
        for pn, arr in pvals.items():
            setattr(self, pn, arr)

        hdims = tuple(int(h) for h in hidden_dims)
        if not hdims or len(hdims) > _MAX_HIDDEN_LAYERS:
            raise ValueError(
                f"hidden_dims must have 1..{_MAX_HIDDEN_LAYERS} entries, got {hdims}"
            )
        for h in hdims:
            if h < 1 or h > _MAX_WIDTH:
                raise ValueError(
                    f"hidden_dims width must be in [1, {_MAX_WIDTH}], got {h}"
                )
        self.hidden_dims = hdims

        act = str(activation).lower()
        if act not in _ACTIVATION_NAMES:
            raise ValueError(
                f"Unsupported activation {activation!r}; expected one of {_ACTIVATION_NAMES}"
            )
        self.activation = act
        self.leaky_slope = float(leaky_slope)
        if not np.isfinite(self.leaky_slope):
            raise ValueError("leaky_slope must be finite")

        self.n_lc_channels = int(n_lc_channels)
        if self.n_lc_channels < 0 or self.n_lc_channels > 8:
            raise ValueError(f"n_lc_channels must be in [0, 8], got {self.n_lc_channels}")

        if self.in_dim < 1 or self.in_dim > _MAX_IN_DIM:
            raise ValueError(
                f"NeuralODE total input dim ({self.in_dim}) must be in [1, {_MAX_IN_DIM}]"
            )

        if weights is None:
            self.weights = _init_mlp_weights(
                self.layer_dims,
                activation=self.activation,
                seed=seed,
                hidden_init_scale=hidden_init_scale,
                output_init_scale=output_init_scale,
            )
        else:
            self.set_weights(weights)

        self.in_mean: Optional[np.ndarray] = None
        self.in_inv_std: Optional[np.ndarray] = None
        self.out_scale: Optional[np.ndarray] = None
        self.out_bias: Optional[np.ndarray] = None
        if in_mean is not None or in_inv_std is not None or out_scale is not None or out_bias is not None:
            self.set_normalization(
                in_mean=in_mean,
                in_inv_std=in_inv_std,
                out_scale=out_scale,
                out_bias=out_bias,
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

        # 1. Weights
        w_val = None
        if weights_path is not None:
            if weights_path not in params_map:
                raise KeyError(f"weights_path {weights_path!r} not found in result params")
            w_val = params_map[weights_path]
        else:
            candidates = []
            if subnet_name is not None:
                candidates.append(f"{subnet_name}.weights")
            candidates.extend(["model.weights", "classic.weights"])
            for cand in candidates:
                if cand in params_map:
                    w_val = params_map[cand]
                    break
            if w_val is None:
                matches = [
                    k
                    for k, v in params_map.items()
                    if str(k).endswith(".weights")
                    and np.asarray(v).size == self.total_weights
                ]
                if len(matches) == 1:
                    w_val = params_map[matches[0]]
                elif len(matches) > 1:
                    raise ValueError(
                        f"Ambiguous NeuralODE weight entries {matches}; specify subnet_name= or weights_path=."
                    )
        if w_val is not None:
            self.set_weights(np.asarray(w_val, dtype=np.float32))

        # 2. Conditioning parameters (e.g. "model.tau", "classic.tau", "<subnet>.tau")
        prefixes = []
        if subnet_name is not None:
            prefixes.append(f"{subnet_name}.")
        prefixes.extend(["model.", "classic."])
        for pn in self.param_names:
            applied = False
            for pref in prefixes:
                key = f"{pref}{pn}"
                if key in params_map:
                    self.set_param(pn, params_map[key])
                    applied = True
                    break
            if not applied:
                suffix = f".{pn}"
                matches = [k for k in params_map if str(k).endswith(suffix)]
                if len(matches) == 1:
                    self.set_param(pn, params_map[matches[0]])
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
            W = w[off : off + out_d * in_d].reshape((out_d, in_d))
            off += out_d * in_d
            b = w[off : off + b_d]
            off += b_d
            layers.append((W, b))
        return layers

    def pack_layers(self, layers: Sequence[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        expected = self.layer_shapes
        if len(layers) != len(expected):
            raise ValueError(f"Expected {len(expected)} layers, got {len(layers)}")
        parts: List[np.ndarray] = []
        for (W, b), (w_sh, b_sh) in zip(layers, expected):
            Wa = np.asarray(W, dtype=np.float32)
            ba = np.asarray(b, dtype=np.float32).ravel()
            if Wa.shape != w_sh or ba.shape != b_sh:
                raise ValueError(
                    f"Layer shape mismatch: got ({Wa.shape}, {ba.shape}), expected ({w_sh}, {b_sh})"
                )
            parts.append(Wa.ravel())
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
            m = (
                np.zeros((self.in_dim,), dtype=np.float32)
                if in_mean is None
                else np.ascontiguousarray(in_mean, dtype=np.float32).ravel()
            )
            if in_std is not None:
                s = np.ascontiguousarray(in_std, dtype=np.float32).ravel()
                if s.size != self.in_dim or not np.all(np.isfinite(s)) or np.any(s <= 0.0):
                    raise ValueError(
                        f"in_std must have length {self.in_dim} with finite positive values"
                    )
                inv_s = (1.0 / s).astype(np.float32)
            elif in_inv_std is not None:
                inv_s = np.ascontiguousarray(in_inv_std, dtype=np.float32).ravel()
                if inv_s.size != self.in_dim or not np.all(np.isfinite(inv_s)) or np.any(inv_s <= 0.0):
                    raise ValueError(
                        f"in_inv_std must have length {self.in_dim} with finite positive values"
                    )
            else:
                inv_s = np.ones((self.in_dim,), dtype=np.float32)
            if m.size != self.in_dim or not np.all(np.isfinite(m)):
                raise ValueError(f"in_mean must have length {self.in_dim} with finite values")
            self.in_mean = m.copy()
            self.in_inv_std = inv_s.copy()

        if out_scale is not None or out_bias is not None:
            os = (
                np.ones((self._nvar,), dtype=np.float32)
                if out_scale is None
                else np.ascontiguousarray(out_scale, dtype=np.float32).ravel()
            )
            ob = (
                np.zeros((self._nvar,), dtype=np.float32)
                if out_bias is None
                else np.ascontiguousarray(out_bias, dtype=np.float32).ravel()
            )
            if os.size != self._nvar or not np.all(np.isfinite(os)):
                raise ValueError(f"out_scale must have length {self._nvar} with finite values")
            if ob.size != self._nvar or not np.all(np.isfinite(ob)):
                raise ValueError(f"out_bias must have length {self._nvar} with finite values")
            self.out_scale = os.copy()
            self.out_bias = ob.copy()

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
            if "state_variables" in data:
                sv_saved = tuple(str(x) for x in data["state_variables"].tolist())
                if sv_saved != self.state_variables:
                    raise ValueError(
                        f"Saved state_variables {sv_saved} != model state_variables {self.state_variables}"
                    )
            if "cvar" in data:
                cvar_saved = np.asarray(data["cvar"], dtype=np.int32).ravel()
                if not np.array_equal(cvar_saved, self.cvar):
                    raise ValueError(
                        f"Saved cvar {cvar_saved.tolist()} != model cvar {self.cvar.tolist()}"
                    )
            if "hidden_dims" in data:
                hd_saved = tuple(int(x) for x in data["hidden_dims"].tolist())
                if hd_saved != self.hidden_dims:
                    raise ValueError(
                        f"Saved hidden_dims {hd_saved} != model hidden_dims {self.hidden_dims}"
                    )
            if "activation" in data:
                act_saved = str(np.asarray(data["activation"]).ravel()[0])
                if act_saved != self.activation:
                    raise ValueError(
                        f"Saved activation {act_saved!r} != model activation {self.activation!r}"
                    )
            if "leaky_slope" in data and self.activation == "leaky_relu":
                ls_saved = float(np.asarray(data["leaky_slope"]).ravel()[0])
                if not np.isclose(ls_saved, self.leaky_slope, rtol=1e-5, atol=1e-6):
                    raise ValueError(
                        f"Saved leaky_slope {ls_saved} != model leaky_slope {self.leaky_slope}"
                    )
            if "n_lc_channels" in data:
                nlc_saved = int(np.asarray(data["n_lc_channels"]).ravel()[0])
                if nlc_saved != self.n_lc_channels:
                    raise ValueError(
                        f"Saved n_lc_channels {nlc_saved} != model n_lc_channels {self.n_lc_channels}"
                    )
            if "param_names" in data:
                pn_saved = tuple(str(x) for x in data["param_names"].tolist())
                if pn_saved != self.param_names:
                    raise ValueError(
                        f"Saved param_names {pn_saved} != model param_names {self.param_names}"
                    )

            self.set_weights(data["weights"])
            if "in_mean" in data and "in_inv_std" in data:
                self.set_normalization(
                    in_mean=data["in_mean"], in_inv_std=data["in_inv_std"]
                )
            else:
                self.in_mean = None
                self.in_inv_std = None
            if "out_scale" in data and "out_bias" in data:
                self.set_normalization(
                    out_scale=data["out_scale"], out_bias=data["out_bias"]
                )
            else:
                self.out_scale = None
                self.out_bias = None
            for pn in self.param_names:
                k = f"param__{pn}"
                if k in data:
                    self.set_param(pn, data[k])
        return self

    @classmethod
    def from_npz(cls, path: str) -> "NeuralODE":
        """Reconstruct a complete :class:`NeuralODE` directly from a ``.npz`` saved by :meth:`save_weights`."""
        with np.load(path, allow_pickle=False) as data:
            sv = tuple(str(x) for x in data["state_variables"].tolist())
            vois = (
                tuple(str(x) for x in data["variables_of_interest"].tolist())
                if "variables_of_interest" in data
                else None
            )
            cvar = np.asarray(data["cvar"], dtype=np.int32).ravel()
            stvar = (
                np.asarray(data["stvar"], dtype=np.int32).ravel()
                if "stvar" in data
                else cvar.copy()
            )
            n_modes = (
                int(np.asarray(data["number_of_modes"]).ravel()[0])
                if "number_of_modes" in data
                else 1
            )
            sv_range = None
            if "sv_range_keys" in data and "sv_range_vals" in data:
                r_keys = [str(x) for x in data["sv_range_keys"].tolist()]
                r_vals = np.asarray(data["sv_range_vals"], dtype=np.float64)
                sv_range = {k: r_vals[i].copy() for i, k in enumerate(r_keys)}
            sv_bounds = None
            if "sv_bound_keys" in data and "sv_bound_vals" in data:
                b_keys = [str(x) for x in data["sv_bound_keys"].tolist()]
                b_vals = np.asarray(data["sv_bound_vals"], dtype=np.float64)
                sv_bounds = {k: b_vals[i].copy() for i, k in enumerate(b_keys)}
            pnames = (
                tuple(str(x) for x in data["param_names"].tolist())
                if "param_names" in data
                else ()
            )
            pvals = {
                pn: np.atleast_1d(np.asarray(data[f"param__{pn}"], dtype=np.float64)).copy()
                for pn in pnames
                if f"param__{pn}" in data
            }
            hdims = tuple(int(x) for x in data["hidden_dims"].tolist())
            act = str(np.asarray(data["activation"]).ravel()[0])
            lslope = (
                float(np.asarray(data["leaky_slope"]).ravel()[0])
                if "leaky_slope" in data
                else 0.01
            )
            nlc = (
                int(np.asarray(data["n_lc_channels"]).ravel()[0])
                if "n_lc_channels" in data
                else 0
            )
            in_mean = data["in_mean"].copy() if "in_mean" in data else None
            in_inv_std = data["in_inv_std"].copy() if "in_inv_std" in data else None
            out_scale = data["out_scale"].copy() if "out_scale" in data else None
            out_bias = data["out_bias"].copy() if "out_bias" in data else None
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
        if x.ndim == 2:
            # (n_svar, n_nodes) -> (n_svar, n_nodes, 1)
            squeezed = True
            x3 = x[:, :, np.newaxis]
        else:
            squeezed = False
            x3 = x
        n_svar, n_nodes, n_modes = x3.shape
        if n_svar != self._nvar:
            raise ValueError(
                f"NeuralODE.dfun: expected {self._nvar} state variables, got {n_svar}"
            )
        nm = n_nodes * n_modes

        parts: List[np.ndarray] = [x3.reshape(n_svar, nm)]

        if self.n_cvar > 0:
            if coupling is None or np.asarray(coupling).size == 0:
                c_mat = np.zeros((self.n_cvar, nm), dtype=np.float32)
            else:
                c_arr = np.asarray(coupling, dtype=np.float32)
                if c_arr.ndim == 2:
                    c_arr = c_arr[:, :, np.newaxis]
                if c_arr.ndim != 3 or c_arr.shape[0] < self.n_cvar:
                    raise ValueError(
                        f"NeuralODE.dfun: expected coupling shape (>={self.n_cvar}, n_nodes, n_modes), "
                        f"got {c_arr.shape}"
                    )
                c_mat = np.broadcast_to(
                    c_arr[: self.n_cvar], (self.n_cvar, n_nodes, n_modes)
                ).reshape(self.n_cvar, nm)
            parts.append(c_mat)

        if self.n_lc_channels > 0:
            lc_mat = np.zeros((self.n_lc_channels, nm), dtype=np.float32)
            if not np.isscalar(local_coupling):
                for l_idx in range(self.n_lc_channels):
                    sv_idx = l_idx if l_idx < self._nvar else 0
                    lc_v = local_coupling * x3[sv_idx]
                    lc_mat[l_idx] = np.asarray(lc_v, dtype=np.float32).reshape(nm)
            elif float(local_coupling) != 0.0:
                for l_idx in range(self.n_lc_channels):
                    sv_idx = l_idx if l_idx < self._nvar else 0
                    lc_mat[l_idx] = (float(local_coupling) * x3[sv_idx]).reshape(nm)
            parts.append(lc_mat)

        if self.n_parm > 0:
            p_nodes = self.pack_conditioning_params(n_nodes)  # (n_nodes, n_parm)
            p_mat = np.repeat(p_nodes.T, n_modes, axis=1)  # (n_parm, n_nodes * n_modes)
            parts.append(p_mat)

        h = np.vstack(parts).astype(np.float32, copy=False)  # (d_in, nm)
        if self.in_mean is not None and self.in_inv_std is not None:
            h = (h - self.in_mean[:, np.newaxis]) * self.in_inv_std[:, np.newaxis]

        layers = self.unpack_layers()
        n_layers = len(layers)
        for li, (W, b) in enumerate(layers):
            h = (W @ h) + b[:, np.newaxis]
            if li + 1 < n_layers:
                h = _apply_activation_np(h, self.activation, self.leaky_slope)

        if self.out_scale is not None and self.out_bias is not None:
            h = h * self.out_scale[:, np.newaxis] + self.out_bias[:, np.newaxis]

        out = h.reshape(n_svar, n_nodes, n_modes).astype(out_dtype, copy=False)
        return out[:, :, 0] if squeezed else out
