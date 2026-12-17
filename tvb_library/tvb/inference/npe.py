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

"""
Neural Posterior Estimation (NPE), prior-predictive Monte Carlo simulation
banks, online SBI training, and posterior inference for TVB.
"""

from __future__ import annotations

import copy
import io
import json
import math
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from tvb.basic.repr_html import (
    PlotGallery,
    ReprHTMLMixin,
    VisualBlock,
    format_value,
    svg_loss_curve,
)
from tvb.datatypes.inference import AmortizedPosterior, PosteriorResult, SimulationBank
from tvb.inference.cde import (
    AttnMAFEstimator,
    MAFEstimator,
    MDNEstimator,
    NSFEstimator,
    _logsumexp,
    _parse_train_kwargs,
    _resolve_backend,
    _to_cpp_train_config,
    estimator_from_bytes,
)
from tvb.inference.features_pipeline import FeaturePipeline, compile_simulator_for_mc
from tvb.inference.priors import prior_from_dict

__all__ = [
    "Standardizer",
    "NPE",
    "sample_prior_predictive",
    "sbi_train_online",
    "infer_posterior",
]

_CPP_NPE_MAGIC = b"TVBN"
_NP_NPE_MAGIC = b"TVBN_NP1"
_ESTIMATOR_CLASSES = {
    "MDN": MDNEstimator,
    "MAF": MAFEstimator,
    "NSF": NSFEstimator,
    "ATTNMAF": AttnMAFEstimator,
}
_CANONICAL_EST_NAMES = {
    "MDN": "MDN",
    "MAF": "MAF",
    "NSF": "NSF",
    "ATTNMAF": "AttnMAF",
    "ATTN_MAF": "AttnMAF",
}


def _get_cpp():
    if (
        ("tvb.simulator.backend.cpp" in sys.modules and sys.modules["tvb.simulator.backend.cpp"] is None)
        or (
            "tvb.simulator.backend.cpp._cpp" in sys.modules
            and sys.modules["tvb.simulator.backend.cpp._cpp"] is None
        )
    ):
        return None
    try:
        from tvb.simulator.backend.cpp import _cpp

        return _cpp
    except Exception:
        return None


def _normalize_estimator_kind(kind: str) -> str:
    key = str(kind or "MAF").strip().upper()
    if key not in _CANONICAL_EST_NAMES:
        raise ValueError(
            f"Unsupported estimator kind {kind!r}; expected one of ('MDN', 'MAF', 'NSF', 'AttnMAF')."
        )
    return _CANONICAL_EST_NAMES[key]


def _make_serializable_kwargs(kw: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in kw.items():
        if k == "attn_bias":
            continue
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.integer,)):
            out[k] = int(v)
        elif isinstance(v, (np.floating,)):
            out[k] = float(v)
        elif isinstance(v, tuple):
            out[k] = list(v)
        elif isinstance(v, (str, int, float, bool, list, dict)) or v is None:
            out[k] = v
        else:
            out[k] = str(v)
    return out


class Standardizer(ReprHTMLMixin):
    """Feature / parameter mean-std standardizer supporting vector and token shapes."""

    def __init__(
        self,
        data: Optional[np.ndarray] = None,
        *,
        axis: Union[int, Tuple[int, ...]] = 0,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None,
        eps: float = 1e-8,
    ) -> None:
        self.eps = float(eps)
        if mean is not None and std is not None:
            self.mean = np.asarray(mean, dtype=np.float64)
            s = np.asarray(std, dtype=np.float64)
            self.std = np.where(s > self.eps, s, 1.0)
        elif data is not None:
            arr = np.asarray(data, dtype=np.float64)
            self.mean = np.mean(arr, axis=axis)
            s = np.std(arr, axis=axis)
            self.std = np.where(s > self.eps, s, 1.0)
        else:
            raise ValueError("Provide either `data` or both `mean` and `std` to Standardizer.")

    def standardize(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float64)
        return (arr - self.mean) / self.std

    def destandardize(self, x_norm: np.ndarray) -> np.ndarray:
        arr = np.asarray(x_norm, dtype=np.float64)
        return arr * self.std + self.mean

    # Compatibility aliases (tvbl/infer.py)
    transform = standardize
    forward = standardize
    inverse_transform = destandardize
    inverse = destandardize

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Standardizer":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64),
            std=np.asarray(d["std"], dtype=np.float64),
            eps=float(d.get("eps", 1e-8)),
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        fitted = getattr(self, "mean", None) is not None and getattr(self, "std", None) is not None
        status = ("ready", "Fitted") if fitted else ("unready", "Unfitted")
        details: Dict[str, Any] = {}
        eps = getattr(self, "eps", None)
        if eps is not None:
            details["eps"] = format_value(eps)
        subtitle = None
        if fitted:
            mean_arr = np.asarray(self.mean)
            std_arr = np.asarray(self.std)
            details["shape"] = str(mean_arr.shape)
            details["mean"] = format_value(mean_arr)
            details["std"] = format_value(std_arr)
            subtitle = f"dim={mean_arr.size}"
        return VisualBlock(
            "single",
            (),
            names="Standardizer",
            subtitles=subtitle,
            details=details,
            status=status,
        )


def _prior_to_dict_safe(prior: Any) -> Dict[str, Any]:
    if hasattr(prior, "to_dict"):
        return dict(prior.to_dict())
    return {
        "kind": type(prior).__name__,
        "dim": int(getattr(prior, "dim", 0)),
        "names": list(getattr(prior, "names", [])),
    }


def _reconstruct_prior_from_cpp(cpp_prior: Any) -> Any:
    """Wrap a C++ ``_cpp.infer.ProductPrior`` in Python ``ProductPrior``."""
    from tvb.inference.priors import (
        BoxUniform,
        Gamma,
        LogNormal,
        Normal,
        ProductPrior,
        TruncatedNormal,
    )

    kind_map = {
        "BoxUniform": 0,
        "Uniform": 0,
        "Normal": 1,
        "TruncatedNormal": 2,
        "LogNormal": 3,
        "Gamma": 4,
    }
    margs = []
    names = []
    for sp in cpp_prior.dims:
        k_str = str(sp.kind).split(".")[-1]
        t_str = str(sp.transform_kind).split(".")[-1].lower()
        name = str(sp.name)
        names.append(name)
        k_id = kind_map.get(k_str, -1)
        if k_id == 0:
            margs.append(BoxUniform([sp.low], [sp.high], names=[name], transforms=[t_str]))
        elif k_id == 1:
            margs.append(Normal(sp.param_a, sp.param_b, name=name, transform=t_str))
        elif k_id == 2:
            margs.append(TruncatedNormal(sp.param_a, sp.param_b, sp.low, sp.high, name=name, transform=t_str))
        elif k_id == 3:
            margs.append(LogNormal(sp.param_a, sp.param_b, name=name, transform=t_str))
        elif k_id == 4:
            margs.append(Gamma(sp.param_a, sp.param_b, name=name, transform=t_str))
        else:
            raise ValueError(f"Unsupported C++ PriorSpec1D kind {sp.kind!r}.")
    return ProductPrior(margs, names=names)


class NPE(ReprHTMLMixin):
    """
    Neural Posterior Estimation with unconstrained prior bijection, input/output
    standardization, optional deep ensemble averaging, and dual C++ / NumPy backends.
    """

    def __init__(
        self,
        estimator: Union[str, Any] = "MAF",
        ensemble_size: Union[int, str] = 1,
        estimator_kwargs: Optional[Dict[str, Any]] = None,
        backend: str = "auto",
        *,
        prior: Optional[Any] = None,
        verbose: bool = False,
        **extra_estimator_kwargs: Any,
    ) -> None:
        # Support tvbl/infer.py signature: NPE(prior, estimator="MAF", **kwargs)
        if not isinstance(estimator, str):
            prior = estimator
            if isinstance(ensemble_size, str):
                estimator = ensemble_size
                ensemble_size = int(extra_estimator_kwargs.pop("ensemble_size", 1))
            else:
                estimator = str(extra_estimator_kwargs.pop("estimator", "MAF"))

        self.estimator_kind = _normalize_estimator_kind(estimator)
        self.ensemble_size = int(ensemble_size)
        if self.ensemble_size <= 0:
            raise ValueError(f"ensemble_size must be positive, got {self.ensemble_size}.")
        self.backend = _resolve_backend(backend)
        self.verbose = bool(verbose)
        self.prior = prior

        merged_kw: Dict[str, Any] = dict(estimator_kwargs or {})
        merged_kw.update(extra_estimator_kwargs)
        self.estimator_kwargs = merged_kw

        self._cpp_post: Any = None
        self._estimators: List[Any] = []
        self._u_std: Optional[Standardizer] = None
        self._x_std: Optional[Standardizer] = None
        self._param_dim: int = 0
        self._feature_dim: int = 0
        self._seq_len: int = 0
        self._token_dim: int = 0
        self._is_token_mode: bool = self.estimator_kind == "AttnMAF"
        self._n_train: int = 0
        self._is_trained: bool = False
        self._loss_histories: List[np.ndarray] = []
        self._val_loss_histories: List[np.ndarray] = []
        self._attn_bias: Optional[np.ndarray] = (
            None
            if merged_kw.get("attn_bias") is None
            else np.asarray(merged_kw["attn_bias"], dtype=np.float64).copy()
        )

    @property
    def is_trained(self) -> bool:
        if self.backend == "cpp" and self._cpp_post is not None:
            return bool(self._cpp_post.is_trained)
        return bool(self._is_trained)

    @property
    def param_dim(self) -> int:
        return self._param_dim

    @property
    def feature_dim(self) -> int:
        return self._feature_dim

    @property
    def seq_len(self) -> int:
        return self._seq_len

    @property
    def token_dim(self) -> int:
        return self._token_dim

    @property
    def is_token_mode(self) -> bool:
        return self._is_token_mode

    @property
    def loss_histories(self) -> List[np.ndarray]:
        if self.backend == "cpp" and self._cpp_post is not None:
            return [np.asarray(h, dtype=np.float64) for h in self._cpp_post.loss_histories]
        return [h.copy() for h in self._loss_histories]

    @property
    def val_loss_histories(self) -> List[np.ndarray]:
        if self.backend == "cpp" and self._cpp_post is not None:
            return [np.asarray(h, dtype=np.float64) for h in self._cpp_post.val_loss_histories]
        return [h.copy() for h in self._val_loss_histories]

    def _infer_x_shape_for_fit(self, x: np.ndarray) -> Tuple[np.ndarray, int, int, int]:
        arr = np.asarray(x, dtype=np.float64)
        n = arr.shape[0]
        if not np.all(np.isfinite(arr)):
            raise ValueError("x contains NaN or Inf values.")

        if self.estimator_kind == "AttnMAF":
            if arr.ndim == 3:
                sl, td = int(arr.shape[1]), int(arr.shape[2])
                if "seq_len" in self.estimator_kwargs and int(self.estimator_kwargs["seq_len"]) != sl:
                    raise ValueError(
                        f"Configured seq_len={self.estimator_kwargs['seq_len']} mismatches x shape {arr.shape}."
                    )
                if "token_dim" in self.estimator_kwargs and int(self.estimator_kwargs["token_dim"]) != td:
                    raise ValueError(
                        f"Configured token_dim={self.estimator_kwargs['token_dim']} mismatches x shape {arr.shape}."
                    )
                return np.ascontiguousarray(arr), sl * td, sl, td
            if arr.ndim == 2:
                sl = self.estimator_kwargs.get("seq_len", self.estimator_kwargs.get("n_tokens", 0))
                td = self.estimator_kwargs.get("token_dim", 0)
                if not sl or not td:
                    raise ValueError(
                        "For AttnMAF with flattened 2D x, provide `seq_len` and `token_dim` in estimator_kwargs."
                    )
                sl, td = int(sl), int(td)
                if arr.shape[1] != sl * td:
                    raise ValueError(
                        f"Flattened x width {arr.shape[1]} != seq_len * token_dim ({sl} * {td})."
                    )
                return np.ascontiguousarray(arr.reshape(n, sl, td)), sl * td, sl, td
            raise ValueError(f"AttnMAF expects 2D or 3D x, got shape {arr.shape}.")

        if arr.ndim == 3:
            arr = arr.reshape(n, -1)
        elif arr.ndim != 2:
            raise ValueError(f"Expected 2D x (N, F), got shape {arr.shape}.")
        return np.ascontiguousarray(arr), int(arr.shape[1]), 0, 0

    def _build_cpp_estimator_params(self, cpp: Any, sl: int, td: int) -> Any:
        kw = self.estimator_kwargs
        ep_kwargs: Dict[str, Any] = {
            "ensemble_size": self.ensemble_size,
        }
        direct_keys = (
            "n_components",
            "n_blocks",
            "hidden_dims",
            "hidden_units",
            "n_hidden_layers",
            "context_units",
            "alpha_limit",
            "permute",
            "n_bins",
            "tail_bound",
            "d_model",
            "n_heads",
            "ffn_mult",
            "attn_type",
        )
        for k in direct_keys:
            if k in kw and kw[k] is not None:
                v = kw[k]
                if k == "context_units" and isinstance(v, bool):
                    v = 16 if v else 0
                elif k == "hidden_dims":
                    v = [int(h) for h in v]
                ep_kwargs[k] = v

        # Alias mappings between CDE constructors and C++ EstimatorParams
        if "n_flows" in kw and "n_blocks" not in ep_kwargs:
            ep_kwargs["n_blocks"] = int(kw["n_flows"])
        if "flow_blocks" in kw and "n_blocks" not in ep_kwargs:
            ep_kwargs["n_blocks"] = int(kw["flow_blocks"])
        if "enc_n_blocks" in kw and kw["enc_n_blocks"] is not None:
            ep_kwargs["enc_n_blocks"] = int(kw["enc_n_blocks"])
        elif "enc_blocks" in kw and kw["enc_blocks"] is not None:
            ep_kwargs["enc_n_blocks"] = int(kw["enc_blocks"])

        if sl > 0 and td > 0:
            ep_kwargs["seq_len"] = sl
            ep_kwargs["token_dim"] = td
        elif "seq_len" in kw or "n_tokens" in kw:
            ep_kwargs["seq_len"] = int(kw.get("seq_len", kw.get("n_tokens", 0)))
            ep_kwargs["token_dim"] = int(kw.get("token_dim", 0))

        return cpp.infer.EstimatorParams(**ep_kwargs)

    def _build_numpy_cde(self, pdim: int, fdim: int, sl: int, td: int) -> Any:
        kw = dict(self.estimator_kwargs)
        kw.pop("backend", None)
        kw.pop("seq_len", None)
        kw.pop("token_dim", None)
        kw.pop("n_tokens", None)
        kw.pop("attn_bias", None)
        if self.estimator_kind == "AttnMAF":
            n_blk = kw.pop("n_blocks", None)
            if n_blk is not None and kw.get("flow_blocks") is None and kw.get("n_flows") is None:
                kw["flow_blocks"] = int(n_blk)
            return AttnMAFEstimator(
                pdim,
                sl,
                td,
                attn_bias=self._attn_bias,
                backend="numpy",
                **kw,
            )
        if self.estimator_kind in ("MAF", "NSF"):
            f_blk = kw.pop("flow_blocks", None)
            if f_blk is not None and kw.get("n_blocks") is None and kw.get("n_flows") is None:
                kw["n_blocks"] = int(f_blk)
        cls = _ESTIMATOR_CLASSES[self.estimator_kind.upper()]
        return cls(pdim, fdim, backend="numpy", **kw)

    def _check_attn_bias_supported(self, attn_bias: Optional[np.ndarray]) -> None:
        if attn_bias is not None and self.estimator_kind != "AttnMAF":
            raise ValueError(
                f"attn_bias is only supported for AttnMAF NPE, not {self.estimator_kind!r}."
            )

    def fit(
        self,
        prior_or_theta: Any,
        theta_or_x: Any,
        x: Optional[Any] = None,
        *,
        attn_bias: Optional[np.ndarray] = None,
        config: Any = None,
        **train_kwargs: Any,
    ) -> "NPE":
        self._check_attn_bias_supported(attn_bias)
        self._check_attn_bias_supported(self._attn_bias)
        if x is None:
            if self.prior is None:
                raise ValueError("NPE.fit requires `(prior, theta, x)` when prior was not set in __init__.")
            prior = self.prior
            theta = prior_or_theta
            x_in = theta_or_x
        else:
            prior = prior_or_theta
            theta = theta_or_x
            x_in = x

        self.prior = prior
        th = np.asarray(theta, dtype=np.float64)
        if th.ndim != 2:
            raise ValueError(f"theta must be 2D (N, D), got shape {th.shape}.")
        if not np.all(np.isfinite(th)):
            raise ValueError("theta contains NaN or Inf values.")

        x_arr, fdim, sl, td = self._infer_x_shape_for_fit(x_in)
        if th.shape[0] != x_arr.shape[0]:
            raise ValueError(
                f"Sample count mismatch: theta has {th.shape[0]} rows, x has {x_arr.shape[0]} rows."
            )

        self._param_dim = int(th.shape[1])
        self._feature_dim = int(fdim)
        self._seq_len = int(sl)
        self._token_dim = int(td)
        self._is_token_mode = self.estimator_kind == "AttnMAF"
        self._n_train = int(th.shape[0])

        eff_bias = attn_bias if attn_bias is not None else self._attn_bias
        if eff_bias is not None:
            self._attn_bias = np.asarray(eff_bias, dtype=np.float64).copy()

        cfg = _parse_train_kwargs(config=config, verbose=self.verbose, **train_kwargs)

        if self.backend == "cpp":
            cpp = _get_cpp()
            if cpp is None:
                raise RuntimeError("C++ backend requested, but _cpp extension is unavailable.")
            cpp_prior = prior.to_cpp() if hasattr(prior, "to_cpp") else prior
            if hasattr(prior, "to_cpp") is False and not isinstance(prior, cpp.infer.ProductPrior):
                raise TypeError("Prior must implement .to_cpp() or be an _cpp.infer.ProductPrior.")
            kind_enum = {
                "MDN": cpp.cde.CdeKind.MDN,
                "MAF": cpp.cde.CdeKind.MAF,
                "NSF": cpp.cde.CdeKind.NSF,
                "AttnMAF": cpp.cde.CdeKind.AttnMAF,
            }[self.estimator_kind]
            ep = self._build_cpp_estimator_params(cpp, sl, td)
            train_cfg = _to_cpp_train_config(cpp.cde, cfg)
            post = cpp.infer.NpePosterior()
            if self._attn_bias is not None:
                post.fit(
                    cpp_prior,
                    np.ascontiguousarray(th, dtype=np.float64),
                    x_arr,
                    kind_enum,
                    ep,
                    train_cfg,
                    attn_bias=np.ascontiguousarray(self._attn_bias, dtype=np.float64),
                )
            else:
                post.fit(
                    cpp_prior,
                    np.ascontiguousarray(th, dtype=np.float64),
                    x_arr,
                    kind_enum,
                    ep,
                    train_cfg,
                )
            self._cpp_post = post
            self._estimators = []
            if not hasattr(prior, "sample"):
                self.prior = _reconstruct_prior_from_cpp(post.prior)
            self._is_trained = True
            return self

        # Pure-NumPy path
        u = np.asarray(prior.to_unconstrained(th), dtype=np.float64)
        self._u_std = Standardizer(u, axis=0)
        u_norm = self._u_std.standardize(u)
        if self._is_token_mode:
            self._x_std = Standardizer(x_arr, axis=(0, 1))
        else:
            self._x_std = Standardizer(x_arr, axis=0)
        x_norm = self._x_std.standardize(x_arr)

        base_seed = int(cfg["seed"])
        self._estimators = []
        self._loss_histories = []
        self._val_loss_histories = []
        for m in range(self.ensemble_size):
            est = self._build_numpy_cde(self._param_dim, self._feature_dim, sl, td)
            m_cfg = dict(cfg)
            m_cfg["seed"] = base_seed + m * 1009
            est.fit(u_norm, x_norm, attn_bias=self._attn_bias, **m_cfg)
            self._estimators.append(est)
            self._loss_histories.append(est.loss_history)
            self._val_loss_histories.append(est.val_loss_history)

        self._cpp_post = None
        self._is_trained = True
        return self

    def train(
        self,
        params_or_prior: Any,
        features_or_theta: Any,
        x: Optional[Any] = None,
        **kwargs: Any,
    ) -> "NPE":
        """Compatibility alias for :meth:`fit`."""
        return self.fit(params_or_prior, features_or_theta, x, **kwargs)

    def _check_trained(self) -> None:
        if not self.is_trained:
            raise RuntimeError("NPE: posterior is not trained. Call .fit() first.")

    def _prepare_x_obs_sample(self, x_obs: Any) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(x_obs, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x_obs contains NaN or Inf values.")
        if self._is_token_mode:
            if arr.ndim == 1 and arr.shape[0] == self._seq_len * self._token_dim:
                return arr.reshape(1, self._seq_len, self._token_dim), True
            if arr.ndim == 2 and arr.shape == (self._seq_len, self._token_dim):
                return arr[None, :, :], True
            if arr.ndim == 2 and arr.shape[1] == self._seq_len * self._token_dim:
                return arr.reshape(arr.shape[0], self._seq_len, self._token_dim), False
            if arr.ndim == 3 and arr.shape[1:] == (self._seq_len, self._token_dim):
                return arr, False
            raise ValueError(
                f"Incompatible x_obs shape {arr.shape} for token shape ({self._seq_len}, {self._token_dim})."
            )
        if arr.ndim == 1:
            if arr.shape[0] != self._feature_dim:
                raise ValueError(
                    f"Expected 1D x_obs length {self._feature_dim}, got {arr.shape}."
                )
            return arr[None, :], True
        if arr.ndim == 2:
            if arr.shape[1] != self._feature_dim:
                raise ValueError(
                    f"Expected 2D x_obs shape (M, {self._feature_dim}), got {arr.shape}."
                )
            return arr, False
        raise ValueError(f"Expected 1D or 2D x_obs, got shape {arr.shape}.")

    def _prepare_x_obs_eval(self, x_obs: Any, n_rows: int) -> Tuple[np.ndarray, bool]:
        arr = np.asarray(x_obs, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError("x_obs contains NaN or Inf values.")
        if self._is_token_mode:
            if arr.ndim == 1 and arr.shape[0] == self._feature_dim:
                seq = arr.reshape(1, self._seq_len, self._token_dim)
                return np.broadcast_to(seq, (n_rows, self._seq_len, self._token_dim)), True
            if arr.ndim == 2 and arr.shape == (self._seq_len, self._token_dim):
                return np.broadcast_to(arr[None, :, :], (n_rows, self._seq_len, self._token_dim)), True
            if arr.ndim == 2 and arr.shape[1] == self._feature_dim:
                seq = arr.reshape(arr.shape[0], self._seq_len, self._token_dim)
                if arr.shape[0] == 1 and n_rows > 1:
                    return np.broadcast_to(seq, (n_rows, self._seq_len, self._token_dim)), True
                if arr.shape[0] == n_rows:
                    return seq, False
            if arr.ndim == 3 and arr.shape[1:] == (self._seq_len, self._token_dim):
                if arr.shape[0] == 1 and n_rows > 1:
                    return np.broadcast_to(arr, (n_rows, self._seq_len, self._token_dim)), True
                if arr.shape[0] == n_rows:
                    return arr, False
            raise ValueError(f"Incompatible x_obs shape {arr.shape} for {n_rows} theta rows.")

        if arr.ndim == 1:
            if arr.shape[0] != self._feature_dim:
                raise ValueError(f"Expected x_obs length {self._feature_dim}, got {arr.shape}.")
            return np.broadcast_to(arr[None, :], (n_rows, self._feature_dim)), True
        if arr.ndim == 2 and arr.shape[1] == self._feature_dim:
            if arr.shape[0] == 1 and n_rows > 1:
                return np.broadcast_to(arr, (n_rows, self._feature_dim)), True
            if arr.shape[0] == n_rows:
                return arr, False
        raise ValueError(f"Incompatible x_obs shape {arr.shape} for {n_rows} theta rows.")

    def sample(
        self,
        x_obs: np.ndarray,
        n_samples: int = 1000,
        seed: int = 0,
        attn_bias: Optional[np.ndarray] = None,
        *,
        rng: Optional[np.random.Generator] = None,
    ) -> np.ndarray:
        self._check_attn_bias_supported(attn_bias)
        self._check_trained()
        n_samp = int(n_samples)
        if n_samp <= 0:
            raise ValueError(f"n_samples must be positive, got {n_samples}.")
        actual_seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else int(seed)

        if self.backend == "cpp" and self._cpp_post is not None:
            arr = None if x_obs is None else np.ascontiguousarray(x_obs, dtype=np.float64)
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            return np.asarray(
                self._cpp_post.sample(arr, n_samp, actual_seed, attn_bias=ab),
                dtype=np.float64,
            )

        xs, is_single = self._prepare_x_obs_sample(x_obs)
        x_norm = np.ascontiguousarray(self._x_std.standardize(xs), dtype=np.float64)
        m_obs = x_norm.shape[0]
        k_ens = len(self._estimators)

        if k_ens == 1:
            u_norm = self._estimators[0].sample(
                x_norm, n_samp, seed=actual_seed, attn_bias=attn_bias
            )
            if u_norm.ndim == 2:
                u_norm = u_norm[None, :, :]
        else:
            r = np.random.default_rng(actual_seed)
            counts = r.multinomial(n_samp, np.full(k_ens, 1.0 / k_ens))
            chunks = []
            for m_idx, c in enumerate(counts):
                if c > 0:
                    s_m = self._estimators[m_idx].sample(
                        x_norm,
                        int(c),
                        seed=actual_seed + (m_idx + 1) * 7919,
                        attn_bias=attn_bias,
                    )
                    if s_m.ndim == 2:
                        s_m = s_m[None, :, :]
                    chunks.append(s_m)
            u_norm = np.concatenate(chunks, axis=1)
            for row_i in range(m_obs):
                perm = r.permutation(n_samp)
                u_norm[row_i] = u_norm[row_i, perm]

        u = self._u_std.destandardize(u_norm.reshape(-1, self._param_dim))
        th = np.asarray(self.prior.from_unconstrained(u), dtype=np.float64).reshape(
            m_obs, n_samp, self._param_dim
        )
        return th[0] if is_single else th

    def log_prob(
        self,
        theta: np.ndarray,
        x_obs: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._check_attn_bias_supported(attn_bias)
        self._check_trained()
        th = np.asarray(theta, dtype=np.float64)
        if th.ndim == 1:
            th = th[None, :]
        elif th.ndim != 2:
            raise ValueError(f"theta must be 1D or 2D, got {th.shape}.")
        if th.shape[1] != self._param_dim:
            raise ValueError(f"Expected theta dim {self._param_dim}, got {th.shape[1]}.")

        if self.backend == "cpp" and self._cpp_post is not None:
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            return np.asarray(
                self._cpp_post.log_prob(
                    np.ascontiguousarray(th, dtype=np.float64),
                    None if x_obs is None else np.ascontiguousarray(x_obs, dtype=np.float64),
                    attn_bias=ab,
                ),
                dtype=np.float64,
            )

        xe, _ = self._prepare_x_obs_eval(x_obs, th.shape[0])
        x_norm = np.ascontiguousarray(self._x_std.standardize(xe), dtype=np.float64)

        in_supp = np.asarray(self.prior.in_support(th, strict=True), dtype=bool)
        if not np.all(in_supp):
            out = np.full(th.shape[0], -np.inf, dtype=np.float64)
            if np.any(in_supp):
                out[in_supp] = self.log_prob(th[in_supp], xe[in_supp], attn_bias=attn_bias)
            return out

        u = np.asarray(self.prior.to_unconstrained(th), dtype=np.float64)
        u_norm = np.ascontiguousarray(self._u_std.standardize(u), dtype=np.float64)

        lp_stack = np.vstack(
            [est.log_prob(u_norm, x_norm, attn_bias=attn_bias) for est in self._estimators]
        )  # (K, N)
        k_ens = len(self._estimators)
        lp_unorm = _logsumexp(lp_stack, axis=0) - math.log(float(k_ens))
        log_det_std = float(np.sum(np.log(self._u_std.std)))
        ladj = np.asarray(self.prior.log_abs_det_jacobian(th), dtype=np.float64)
        return lp_unorm - log_det_std + ladj

    def grad_log_prob(
        self,
        theta: np.ndarray,
        x_obs: np.ndarray,
        attn_bias: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        self._check_attn_bias_supported(attn_bias)
        self._check_trained()
        th = np.asarray(theta, dtype=np.float64)
        single = th.ndim == 1
        if single:
            th = th[None, :]
        elif th.ndim != 2:
            raise ValueError(f"theta must be 1D or 2D, got {th.shape}.")
        if th.shape[1] != self._param_dim:
            raise ValueError(f"Expected theta dim {self._param_dim}, got {th.shape[1]}.")

        xe, is_single = self._prepare_x_obs_eval(x_obs, th.shape[0])
        in_supp = np.asarray(self.prior.in_support(th, strict=True), dtype=bool)
        if not np.all(in_supp):
            grad = np.zeros_like(th, dtype=np.float64)
            if np.any(in_supp):
                x_sub = x_obs if is_single else xe[in_supp]
                grad[in_supp] = self.grad_log_prob(
                    th[in_supp], x_sub, attn_bias=attn_bias
                )
            return grad[0] if single else grad

        if self.backend == "cpp" and self._cpp_post is not None:
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            grad = np.asarray(
                self._cpp_post.grad_log_prob(
                    np.ascontiguousarray(th, dtype=np.float64),
                    None if x_obs is None else np.ascontiguousarray(x_obs, dtype=np.float64),
                    attn_bias=ab,
                ),
                dtype=np.float64,
            )
            return grad[0] if single else grad

        x_norm = np.ascontiguousarray(self._x_std.standardize(xe), dtype=np.float64)

        u = np.asarray(self.prior.to_unconstrained(th), dtype=np.float64)
        u_norm = np.ascontiguousarray(self._u_std.standardize(u), dtype=np.float64)

        if len(self._estimators) == 1:
            g_unorm = self._estimators[0].grad_log_prob_theta(
                u_norm, x_norm, attn_bias=attn_bias
            )
        else:
            lp_list = [
                est.log_prob(u_norm, x_norm, attn_bias=attn_bias) for est in self._estimators
            ]
            lp_stack = np.vstack(lp_list)
            log_mix = _logsumexp(lp_stack, axis=0, keepdims=True)
            weights = np.exp(lp_stack - log_mix)  # (K, N)
            g_unorm = np.zeros_like(u_norm, dtype=np.float64)
            for m_idx, est in enumerate(self._estimators):
                g_m = est.grad_log_prob_theta(u_norm, x_norm, attn_bias=attn_bias)
                g_unorm += weights[m_idx, :, None] * g_m

        g_u = g_unorm / self._u_std.std[None, :]
        du_dth = np.asarray(self.prior.du_dtheta(th), dtype=np.float64)
        dladj = np.asarray(self.prior.d_log_abs_det_jacobian_dtheta(th), dtype=np.float64)
        grad = g_u * du_dth + dladj
        return grad[0] if single else grad

    def active_subspace(
        self,
        x_obs: np.ndarray,
        theta_samples: Optional[np.ndarray] = None,
        n_samples: int = 512,
        seed: int = 0,
        attn_bias: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        self._check_attn_bias_supported(attn_bias)
        self._check_trained()
        if theta_samples is None:
            th = self.sample(x_obs, n_samples=n_samples, seed=seed, attn_bias=attn_bias)
        else:
            th = np.asarray(theta_samples, dtype=np.float64)
            if th.ndim == 1:
                th = th[None, :]

        in_supp = np.asarray(self.prior.in_support(th, strict=True), dtype=bool)
        if not np.any(in_supp):
            d = int(self._param_dim)
            return np.zeros(d, dtype=np.float64), np.eye(d, dtype=np.float64)
        th = np.ascontiguousarray(th[in_supp], dtype=np.float64)

        if self.backend == "cpp" and self._cpp_post is not None:
            ab = None if attn_bias is None else np.ascontiguousarray(attn_bias, dtype=np.float64)
            evals, evecs = self._cpp_post.active_subspace(
                None if x_obs is None else np.ascontiguousarray(x_obs, dtype=np.float64),
                th,
                attn_bias=ab,
            )
            return np.asarray(evals, dtype=np.float64), np.asarray(evecs, dtype=np.float64)

        grads = self.grad_log_prob(th, x_obs, attn_bias=attn_bias)
        finite = np.all(np.isfinite(grads), axis=1)
        grads = grads[finite]
        if grads.shape[0] == 0:
            d = int(self._param_dim)
            return np.zeros(d, dtype=np.float64), np.eye(d, dtype=np.float64)
        c_mat = (grads.T @ grads) / float(grads.shape[0])
        c_mat = 0.5 * (c_mat + c_mat.T)
        evals, evecs = np.linalg.eigh(c_mat)
        evals = np.maximum(evals[::-1], 0.0)
        evecs = evecs[:, ::-1]
        return np.asarray(evals, dtype=np.float64), np.asarray(evecs, dtype=np.float64)

    def to_bytes(self) -> bytes:
        self._check_trained()
        if self.backend == "cpp" and self._cpp_post is not None:
            return bytes(self._cpp_post.to_bytes())

        meta = {
            "estimator_kind": self.estimator_kind,
            "ensemble_size": int(self.ensemble_size),
            "param_dim": int(self._param_dim),
            "feature_dim": int(self._feature_dim),
            "seq_len": int(self._seq_len),
            "token_dim": int(self._token_dim),
            "is_token_mode": bool(self._is_token_mode),
            "n_train": int(self._n_train),
            "prior_spec": _prior_to_dict_safe(self.prior),
            "u_std": self._u_std.to_dict(),
            "x_std": self._x_std.to_dict(),
            "estimator_kwargs": _make_serializable_kwargs(self.estimator_kwargs),
            "loss_histories": [h.tolist() for h in self._loss_histories],
            "val_loss_histories": [h.tolist() for h in self._val_loss_histories],
            "has_attn_bias": self._attn_bias is not None,
        }
        arrays: Dict[str, np.ndarray] = {
            "meta_json": np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8)
        }
        for idx, est in enumerate(self._estimators):
            arrays[f"est_{idx}"] = np.frombuffer(est.to_bytes(), dtype=np.uint8)
        if self._attn_bias is not None:
            arrays["attn_bias"] = self._attn_bias
        buf = io.BytesIO()
        np.savez(buf, **arrays)
        return _NP_NPE_MAGIC + buf.getvalue()

    @classmethod
    def from_bytes(cls, blob: bytes, backend: str = "auto") -> "NPE":
        raw = bytes(blob)
        b_req = str(backend or "auto").strip().lower()
        if b_req not in ("auto", "cpp", "numpy"):
            raise ValueError(f"Unsupported backend {backend!r}.")

        if raw.startswith(_NP_NPE_MAGIC):
            if b_req == "cpp":
                raise ValueError("TVBN_NP1 blob was saved with backend='numpy' and cannot load as backend='cpp'.")
            buf = io.BytesIO(raw[len(_NP_NPE_MAGIC) :])
            with np.load(buf, allow_pickle=False) as zf:
                meta = json.loads(bytes(zf["meta_json"].tobytes()).decode("utf-8"))
                npe = cls(
                    estimator=meta["estimator_kind"],
                    ensemble_size=int(meta["ensemble_size"]),
                    estimator_kwargs=meta.get("estimator_kwargs") or {},
                    backend="numpy",
                )
                npe._param_dim = int(meta["param_dim"])
                npe._feature_dim = int(meta["feature_dim"])
                npe._seq_len = int(meta["seq_len"])
                npe._token_dim = int(meta["token_dim"])
                npe._is_token_mode = bool(meta["is_token_mode"])
                npe._n_train = int(meta["n_train"])
                npe.prior = prior_from_dict(meta["prior_spec"])
                npe._u_std = Standardizer.from_dict(meta["u_std"])
                npe._x_std = Standardizer.from_dict(meta["x_std"])
                npe._estimators = [
                    estimator_from_bytes(bytes(zf[f"est_{idx}"].tobytes()), backend="numpy")
                    for idx in range(npe.ensemble_size)
                ]
                npe._loss_histories = [
                    np.asarray(h, dtype=np.float64) for h in meta["loss_histories"]
                ]
                npe._val_loss_histories = [
                    np.asarray(h, dtype=np.float64) for h in meta["val_loss_histories"]
                ]
                if meta.get("has_attn_bias") and "attn_bias" in zf.files:
                    npe._attn_bias = np.array(zf["attn_bias"], dtype=np.float64)
                npe._is_trained = True
                return npe

        if raw.startswith(_CPP_NPE_MAGIC):
            if b_req == "numpy":
                raise ValueError("TVBN blob requires backend='cpp' (or backend='auto' with _cpp available).")
            cpp = _get_cpp()
            if cpp is None:
                raise RuntimeError("TVBN blob requires _cpp.infer.NpePosterior, which is unavailable.")
            post = cpp.infer.NpePosterior.from_bytes(raw)
            kind_str = str(post.est_kind).split(".")[-1]
            npe = cls(
                estimator=_normalize_estimator_kind(kind_str),
                ensemble_size=int(post.ensemble_size),
                backend="cpp",
            )
            npe._cpp_post = post
            npe._param_dim = int(post.param_dim)
            npe._feature_dim = int(post.feature_dim)
            npe._seq_len = int(post.seq_len)
            npe._token_dim = int(post.token_dim)
            npe._is_token_mode = bool(post.is_token_mode)
            npe._n_train = int(post.n_train)
            npe.prior = _reconstruct_prior_from_cpp(post.prior)
            npe._is_trained = bool(post.is_trained)
            return npe

        raise ValueError("Unrecognized NPE blob header; expected TVBN or TVBN_NP1.")

    def to_datatype(
        self,
        param_names: Optional[Sequence[str]] = None,
        feature_names: Optional[Sequence[str]] = None,
        feature_config: Optional[Dict[str, Any]] = None,
        training_metadata: Optional[Dict[str, Any]] = None,
    ) -> AmortizedPosterior:
        """Package this trained NPE into a standalone :class:`AmortizedPosterior` datatype."""
        self._check_trained()
        blob = self.to_bytes()
        lh_all = self.loss_histories
        vh_all = self.val_loss_histories
        lh0 = lh_all[0] if lh_all else np.empty(0, dtype=np.float64)
        vh0 = vh_all[0] if vh_all else np.empty(0, dtype=np.float64)
        pnames = (
            list(param_names)
            if param_names is not None
            else list(getattr(self.prior, "names", []))
        )
        tmeta: Dict[str, Any] = {
            "param_dim": int(self._param_dim),
            "feature_dim": int(self._feature_dim),
            "seq_len": int(self._seq_len),
            "token_dim": int(self._token_dim),
            "is_token_mode": bool(self._is_token_mode),
            "n_train": int(self._n_train),
            "loss_histories": [h.tolist() for h in lh_all],
            "val_loss_histories": [h.tolist() for h in vh_all],
            "estimator_kwargs": _make_serializable_kwargs(self.estimator_kwargs),
        }
        if training_metadata:
            tmeta.update(dict(training_metadata))
        return AmortizedPosterior(
            estimator_kind=self.estimator_kind,
            ensemble_size=int(self.ensemble_size),
            param_names=pnames,
            feature_names=list(feature_names or []),
            prior_spec=_prior_to_dict_safe(self.prior),
            feature_config=dict(feature_config or {}),
            tvbn_blob=np.frombuffer(blob, dtype=np.uint8).copy(),
            backend_kind=self.backend,
            loss_history=np.asarray(lh0, dtype=np.float64),
            val_loss_history=np.asarray(vh0, dtype=np.float64),
            training_metadata=tmeta,
        )

    @classmethod
    def from_datatype(
        cls,
        dt: AmortizedPosterior,
        backend: str = "auto",
    ) -> "NPE":
        """Reconstruct a trained :class:`NPE` from an :class:`AmortizedPosterior` datatype."""
        npe = cls.from_bytes(dt.blob_bytes, backend=backend)
        if dt.prior_spec and getattr(npe, "prior", None) is None:
            npe.prior = prior_from_dict(dt.prior_spec)
        if dt.param_names and hasattr(npe.prior, "names"):
            npe.prior.names = list(dt.param_names)
        return npe

    def _attach_visual_training_summary(self, cde_details: Dict[str, Any]):
        final_train = None
        final_val = None
        if not self.is_trained:
            return final_train, final_val
        try:
            lhs = self.loss_histories
            vhs = self.val_loss_histories
            ends = [float(h[-1]) for h in (lhs or ()) if len(h) > 0]
            if ends:
                final_train = float(np.mean(ends))
                cde_details["final_train_loss"] = format_value(final_train)
            vends = [float(h[-1]) for h in (vhs or ()) if len(h) > 0]
            if vends:
                final_val = float(np.mean(vends))
                cde_details["final_val_loss"] = format_value(final_val)
            if lhs and len(lhs[0]) >= 2:
                val_curve = vhs[0] if (vhs and len(vhs[0]) >= 2) else None
                lc = svg_loss_curve(lhs[0], secondary=val_curve, title="train NLL", secondary_label="val", x_label="epoch")
                if lc is not None:
                    cde_details["_plots"] = PlotGallery((lc,))
        except Exception:
            pass
        return final_train, final_val

    def _build_cde_visual_block(self, status):
        cde_details: Dict[str, Any] = {
            "estimator_kind": self.estimator_kind,
            "ensemble_size": self.ensemble_size,
            "backend": self.backend,
        }
        for key, val in (("param_dim", self._param_dim), ("feature_dim", self._feature_dim), ("n_train", self._n_train)):
            if val:
                cde_details[key] = val
        if self._is_token_mode and (self._seq_len or self._token_dim):
            cde_details["seq_len"] = self._seq_len
            cde_details["token_dim"] = self._token_dim
        if self.estimator_kwargs:
            filtered_kw = {k: v for k, v in self.estimator_kwargs.items() if k != "attn_bias"}
            if filtered_kw:
                cde_details["estimator_kwargs"] = format_value(filtered_kw)

        final_train, final_val = self._attach_visual_training_summary(cde_details)
        cde_sub_parts = [f"ensemble={self.ensemble_size}", f"backend={self.backend}"]
        if final_val is not None:
            cde_sub_parts.append(f"val={format_value(final_val)}")
        elif final_train is not None:
            cde_sub_parts.append(f"loss={format_value(final_train)}")

        return VisualBlock(
            "single",
            (),
            names=f"{self.estimator_kind} Ensemble" if self.ensemble_size > 1 else self.estimator_kind,
            subtitles=", ".join(cde_sub_parts),
            details=cde_details,
            status=status,
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        status = ("ready", "Trained") if self.is_trained else ("unready", "Untrained")

        top_details: Dict[str, Any] = {
            "estimator_kind": self.estimator_kind,
            "ensemble_size": self.ensemble_size,
            "backend": self.backend,
            "token_mode": self.is_token_mode,
        }
        for key, val in (("param_dim", self._param_dim), ("feature_dim", self._feature_dim), ("n_train", self._n_train)):
            if val:
                top_details[key] = val
        if self._is_token_mode and (self._seq_len or self._token_dim):
            top_details["token_shape"] = f"({self._seq_len}, {self._token_dim})"

        serial_children: List[Any] = []
        if self.prior is not None:
            serial_children.append(self.prior)

        std_pairs = [(n, s) for n, s in (("u_std", self._u_std), ("x_std", self._x_std)) if s is not None]
        if std_pairs:
            serial_children.append(
                VisualBlock(
                    "parallel",
                    [s for _, s in std_pairs],
                    names=[n for n, _ in std_pairs],
                    title="Standardizers",
                    status="neutral",
                    dash_wrapped=True,
                )
            )
        serial_children.append(self._build_cde_visual_block(status))

        sub_parts = [self.estimator_kind, f"K={self.ensemble_size}", self.backend]
        if self._n_train:
            sub_parts.append(f"n_train={self._n_train}")

        return VisualBlock(
            "serial",
            serial_children,
            title="NPE",
            subtitles=", ".join(sub_parts),
            details=top_details,
            status=status,
            dash_wrapped=True,
        )


# ---------------------------------------------------------------------------
# Prior-predictive simulation & online SBI training helpers
# ---------------------------------------------------------------------------


def _attach_obsnoise_gfun_scaling(obsnoise_obj: Any) -> None:
    """Scale ``obsnoise.generate`` by ``sqrt(2 * nsig)`` on per-sim clones."""
    if getattr(obsnoise_obj, "_tvb_gfun_wrapped", False):
        return
    orig_generate = obsnoise_obj.generate

    def _scaled_generate(shape, lo=-1.0, hi=1.0):
        raw = orig_generate(shape=shape, lo=lo, hi=hi)
        g = np.asarray(obsnoise_obj.gfun(np.zeros(shape, dtype=np.float64)), dtype=np.float64)
        if g.ndim == 1 and len(shape) == 2:
            if g.size == shape[0]:
                g = g[:, None]
            elif g.size == shape[1]:
                g = g[None, :]
        elif g.shape != tuple(shape) and g.size == int(np.prod(shape)):
            g = g.reshape(shape)
        return raw * g

    obsnoise_obj.generate = _scaled_generate
    obsnoise_obj._tvb_gfun_wrapped = True


def _broadcast_nsig_for_override(
    nsig_raw: Any,
    n_svar: int,
    n_nodes: int,
    n_modes: int,
) -> np.ndarray:
    """Broadcast ``noise.nsig`` to ``(n_svar, n_nodes, n_modes)`` float64 for targeted overrides."""
    target_shape = (int(n_svar), int(n_nodes), int(n_modes))
    arr = np.asarray(nsig_raw, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 1:
        return np.full(target_shape, float(arr.ravel()[0]), dtype=np.float64)
    if arr.shape == target_shape:
        return arr.copy()
    if arr.ndim == 1:
        if arr.size == n_svar:
            return np.broadcast_to(arr[:, None, None], target_shape).copy()
        if arr.size == n_nodes:
            return np.broadcast_to(arr[None, :, None], target_shape).copy()
    if arr.ndim == 2:
        if arr.shape == (n_svar, 1):
            return np.broadcast_to(arr[:, :, None], target_shape).copy()
        if arr.shape == (n_svar, n_nodes):
            return np.broadcast_to(arr[:, :, None], target_shape).copy()
        if arr.shape == (1, n_nodes):
            return np.broadcast_to(arr[:, :, None], target_shape).copy()
    return np.broadcast_to(arr, target_shape).copy()


def _apply_classic_overrides(sim: Any, param_names: Sequence[str], vals: np.ndarray) -> bool:
    from tvb.simulator.backend.mosaic_common import _NAMED_PARAM_ALIASES

    model = sim.model
    cfun = sim.coupling
    n_nodes = int(sim.connectivity.number_of_regions)

    noise_obj = getattr(sim.integrator, "noise", None)
    cur_nsig = (
        np.asarray(noise_obj.nsig, dtype=np.float64).copy()
        if noise_obj is not None
        else None
    )
    noise_scale_mult = 1.0
    noise_dirty = False

    mons = list(getattr(sim, "monitors", None) or ())
    mon_reg = None
    base_obs_nsig: Dict[int, np.ndarray] = {}
    obs_scale_mult: Dict[int, float] = {}

    stim = getattr(sim, "stimulus", None)
    base_stim_weight = (
        np.asarray(stim.weight, dtype=np.float64).copy()
        if (stim is not None and getattr(stim, "weight", None) is not None)
        else None
    )
    stim_scale_mult = 1.0
    stim_dirty = False

    for pname, val in zip(param_names, vals):
        key = str(pname)
        if "." not in key and key in _NAMED_PARAM_ALIASES:
            alias_attr = _NAMED_PARAM_ALIASES[key]["attr"]
            key = "coupling.scale" if alias_attr == "scale" else f"coupling.{alias_attr}"
        parts = key.split(".")
        base_and_idx = parts[-1]
        fval = float(val)

        if key in ("noise_scale", "classic.noise_scale"):
            if cur_nsig is None:
                raise ValueError(f"Parameter {key!r} requires a stochastic integrator with noise.")
            noise_scale_mult *= fval
            noise_dirty = True
            continue

        if "[" in base_and_idx and base_and_idx.endswith("]"):
            bname, idx_str = base_and_idx[:-1].split("[", 1)
            nidx = int(idx_str)
            if nidx < 0:
                raise ValueError(
                    f"Negative node index {nidx} is not supported in parameter {key!r}."
                )
        else:
            bname, nidx = base_and_idx, -1

        if key == "nsig" or (len(parts) >= 2 and parts[-2] == "nsig") or bname == "nsig":
            if cur_nsig is None:
                raise ValueError(f"Parameter {key!r} requires a stochastic integrator with noise.")
            sv_names = list(getattr(model, "state_variables", ()) or ())
            is_svar = len(parts) >= 2 and parts[-2] == "nsig" and bname in sv_names
            if is_svar or nidx >= 0:
                n_svar = max(1, len(sv_names))
                n_modes = int(getattr(model, "number_of_modes", 1))
                cur_nsig = _broadcast_nsig_for_override(cur_nsig, n_svar, n_nodes, n_modes)
                if is_svar:
                    sv_idx = sv_names.index(bname)
                    if nidx < 0:
                        cur_nsig[sv_idx, :, :] = fval
                    else:
                        cur_nsig[sv_idx, nidx, :] = fval
                else:
                    cur_nsig[:, nidx, :] = fval
            elif cur_nsig.ndim == 0:
                cur_nsig = np.asarray(fval, dtype=np.float64)
            else:
                cur_nsig[...] = fval
            noise_dirty = True
            continue

        if len(parts) >= 2 and parts[-1] == "obsnoise_scale":
            from tvb.simulator.backend.mosaic_common import _build_monitor_registry, _lookup_monitor_entry

            if mon_reg is None:
                mon_reg = _build_monitor_registry(monitors=mons)
            mon_key = key.rsplit(".", 1)[0]
            mentry = _lookup_monitor_entry(mon_reg, mon_key)
            if mentry is None:
                raise ValueError(f"Unknown monitor {mon_key!r} in {key!r}.")
            mi = int(mentry["index"])
            mon_obj = mons[mi]
            if getattr(mon_obj, "obsnoise", None) is None:
                raise ValueError(f"Monitor {mon_key!r} has no obsnoise configured.")
            if mi not in base_obs_nsig:
                base_obs_nsig[mi] = np.asarray(mon_obj.obsnoise.nsig, dtype=np.float64).copy()
            obs_scale_mult[mi] = obs_scale_mult.get(mi, 1.0) * fval
            continue

        if key in ("stim.scale", "stimulus.scale", "classic.stim.scale", "classic.stim.0.scale"):
            if stim is None:
                raise ValueError(f"Simulator has no stimulus configured for {key!r}.")
            stim_scale_mult *= fval
            stim_dirty = True
            continue

        if key in ("cv", "conduction_speed", "connectivity.cv", "coupling.cv", "classic.cv"):
            conn = getattr(sim, "connectivity", None)
            tlen = getattr(conn, "tract_lengths", None) if conn is not None else None
            if tlen is None or not np.any(np.asarray(tlen) != 0):
                raise ValueError(f"Parameter {key!r} requires non-zero connectivity.tract_lengths.")
            max_len = float(np.max(np.abs(np.asarray(tlen, dtype=np.float64))))
            dt_val = float(getattr(getattr(sim, "integrator", None), "dt", 1.0))
            if (
                not np.isfinite(fval)
                or fval <= 0.0
                or (max_len / max(dt_val * fval, 1e-30)) > float(1 << 20)
            ):
                return False
            conn.speed = np.array([fval], dtype=np.float64)
            sim.conduction_speed = float(fval)
            continue

        if key in ("coupling.scale", "connectivity.scale"):
            if getattr(sim, "connectivity", None) is None:
                raise ValueError(f"Simulator has no connectivity for {key!r}.")
            if hasattr(sim.connectivity, "weights") and sim.connectivity.weights is not None:
                sim.connectivity.weights = np.asarray(sim.connectivity.weights, dtype=np.float64) * fval
            continue

        target_obj = None
        if parts[0] in ("coupling", "connectivity") or (
            len(parts) >= 2 and parts[0] == "classic" and parts[1] == "coupling"
        ):
            target_obj = cfun
        elif len(parts) == 2 and parts[0] in ("model", "classic") and hasattr(model, bname):
            target_obj = model
        elif hasattr(model, bname):
            target_obj = model
        elif cfun is not None and hasattr(cfun, bname):
            target_obj = cfun
        else:
            raise ValueError(f"Unknown classic simulator parameter {pname!r}.")

        arr = np.asarray(getattr(target_obj, bname), dtype=np.float64).copy()
        if nidx >= 0:
            if arr.ndim == 0 or arr.size == 1:
                if nidx >= n_nodes:
                    raise IndexError(
                        f"Node index {nidx} out of bounds for {pname!r} (n_nodes={n_nodes})."
                    )
                fill = float(arr.reshape(-1)[0])
                arr = np.full((n_nodes, 1), fill, dtype=np.float64)
                arr[nidx, 0] = fval
                setattr(target_obj, bname, arr)
            elif arr.shape[0] == n_nodes:
                if nidx >= n_nodes:
                    raise IndexError(
                        f"Node index {nidx} out of bounds for {pname!r} (n_nodes={n_nodes})."
                    )
                arr[nidx] = fval
                setattr(target_obj, bname, arr)
            else:
                flat = arr.reshape(-1)
                if nidx >= flat.size:
                    raise IndexError(
                        f"Node index {nidx} out of bounds for {pname!r} (size={flat.size})."
                    )
                flat[nidx] = fval
                setattr(target_obj, bname, flat.reshape(arr.shape))
        elif arr.ndim == 0 or arr.size == 1:
            setattr(target_obj, bname, np.asarray([fval], dtype=np.float64))
        else:
            if arr.shape[0] == n_nodes or arr.ndim >= 1:
                arr[...] = fval
                setattr(target_obj, bname, arr)

    if noise_dirty and noise_obj is not None and cur_nsig is not None:
        noise_obj.nsig = cur_nsig * (noise_scale_mult ** 2)

    for mi, mult in obs_scale_mult.items():
        mons[mi].obsnoise.nsig = base_obs_nsig[mi] * (mult ** 2)
        _attach_obsnoise_gfun_scaling(mons[mi].obsnoise)

    if stim_dirty and stim is not None:
        if base_stim_weight is not None:
            stim.weight = base_stim_weight * stim_scale_mult
        elif hasattr(stim, "projection_scale"):
            stim.projection_scale = float(stim.projection_scale) * stim_scale_mult
        elif hasattr(stim, "scale"):
            stim.scale = float(stim.scale) * stim_scale_mult
        elif (
            hasattr(stim, "temporal")
            and getattr(stim.temporal, "parameters", None) is not None
            and "amp" in stim.temporal.parameters
        ):
            stim.temporal.parameters["amp"] = float(stim.temporal.parameters["amp"]) * stim_scale_mult
    return True


def _apply_mosaic_overrides(
    net: Any,
    param_names: Sequence[str],
    vals: np.ndarray,
    monitors: Any = None,
) -> bool:
    from tvb.simulator.backend.mosaic_common import (
        _CFUN_PARAM_ATTRS,
        _build_projection_registry,
        _lookup_projection_entry,
        _parse_indexed_param_name,
        _resolve_named_params,
    )

    mapping = {str(k): [float(v)] for k, v in zip(param_names, vals)}
    specs, _ = _resolve_named_params(net, mapping, monitors=monitors)
    sn_by_name = {sn.name: sn for sn in net.subnets}
    proj_reg = _build_projection_registry(net)

    base_nsig: Dict[str, np.ndarray] = {}
    cur_nsig: Dict[str, np.ndarray] = {}
    nsig_scale_sq: Dict[str, Any] = {}
    dirty_noise: set = set()

    base_stim_scale: Dict[Tuple[str, int], float] = {}
    stim_mult: Dict[Tuple[str, int], float] = {}

    base_obs_nsig: Dict[int, np.ndarray] = {}
    obs_mult: Dict[int, float] = {}

    for spec, raw_val in zip(specs, vals):
        val = float(raw_val)
        stype = spec["type"]
        if stype == "model":
            sn = sn_by_name[spec["subnet"]]
            pname, node_idx = _parse_indexed_param_name(spec["param"])
            arr = np.asarray(getattr(sn.model, pname), dtype=np.float64).copy()
            if node_idx >= 0:
                if arr.ndim == 0 or arr.size == 1:
                    if node_idx >= sn.nnodes:
                        raise IndexError(
                            f"Node index {node_idx} out of bounds for "
                            f"{spec['subnet']}.{spec['param']} (nnodes={sn.nnodes})."
                        )
                    fill = float(arr.reshape(-1)[0])
                    arr = np.full((sn.nnodes, 1), fill, dtype=np.float64)
                    arr[node_idx, 0] = val
                    setattr(sn.model, pname, arr)
                elif arr.shape[0] == sn.nnodes:
                    if node_idx >= sn.nnodes:
                        raise IndexError(
                            f"Node index {node_idx} out of bounds for "
                            f"{spec['subnet']}.{spec['param']} (nnodes={sn.nnodes})."
                        )
                    arr[node_idx] = val
                    setattr(sn.model, pname, arr)
                else:
                    flat = arr.reshape(-1)
                    if node_idx >= flat.size:
                        raise IndexError(
                            f"Node index {node_idx} out of bounds for "
                            f"{spec['subnet']}.{spec['param']} (size={flat.size})."
                        )
                    flat[node_idx] = val
                    setattr(sn.model, pname, flat.reshape(arr.shape))
            elif arr.ndim == 0:
                setattr(sn.model, pname, np.asarray(val, dtype=np.float64))
            else:
                arr[...] = val
                setattr(sn.model, pname, arr)
        elif stype == "cfun":
            entry = _lookup_projection_entry(proj_reg, spec["projection"])
            proj = entry["proj"]
            cfun = proj.cfun
            cfun_cls = type(cfun).__name__
            pmap = _CFUN_PARAM_ATTRS[cfun_cls]
            pidx = int(spec["param_idx"])
            attr_name = next(aname for aname, idx in pmap if idx == pidx)
            arr = np.asarray(getattr(cfun, attr_name), dtype=np.float64).copy()
            if arr.ndim == 0:
                setattr(cfun, attr_name, np.asarray(val, dtype=np.float64))
            else:
                arr[...] = val
                setattr(cfun, attr_name, arr)
        elif stype == "proj_scale":
            entry = _lookup_projection_entry(proj_reg, spec["projection"])
            entry["proj"].scale = val
        elif stype == "proj_cv":
            if not np.isfinite(val) or val <= 0.0:
                return False
            proj_names_cv = spec.get("projections") or [spec["projection"]]
            for pnm_cv in proj_names_cv:
                proj_cv = _lookup_projection_entry(proj_reg, pnm_cv)["proj"]
                l_mat = getattr(proj_cv, "lengths", None)
                max_l = (
                    float(np.max(np.abs(l_mat.data)))
                    if (l_mat is not None and getattr(l_mat, "nnz", 0) > 0)
                    else 0.0
                )
                dt_p = float(getattr(proj_cv, "dt", 1.0))
                if max_l > 0.0 and (max_l / max(dt_p * val, 1e-30)) > float(1 << 20):
                    return False
            for pnm_cv in proj_names_cv:
                entry = _lookup_projection_entry(proj_reg, pnm_cv)
                entry["proj"].reset(cv=val)
        elif stype in ("nsig", "noise_scale"):
            sname = spec["subnet"]
            sn = sn_by_name[sname]
            if sname not in cur_nsig:
                base_nsig[sname] = np.asarray(sn.scheme.noise.nsig, dtype=np.float64).copy()
                cur_nsig[sname] = base_nsig[sname].copy()
                nsig_scale_sq[sname] = np.ones_like(cur_nsig[sname], dtype=np.float64)
            node_idx = spec.get("node_idx", -1)
            svar = spec.get("svar")
            if svar is not None or node_idx >= 0:
                sv_names = list(getattr(sn.model, "state_variables", ()) or ())
                n_svar = max(1, len(sv_names))
                n_nodes_sn = int(sn.nnodes)
                n_modes_sn = int(getattr(sn.model, "number_of_modes", 1))
                cur_nsig[sname] = _broadcast_nsig_for_override(
                    cur_nsig[sname], n_svar, n_nodes_sn, n_modes_sn
                )
                nsig_scale_sq[sname] = _broadcast_nsig_for_override(
                    nsig_scale_sq[sname], n_svar, n_nodes_sn, n_modes_sn
                )
            if stype == "nsig":
                arr = cur_nsig[sname]
                if svar is not None:
                    sv_idx = list(sn.model.state_variables).index(svar)
                    if node_idx >= 0:
                        arr[sv_idx, node_idx, :] = val
                    else:
                        arr[sv_idx, :, :] = val
                elif node_idx >= 0:
                    arr[:, node_idx, :] = val
                else:
                    arr[...] = val
            else:
                sq_arr = nsig_scale_sq[sname]
                sq = val ** 2
                if svar is not None:
                    sv_idx = list(sn.model.state_variables).index(svar)
                    if node_idx >= 0:
                        sq_arr[sv_idx, node_idx, :] *= sq
                    else:
                        sq_arr[sv_idx, :, :] *= sq
                elif node_idx >= 0:
                    sq_arr[:, node_idx, :] *= sq
                else:
                    sq_arr[...] *= sq
            dirty_noise.add(sname)
        elif stype == "stim_scale":
            sname = spec["subnet"]
            sidx = int(spec["stim_idx"])
            sn = sn_by_name[sname]
            stim = sn.stimuli[sidx]
            key_s = (sname, sidx)
            if key_s not in base_stim_scale:
                if hasattr(stim, "projection_scale"):
                    base_stim_scale[key_s] = float(stim.projection_scale)
                elif hasattr(stim, "scale"):
                    base_stim_scale[key_s] = float(stim.scale)
                else:
                    base_stim_scale[key_s] = 1.0
            stim_mult[key_s] = stim_mult.get(key_s, 1.0) * val
        elif stype == "obsnoise_scale":
            mi = int(spec.get("monitor_idx", 0))
            mon = (monitors or ())[mi]
            if hasattr(mon, "obsnoise") and mon.obsnoise is not None:
                if mi not in base_obs_nsig:
                    base_obs_nsig[mi] = np.asarray(mon.obsnoise.nsig, dtype=np.float64).copy()
                obs_mult[mi] = obs_mult.get(mi, 1.0) * val
        else:
            raise ValueError(f"Unsupported Mosaic override spec type {stype!r}.")

    for sname in dirty_noise:
        sn_by_name[sname].scheme.noise.nsig = cur_nsig[sname] * nsig_scale_sq[sname]

    for (sname, sidx), mult in stim_mult.items():
        stim = sn_by_name[sname].stimuli[sidx]
        scaled = base_stim_scale[(sname, sidx)] * mult
        if hasattr(stim, "projection_scale"):
            stim.projection_scale = float(scaled)
        elif hasattr(stim, "scale"):
            stim.scale = float(scaled)
        elif hasattr(stim, "weight"):
            stim.weight = np.asarray(scaled, dtype=np.float64)

    for mi, mult in obs_mult.items():
        obs = (monitors or ())[mi].obsnoise
        obs.nsig = base_obs_nsig[mi] * (mult ** 2)
        _attach_obsnoise_gfun_scaling(obs)
    return True


def _extract_python_traces(
    sim_out: Any,
    n_monitors: int,
    monitors: Sequence[Any],
    state_abs_bound: float,
) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], bool]:
    traces_per_mon: List[np.ndarray] = []
    times_per_mon: List[Optional[np.ndarray]] = []
    valid = True
    if not isinstance(sim_out, (list, tuple)):
        sim_out = [sim_out]
    for mi in range(n_monitors):
        entry = sim_out[mi]
        t_arr = None
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            t_raw, data = entry
            if t_raw is not None:
                t_arr = np.asarray(t_raw, dtype=np.float64).ravel()
        else:
            data = entry
        arr = np.asarray(data, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            valid = False
        if state_abs_bound > 0.0 and np.any(np.abs(arr) > state_abs_bound):
            valid = False
        # Classic Simulator returns (T, n_voi, n_space, n_modes); ensure 4D.
        if arr.ndim == 3:
            arr = arr[:, :, :, None]
        elif arr.ndim == 2:
            arr = arr[:, None, :, None]
        elif arr.ndim == 1:
            arr = arr[:, None, None, None]
        traces_per_mon.append(arr)
        times_per_mon.append(t_arr)
    _ = monitors
    return traces_per_mon, times_per_mon, valid


def _sample_prior_predictive_python(
    simulator_or_net: Any,
    prior: Any,
    param_names: List[str],
    feature_pipeline: FeaturePipeline,
    n_sims: int,
    chunk_size: int,
    seed: int,
    noise_seed: int,
    discard_invalid: bool,
    state_abs_bound: float,
    progress_cb: Optional[Callable[[int, int], Any]],
    chunk_cb: Optional[Callable[[int, np.ndarray, np.ndarray, np.ndarray], Any]],
    n_steps: Optional[int],
    simulation_length: Optional[float],
    monitors: Any,
    nan_fill_value: Optional[float] = None,
) -> SimulationBank:
    from tvb.simulator.mosaic.network import NetworkSet
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    n_sims = int(n_sims)
    eff_chunk = int(chunk_size) if int(chunk_size) > 0 else min(n_sims, 64)
    eff_chunk = max(1, eff_chunk)
    eff_fill = (
        float(nan_fill_value)
        if nan_fill_value is not None
        else getattr(feature_pipeline, "nan_fill_value", None)
    )

    rng = np.random.default_rng(int(seed))
    theta_all = np.asarray(prior.sample(n_sims, rng=rng), dtype=np.float64)
    sim_vals_all = np.asarray(prior.apply_transform(theta_all), dtype=np.float64)

    is_callable = callable(simulator_or_net) and not isinstance(
        simulator_or_net, (NetworkSet, MosaicSimulator, ClassicSimulator)
    )

    sim_gid = str(getattr(simulator_or_net, "gid", "")) if not is_callable else ""
    fs_hint = feature_pipeline.fs
    mon_names = ["Raw"]
    mon_reg: list = []
    fs_by_idx: Dict[int, float] = {}
    fs_map: Dict[Any, float] = {}
    base_net: Any = None
    dt0: float = 1.0
    eff_steps: int = 1
    eff_mons: Optional[List[Any]] = None

    if not is_callable:
        from tvb.simulator.backend.mosaic_common import _build_monitor_registry, _validate_multi_dt
        from tvb.simulator.mosaic.recorder import Recorder

        def _unwrap_mons(mons_raw):
            out = []
            for m_obj in mons_raw or ():
                out.append(m_obj.monitor if isinstance(m_obj, Recorder) else m_obj)
            return out

        if isinstance(simulator_or_net, NetworkSet):
            base_net = simulator_or_net
            dt0 = _validate_multi_dt(base_net)
            eff_len = (
                float(simulation_length)
                if simulation_length is not None
                else float((n_steps * dt0) if n_steps else 100.0)
            )
            eff_steps = int(n_steps) if n_steps is not None else int(math.ceil(eff_len / dt0))
            if monitors is not None:
                eff_mons = _unwrap_mons(monitors)
            else:
                sub_recs = [r for sn in base_net.subnets for r in (getattr(sn, "monitors", None) or ())]
                eff_mons = _unwrap_mons(sub_recs) if sub_recs else None
            if not eff_mons:
                from tvb.simulator import monitors as _tvb_monitors
                eff_mons = [_tvb_monitors.Raw()]
        elif isinstance(simulator_or_net, MosaicSimulator):
            base_net = simulator_or_net.nets
            dt0 = _validate_multi_dt(base_net)
            eff_len = (
                float(simulation_length)
                if simulation_length is not None
                else float(simulator_or_net.simulation_length)
            )
            eff_steps = int(n_steps) if n_steps is not None else int(math.ceil(eff_len / dt0))
            eff_mons = _unwrap_mons(monitors if monitors is not None else simulator_or_net.monitors)
            if not eff_mons:
                sub_recs = [r for sn in base_net.subnets for r in (getattr(sn, "monitors", None) or ())]
                eff_mons = _unwrap_mons(sub_recs) if sub_recs else None
            if not eff_mons:
                from tvb.simulator import monitors as _tvb_monitors
                eff_mons = [_tvb_monitors.Raw()]
        elif isinstance(simulator_or_net, ClassicSimulator):
            dt0 = float(simulator_or_net.integrator.dt)
            eff_len = (
                float(simulation_length)
                if simulation_length is not None
                else float(simulator_or_net.simulation_length)
            )
            eff_steps = int(n_steps) if n_steps is not None else int(math.ceil(eff_len / dt0))
            eff_mons = list(simulator_or_net.monitors or ())
        else:
            raise TypeError(
                f"Unsupported simulator_or_net type: {type(simulator_or_net).__name__}."
            )
        if eff_mons:
            mon_reg = _build_monitor_registry(
                monitors=list(eff_mons),
                network_set=(base_net if not isinstance(simulator_or_net, ClassicSimulator) else None),
            )
            mon_names = [e["canonical"] for e in mon_reg]
            for mi, m_obj in enumerate(eff_mons):
                per = float(getattr(m_obj, "period", dt0) or dt0)
                fs_m = (1000.0 / per) if per > 0.0 else (1000.0 / dt0 if dt0 > 0.0 else 1000.0)
                fs_by_idx[mi] = fs_m
                fs_map[mi] = fs_m
                if mi < len(mon_reg):
                    fs_map[mon_reg[mi]["canonical"]] = fs_m
                    for al in mon_reg[mi].get("aliases", ()):
                        fs_map[al] = fs_m
            if len(eff_mons) == 1:
                fs_map[None] = fs_by_idx[0]
            if hasattr(feature_pipeline, "_record_monitor_fs"):
                feature_pipeline._record_monitor_fs(fs_by_idx, monitor_registry=mon_reg)
        if fs_hint is None and fs_by_idx:
            fs_hint = fs_by_idx[0]

    if fs_hint is None:
        fs_hint = 1000.0

    valid_mask_all = np.zeros(n_sims, dtype=bool)
    theta_chunks: List[np.ndarray] = []
    feat_chunks: List[np.ndarray] = []
    out_feat_names: List[str] = []
    out_token_shape: Optional[Tuple[int, int]] = None
    known_feat_shape: Optional[Tuple[int, ...]] = None
    pending_deferred: List[Tuple[int, np.ndarray, np.ndarray, int]] = []

    def _flush_pending(ref_shape: Tuple[int, ...]) -> None:
        if not pending_deferred:
            return
        for p_idx, p_th, p_val, p_m in pending_deferred:
            p_feat = np.zeros((p_m,) + ref_shape, dtype=np.float32)
            if chunk_cb is not None:
                p_feat_cb = p_feat.reshape(p_m, -1) if p_feat.ndim == 3 else p_feat
                chunk_cb(
                    p_idx,
                    np.ascontiguousarray(p_th, dtype=np.float32),
                    np.ascontiguousarray(p_feat_cb, dtype=np.float32),
                    p_val.astype(np.uint8),
                )
            if discard_invalid:
                if np.any(p_val):
                    theta_chunks.append(p_th[p_val].astype(np.float32))
                    feat_chunks.append(p_feat[p_val].astype(np.float32))
            else:
                theta_chunks.append(p_th.astype(np.float32))
                feat_chunks.append(p_feat.astype(np.float32))
        pending_deferred.clear()

    def _compute_all_invalid_fallback_shape() -> Tuple[int, ...]:
        if is_callable or not eff_mons:
            return (0,)
        eff_len_ms = float(eff_steps * dt0)
        subnet_by_name = (
            {str(sn.name): sn for sn in base_net.subnets}
            if (not isinstance(simulator_or_net, ClassicSimulator) and base_net is not None)
            else {}
        )
        dummy_traces: List[np.ndarray] = []
        dummy_times: List[np.ndarray] = []
        for mi, m_obj in enumerate(eff_mons):
            per = float(getattr(m_obj, "period", dt0) or dt0)
            step_ms = per if per > 0.0 else (dt0 if dt0 > 0.0 else 1.0)
            n_t_m = max(1, int(eff_len_ms / step_ms)) if step_ms > 0.0 else max(1, eff_steps)
            t_m = (np.arange(n_t_m, dtype=np.float64) + 1.0) * step_ms
            voi_attr = getattr(m_obj, "voi", None)
            n_voi_m = max(
                1,
                int(
                    getattr(m_obj, "n_voi", 0)
                    or (len(voi_attr) if voi_attr is not None else 0)
                    or 1
                ),
            )
            gain_arr = getattr(m_obj, "_gain", None)
            if gain_arr is None:
                gain_arr = getattr(m_obj, "gain", None)
            if gain_arr is not None:
                n_sp_m = max(1, int(np.asarray(gain_arr).shape[0]))
            elif type(m_obj).__name__ == "GlobalAverage":
                n_sp_m = 1
            elif isinstance(simulator_or_net, ClassicSimulator):
                n_sp_m = max(1, int(simulator_or_net.connectivity.number_of_regions))
            else:
                sn_name = mon_reg[mi].get("subnet_name") if mi < len(mon_reg) else None
                if sn_name and sn_name in subnet_by_name:
                    n_sp_m = max(1, int(subnet_by_name[sn_name].nnodes))
                else:
                    n_sp_m = max(1, sum(int(sn.nnodes) for sn in base_net.subnets))
            if isinstance(simulator_or_net, ClassicSimulator):
                n_m_m = max(1, int(simulator_or_net.model.number_of_modes))
            else:
                sn_name = mon_reg[mi].get("subnet_name") if mi < len(mon_reg) else None
                if sn_name and sn_name in subnet_by_name:
                    n_m_m = max(1, int(subnet_by_name[sn_name].model.number_of_modes))
                else:
                    n_m_m = max(1, max(int(sn.model.number_of_modes) for sn in base_net.subnets))
            dummy_traces.append(
                np.full((1, n_t_m, n_voi_m, n_sp_m, n_m_m), np.nan, dtype=np.float32)
            )
            dummy_times.append(t_m)
        eff_fs_dum = (
            feature_pipeline.fs
            if feature_pipeline.fs is not None
            else (fs_map if fs_map else fs_hint)
        )
        try:
            if len(dummy_traces) == 1 and not mon_reg:
                fs_single = (
                    eff_fs_dum[0]
                    if isinstance(eff_fs_dum, Mapping) and 0 in eff_fs_dum
                    else eff_fs_dum
                )
                f_dum = feature_pipeline.transform(
                    dummy_traces[0], fs=fs_single, times_ms=dummy_times[0]
                )
            else:
                d_trace_map: Dict[Any, np.ndarray] = {}
                d_times_map: Dict[Any, np.ndarray] = {}
                for mi, tr_5d in enumerate(dummy_traces):
                    t_mi = dummy_times[mi]
                    d_trace_map[mi] = tr_5d
                    d_times_map[mi] = t_mi
                    if mi < len(mon_reg):
                        canon = mon_reg[mi]["canonical"]
                        d_trace_map[canon] = tr_5d
                        d_times_map[canon] = t_mi
                        for al in mon_reg[mi].get("aliases", ()):
                            d_trace_map[al] = tr_5d
                            d_times_map[al] = t_mi
                if len(dummy_traces) == 1:
                    d_trace_map[None] = dummy_traces[0]
                    d_times_map[None] = dummy_times[0]
                f_dum = feature_pipeline.transform(
                    d_trace_map,
                    fs=eff_fs_dum,
                    times_ms=(d_times_map if d_times_map else None),
                )
            return tuple(f_dum[0].shape)
        except Exception:
            return (0,)

    done = 0
    chunk_idx = 0
    for start in range(0, n_sims, eff_chunk):
        end = min(n_sims, start + eff_chunk)
        m = end - start
        th_c = theta_all[start:end]
        sv_c = sim_vals_all[start:end]
        val_c = np.ones(m, dtype=bool)

        if is_callable:
            raw_res = []
            for i in range(m):
                out_i = simulator_or_net(sv_c[i], seed=int(noise_seed) + start + i)
                out_arr = np.asarray(out_i, dtype=np.float64)
                if not np.all(np.isfinite(out_arr)):
                    val_c[i] = False
                if state_abs_bound > 0.0 and np.any(np.abs(out_arr) > state_abs_bound):
                    val_c[i] = False
                raw_res.append(out_arr)
            # Detect whether callable returned raw traces (>= 2D time series) or precomputed features (1D vector).
            if raw_res[0].ndim == 1 and feature_pipeline.has_only_callables() is False and raw_res[0].shape[0] > 16:
                tr_stack = np.stack([r[:, None, None, None] for r in raw_res], axis=0)
                feat_c = feature_pipeline.transform(
                    tr_stack,
                    fs=feature_pipeline.fs if feature_pipeline.fs is not None else fs_hint,
                    nan_fill_value=eff_fill,
                )
            elif raw_res[0].ndim >= 2:
                feat_c = feature_pipeline.transform(
                    np.stack(raw_res, axis=0),
                    fs=feature_pipeline.fs if feature_pipeline.fs is not None else fs_hint,
                    nan_fill_value=eff_fill,
                )
            else:
                feat_c = np.vstack([r.ravel() for r in raw_res]).astype(np.float32)
                if eff_fill is not None:
                    for i in range(m):
                        if val_c[i]:
                            feat_c[i] = np.where(np.isfinite(feat_c[i]), feat_c[i], np.float32(eff_fill))
            for i in range(m):
                if not np.all(np.isfinite(feat_c[i])):
                    val_c[i] = False
                elif state_abs_bound > 0.0 and np.any(np.abs(feat_c[i]) > state_abs_bound):
                    val_c[i] = False
        else:
            per_sim_feats: List[Optional[np.ndarray]] = []
            for i in range(m):
                sim_i_seed = int(noise_seed) + start + i
                override_ok = True
                if isinstance(simulator_or_net, ClassicSimulator):
                    sim_c = copy.deepcopy(simulator_or_net)
                    override_ok = _apply_classic_overrides(sim_c, param_names, sv_c[i])
                    if not override_ok:
                        val_c[i] = False
                        per_sim_feats.append(None)
                        continue
                    if hasattr(sim_c.integrator, "noise") and sim_c.integrator.noise is not None:
                        sim_c.integrator.noise.random_stream = np.random.RandomState(sim_i_seed)
                    sim_c.simulation_length = float(eff_steps * dt0)
                    sim_c.configure()
                    sim_out = sim_c.run(simulation_length=float(eff_steps * dt0))
                    active_mons = sim_c.monitors
                    traces_list, times_list, is_ok = _extract_python_traces(
                        sim_out, len(active_mons), active_mons, state_abs_bound
                    )
                else:
                    net_c = copy.deepcopy(base_net)
                    mons_c = []
                    for m_obj in (eff_mons or ()):
                        m_copy = copy.deepcopy(m_obj)
                        if getattr(m_obj, "_gain", None) is not None:
                            m_copy.gain = np.asarray(m_obj._gain).copy()
                            m_copy._gain_is_explicit = bool(getattr(m_obj, "_gain_is_explicit", True))
                        mons_c.append(m_copy)
                    override_ok = _apply_mosaic_overrides(net_c, param_names, sv_c[i], monitors=mons_c)
                    if not override_ok:
                        val_c[i] = False
                        per_sim_feats.append(None)
                        continue
                    for sn_c in net_c.subnets:
                        if getattr(sn_c, "monitors", None):
                            sn_c.monitors = []
                    msim = MosaicSimulator(
                        nets=net_c,
                        monitors=mons_c,
                        simulation_length=float(eff_steps * dt0),
                        backend="python",
                    )
                    msim.configure()
                    zero_init = [
                        np.zeros(
                            (sn_c.model.nvar, sn_c.nnodes, sn_c.model.number_of_modes),
                            dtype=np.float32,
                        )
                        for sn_c in net_c.subnets
                    ]
                    sim_out = msim.run(
                        initial_conditions=zero_init,
                        random_state=sim_i_seed,
                    )
                    active_mons = msim.monitors
                    traces_list, times_list, is_ok = _extract_python_traces(
                        sim_out, len(active_mons), active_mons, state_abs_bound
                    )

                sim_fs_map: Dict[Any, float] = dict(fs_map)
                for mi, m_obj in enumerate(active_mons):
                    per = float(getattr(m_obj, "period", dt0) or dt0)
                    fs_m = (1000.0 / per) if per > 0.0 else (1000.0 / dt0 if dt0 > 0.0 else 1000.0)
                    sim_fs_map[mi] = fs_m
                    if mi < len(mon_reg):
                        sim_fs_map[mon_reg[mi]["canonical"]] = fs_m
                        for al in mon_reg[mi].get("aliases", ()):
                            sim_fs_map[al] = fs_m
                if len(active_mons) == 1 and 0 in sim_fs_map:
                    sim_fs_map[None] = sim_fs_map[0]

                eff_fs_call = (
                    feature_pipeline.fs
                    if feature_pipeline.fs is not None
                    else (sim_fs_map if sim_fs_map else fs_hint)
                )

                val_c[i] = is_ok
                if len(traces_list) == 1 and not mon_reg:
                    fs_single = (
                        eff_fs_call[0]
                        if isinstance(eff_fs_call, Mapping) and 0 in eff_fs_call
                        else eff_fs_call
                    )
                    f_i = feature_pipeline.transform(
                        traces_list[0][None, ...],
                        fs=fs_single,
                        times_ms=times_list[0],
                        nan_fill_value=(eff_fill if is_ok else None),
                    )
                else:
                    trace_map: Dict[Any, np.ndarray] = {}
                    times_map: Dict[Any, np.ndarray] = {}
                    for mi, tr_arr in enumerate(traces_list):
                        tr_5d = tr_arr[None, ...]
                        t_mi = times_list[mi]
                        trace_map[mi] = tr_5d
                        if t_mi is not None:
                            times_map[mi] = t_mi
                        if mi < len(mon_reg):
                            canon = mon_reg[mi]["canonical"]
                            trace_map[canon] = tr_5d
                            if t_mi is not None:
                                times_map[canon] = t_mi
                            for al in mon_reg[mi].get("aliases", ()):
                                trace_map[al] = tr_5d
                                if t_mi is not None:
                                    times_map[al] = t_mi
                    if len(traces_list) == 1:
                        trace_map[None] = traces_list[0][None, ...]
                        if times_list[0] is not None:
                            times_map[None] = times_list[0]
                    f_i = feature_pipeline.transform(
                        trace_map,
                        fs=eff_fs_call,
                        times_ms=(times_map if times_map else None),
                        nan_fill_value=(eff_fill if is_ok else None),
                    )
                if not np.all(np.isfinite(f_i)):
                    val_c[i] = False
                elif state_abs_bound > 0.0 and np.any(np.abs(f_i) > state_abs_bound):
                    val_c[i] = False
                per_sim_feats.append(f_i[0])
                known_feat_shape = f_i[0].shape

            if known_feat_shape is None:
                # Defer all-invalid chunks until a later chunk discovers the true
                # feature shape instead of guessing from an un-decimated dummy trace.
                valid_mask_all[start:end] = val_c
                pending_deferred.append((chunk_idx, th_c, val_c, m))
                done = end
                chunk_idx += 1
                if progress_cb is not None:
                    progress_cb(done, n_sims)
                continue

            filled_feats = [
                (arr if arr is not None else np.full(known_feat_shape, np.nan, dtype=np.float32))
                for arr in per_sim_feats
            ]
            feat_c = np.stack(filled_feats, axis=0).astype(np.float32)

        feat_c = np.where(np.isfinite(feat_c), feat_c, 0.0).astype(np.float32)
        if known_feat_shape is None:
            known_feat_shape = tuple(feat_c.shape[1:])
        if not out_feat_names:
            out_feat_names = list(feature_pipeline.last_feature_names or [])
            out_token_shape = feature_pipeline.last_token_shape
            if not out_feat_names:
                out_feat_names = [f"f_{j}" for j in range(int(np.prod(feat_c.shape[1:])))]
        if pending_deferred:
            _flush_pending(known_feat_shape)

        valid_mask_all[start:end] = val_c
        if chunk_cb is not None:
            feat_cb = feat_c.reshape(m, -1) if feat_c.ndim == 3 else feat_c
            chunk_cb(
                chunk_idx,
                np.ascontiguousarray(th_c, dtype=np.float32),
                np.ascontiguousarray(feat_cb, dtype=np.float32),
                val_c.astype(np.uint8),
            )

        if discard_invalid:
            if np.any(val_c):
                theta_chunks.append(th_c[val_c].astype(np.float32))
                feat_chunks.append(feat_c[val_c].astype(np.float32))
        else:
            theta_chunks.append(th_c.astype(np.float32))
            feat_chunks.append(feat_c.astype(np.float32))

        done = end
        chunk_idx += 1
        if progress_cb is not None:
            progress_cb(done, n_sims)

    if pending_deferred:
        fallback_shape = _compute_all_invalid_fallback_shape()
        known_feat_shape = fallback_shape
        if not out_feat_names:
            out_feat_names = list(feature_pipeline.last_feature_names or [])
            out_token_shape = feature_pipeline.last_token_shape
            if not out_feat_names:
                out_feat_names = [f"f_{j}" for j in range(int(np.prod(fallback_shape)))]
        _flush_pending(fallback_shape)

    n_valid = int(np.sum(valid_mask_all))
    if theta_chunks:
        theta_out = np.concatenate(theta_chunks, axis=0)
        feats_out = np.concatenate(feat_chunks, axis=0)
    else:
        theta_out = np.empty((0, len(param_names)), dtype=np.float32)
        feats_out = np.empty((0, len(out_feat_names)), dtype=np.float32)

    fcfg = feature_pipeline.to_dict()
    fcfg["monitor_names_resolved"] = mon_names
    if out_token_shape is not None:
        fcfg["token_shape"] = list(out_token_shape)

    return SimulationBank(
        theta=theta_out,
        features=feats_out,
        valid_mask=valid_mask_all,
        param_names=list(param_names),
        feature_names=out_feat_names,
        prior_spec=_prior_to_dict_safe(prior),
        feature_config=fcfg,
        n_sims=n_sims,
        n_valid=n_valid,
        seed=int(seed),
        simulator_gid=sim_gid,
    )


def sample_prior_predictive(
    simulator_or_net: Any,
    prior: Any,
    param_names: Optional[Sequence[str]] = None,
    feature_pipeline: Optional[FeaturePipeline] = None,
    n_sims: int = 1000,
    chunk_size: int = 0,
    seed: int = 42,
    noise_seed: int = 1337,
    n_threads: int = 0,
    discard_invalid: bool = True,
    state_abs_bound: float = 0.0,
    backend: str = "auto",
    progress_cb: Optional[Callable[[int, int], Any]] = None,
    chunk_cb: Optional[Callable[[int, np.ndarray, np.ndarray, np.ndarray], Any]] = None,
    *,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    monitors: Any = None,
    profile: Any = None,
    nan_fill_value: Optional[float] = None,
    device: Optional[str] = None,
) -> SimulationBank:
    """
    Generate a prior-predictive :class:`SimulationBank` from a prior and TVB simulator.

    ``SimulationBank.theta`` stores sampled parameters in **prior-support space**
    ``theta``, whereas the simulator receives ``prior.apply_transform(...)`` when
    non-identity parameter transforms (e.g. ``"exp"``, ``"softplus"``) are configured.

    When ``nan_fill_value`` (or ``feature_pipeline.nan_fill_value``) is not ``None``,
    non-finite extracted features on finite simulation traces are replaced with that value.

    Uses the C++17 chunked ``run_monte_carlo`` engine (online summary feature
    extraction with ``retain_traces=False``) when supported and falls back to
    bounded-chunk Python simulation otherwise.
    """
    eff_backend = _resolve_backend(backend)
    eff_device = None if device is None else (str(device).strip() or None)
    pnames = list(param_names) if param_names is not None else list(getattr(prior, "names", []))
    if len(pnames) != int(getattr(prior, "dim", len(pnames))):
        raise ValueError(
            f"param_names length ({len(pnames)}) does not match prior.dim ({prior.dim})."
        )
    fpipe = feature_pipeline if feature_pipeline is not None else FeaturePipeline(["mean", "std"])
    eff_fill = (
        float(nan_fill_value)
        if nan_fill_value is not None
        else getattr(fpipe, "nan_fill_value", None)
    )
    sim_gid = str(getattr(simulator_or_net, "gid", ""))

    use_cpp = eff_backend == "cpp" and not callable_only(simulator_or_net)
    if use_cpp:
        try:
            cpp = _get_cpp()
            compiled_net, ov_targets, mc_feats, sim_cfg = compile_simulator_for_mc(
                simulator_or_net,
                pnames,
                fpipe,
                n_steps=n_steps,
                simulation_length=simulation_length,
                monitors=monitors,
                profile=profile,
            )
            cpp_prior = prior.to_cpp()
            cfg = cpp.infer.MonteCarloConfig(
                n_sims=int(n_sims),
                chunk_size=int(chunk_size),
                n_threads=int(n_threads),
                n_steps=int(sim_cfg["n_steps"]),
                master_seed=int(seed),
                noise_seed=int(noise_seed),
                discard_invalid=bool(discard_invalid),
                state_abs_bound=float(state_abs_bound),
                initial_states=sim_cfg.get("initial_states"),
                device=eff_device,
            )
            if eff_fill is not None:
                cfg.replace_nan_features = True
                cfg.nan_fill_value = float(eff_fill)
            mc_res = cpp.infer.run_monte_carlo(
                compiled_net,
                sim_cfg["monitor_plan"],
                cpp_prior,
                ov_targets,
                mc_feats,
                cfg=cfg,
                progress_cb=progress_cb,
                chunk_cb=chunk_cb,
            )
            theta_arr = np.asarray(mc_res.theta, dtype=np.float32)
            feat_arr = np.asarray(mc_res.features, dtype=np.float32)
            tok_shape = tuple(int(x) for x in getattr(mc_res, "stft_token_shape", ()))
            fcfg = fpipe.to_dict()
            fcfg["monitor_names_resolved"] = sim_cfg.get("monitor_names", [])
            if len(tok_shape) == 2 and tok_shape[0] > 0 and tok_shape[1] > 0:
                fcfg["token_shape"] = list(tok_shape)
                if fpipe.is_stft_only() and feat_arr.ndim == 2 and feat_arr.shape[1] == tok_shape[0] * tok_shape[1]:
                    feat_arr = feat_arr.reshape(feat_arr.shape[0], tok_shape[0], tok_shape[1])

            return SimulationBank(
                theta=theta_arr,
                features=feat_arr,
                valid_mask=np.asarray(mc_res.valid_mask, dtype=bool),
                param_names=pnames,
                feature_names=[str(n) for n in mc_res.feature_names],
                prior_spec=_prior_to_dict_safe(prior),
                feature_config=fcfg,
                n_sims=int(mc_res.n_attempted),
                n_valid=int(mc_res.n_valid),
                seed=int(seed),
                simulator_gid=sim_gid or str(sim_cfg.get("simulator_gid", "")),
            )
        except (ImportError, NotImplementedError, TypeError):
            if str(backend).strip().lower() == "cpp":
                raise

    if eff_device is not None:
        dev_norm = eff_device.lower()
        if dev_norm not in ("auto", "cpu", "cpu-openmp"):
            raise ValueError(
                f"Requested device={eff_device!r} is only supported with the C++ backend; "
                f"cannot execute on Python/NumPy fallback (backend={backend!r})."
            )

    return _sample_prior_predictive_python(
        simulator_or_net=simulator_or_net,
        prior=prior,
        param_names=pnames,
        feature_pipeline=fpipe,
        n_sims=int(n_sims),
        chunk_size=int(chunk_size),
        seed=int(seed),
        noise_seed=int(noise_seed),
        discard_invalid=bool(discard_invalid),
        state_abs_bound=float(state_abs_bound),
        progress_cb=progress_cb,
        chunk_cb=chunk_cb,
        n_steps=n_steps,
        simulation_length=simulation_length,
        monitors=monitors,
        nan_fill_value=eff_fill,
    )


def callable_only(simulator_or_net: Any) -> bool:
    from tvb.simulator.mosaic.network import NetworkSet
    from tvb.simulator.mosaic.simulator import Simulator as MosaicSimulator
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    return callable(simulator_or_net) and not isinstance(
        simulator_or_net, (NetworkSet, MosaicSimulator, ClassicSimulator)
    )


def resolve_attn_token_shape_kwargs(
    estimator: str,
    feature_config: Optional[Dict[str, Any]],
    features_arr: Optional[np.ndarray],
    est_kwargs: Dict[str, Any],
) -> None:
    """Populate AttnMAF ``seq_len`` and ``token_dim`` when not already set."""
    if _normalize_estimator_kind(estimator) != "AttnMAF":
        return
    if any(k in est_kwargs for k in ("seq_len", "n_tokens", "token_dim")):
        return

    tok_shape = (feature_config or {}).get("token_shape")
    if isinstance(tok_shape, (list, tuple)) and len(tok_shape) == 2:
        try:
            sl, td = int(tok_shape[0]), int(tok_shape[1])
        except (TypeError, ValueError):
            sl, td = 0, 0
        if sl > 0 and td > 0:
            shape_ok = (
                features_arr is None
                or (features_arr.ndim == 3 and tuple(features_arr.shape[1:]) == (sl, td))
                or (features_arr.ndim == 2 and int(features_arr.shape[1]) == sl * td)
            )
            if shape_ok:
                est_kwargs["seq_len"] = sl
                est_kwargs["token_dim"] = td
                return

    if features_arr is not None and features_arr.ndim == 3:
        est_kwargs["seq_len"] = int(features_arr.shape[1])
        est_kwargs["token_dim"] = int(features_arr.shape[2])
    elif features_arr is not None and features_arr.ndim == 2:
        est_kwargs["seq_len"] = max(1, int(features_arr.shape[1]))
        est_kwargs["token_dim"] = 1


def sbi_train_online(
    simulator_or_net: Any,
    prior: Any,
    param_names: Optional[Sequence[str]] = None,
    feature_pipeline: Optional[FeaturePipeline] = None,
    n_sims: int = 1000,
    chunk_size: int = 0,
    estimator: str = "MAF",
    ensemble_size: int = 1,
    estimator_kwargs: Optional[Dict[str, Any]] = None,
    train_kwargs: Optional[Dict[str, Any]] = None,
    seed: int = 42,
    noise_seed: int = 1337,
    n_threads: int = 0,
    discard_invalid: bool = True,
    state_abs_bound: float = 0.0,
    backend: str = "auto",
    return_bank: bool = False,
    progress_cb: Optional[Callable[[int, int], Any]] = None,
    chunk_cb: Optional[Callable[[int, np.ndarray, np.ndarray, np.ndarray], Any]] = None,
    *,
    n_steps: Optional[int] = None,
    simulation_length: Optional[float] = None,
    monitors: Any = None,
    profile: Any = None,
    nan_fill_value: Optional[float] = None,
    device: Optional[str] = None,
) -> Union[AmortizedPosterior, Tuple[AmortizedPosterior, SimulationBank]]:
    """
    End-to-end online Simulation-Based Inference: generate chunked Monte Carlo
    simulations (without retaining raw traces), train an amortized NPE ensemble,
    and return an :class:`AmortizedPosterior` datatype (or ``(posterior, bank)``).
    """
    bank = sample_prior_predictive(
        simulator_or_net=simulator_or_net,
        prior=prior,
        param_names=param_names,
        feature_pipeline=feature_pipeline,
        n_sims=n_sims,
        chunk_size=chunk_size,
        seed=seed,
        noise_seed=noise_seed,
        n_threads=n_threads,
        discard_invalid=discard_invalid,
        state_abs_bound=state_abs_bound,
        backend=backend,
        progress_cb=progress_cb,
        chunk_cb=chunk_cb,
        n_steps=n_steps,
        simulation_length=simulation_length,
        monitors=monitors,
        profile=profile,
        nan_fill_value=nan_fill_value,
        device=device,
    )
    if bank.theta.shape[0] == 0:
        raise RuntimeError(
            "All Monte Carlo simulations were invalid; cannot fit AmortizedPosterior."
        )

    est_kw = dict(estimator_kwargs or {})
    resolve_attn_token_shape_kwargs(estimator, bank.feature_config, bank.features, est_kw)

    tr_kw = dict(train_kwargs or {})
    tr_kw.setdefault("seed", int(seed))
    tr_kw.setdefault("n_threads", int(n_threads))

    npe = NPE(
        estimator=estimator,
        ensemble_size=ensemble_size,
        estimator_kwargs=est_kw,
        backend=backend,
    )
    npe.fit(prior, bank.theta, bank.features, **tr_kw)

    dt = npe.to_datatype(
        param_names=bank.param_names,
        feature_names=bank.feature_names,
        feature_config=bank.feature_config,
        training_metadata={
            "simulator_gid": bank.simulator_gid,
            "n_sims": int(bank.n_sims),
            "n_valid": int(bank.n_valid),
            "seed": int(seed),
            "noise_seed": int(noise_seed),
        },
    )
    return (dt, bank) if return_bank else dt


def infer_posterior(
    posterior: Union[NPE, AmortizedPosterior],
    x_obs: np.ndarray,
    n_samples: int = 4000,
    seed: int = 0,
    attn_bias: Optional[np.ndarray] = None,
    compute_active_subspace: bool = True,
    simulator_gid: str = "",
    backend: str = "auto",
) -> PosteriorResult:
    """
    Draw posterior samples and compute summary statistics (MAP, mean, std,
    quantiles, active subspace) for an empirical observation ``x_obs``.

    Returned :attr:`PosteriorResult.samples` (and summary moments/quantiles)
    live in **prior-support space** ``theta``; map with ``prior.apply_transform``
    to recover physical simulator override values when non-identity transforms
    are configured.
    """
    inferred_gid = simulator_gid
    if isinstance(posterior, AmortizedPosterior):
        if not inferred_gid:
            inferred_gid = str((posterior.training_metadata or {}).get("simulator_gid", ""))
        pnames = list(posterior.param_names)
        npe = NPE.from_datatype(posterior, backend=backend)
    else:
        npe = posterior
        pnames = list(getattr(npe.prior, "names", []))

    samples = npe.sample(x_obs, n_samples=int(n_samples), seed=int(seed), attn_bias=attn_bias)
    if samples.ndim != 2:
        raise ValueError(
            f"infer_posterior expects a single observation x_obs producing 2D samples (S, D), got {samples.shape}."
        )
    lp = npe.log_prob(samples, x_obs, attn_bias=attn_bias)
    map_idx = int(np.argmax(lp))
    map_est = samples[map_idx]
    mean = np.mean(samples, axis=0)
    std = np.std(samples, axis=0, ddof=1 if samples.shape[0] > 1 else 0)
    q05, q50, q95 = np.quantile(samples, [0.05, 0.5, 0.95], axis=0)

    if compute_active_subspace:
        sub_s = samples[: min(samples.shape[0], 512)]
        evals, evecs = npe.active_subspace(
            x_obs, theta_samples=sub_s, attn_bias=attn_bias
        )
    else:
        evals = np.empty(0, dtype=np.float64)
        evecs = np.empty((0, 0), dtype=np.float64)

    return PosteriorResult(
        param_names=pnames,
        samples=np.asarray(samples, dtype=np.float64),
        log_prob=np.asarray(lp, dtype=np.float64),
        map_estimate=np.asarray(map_est, dtype=np.float64),
        posterior_mean=np.asarray(mean, dtype=np.float64),
        posterior_std=np.asarray(std, dtype=np.float64),
        posterior_q05=np.asarray(q05, dtype=np.float64),
        posterior_q50=np.asarray(q50, dtype=np.float64),
        posterior_q95=np.asarray(q95, dtype=np.float64),
        active_eigenvalues=np.asarray(evals, dtype=np.float64),
        active_eigenvectors=np.asarray(evecs, dtype=np.float64),
        x_obs=np.asarray(x_obs, dtype=np.float64),
        simulator_gid=str(inferred_gid),
    )
