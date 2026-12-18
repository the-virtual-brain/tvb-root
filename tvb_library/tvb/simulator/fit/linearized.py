# -*- coding: utf-8 -*-
"""Analytical fixed-point, Lyapunov FC, and delay-resolvent PSD warm-starts."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg as sp_linalg
from scipy import optimize as sp_optimize
from scipy import sparse as sp_sparse

from tvb.basic.repr_html import ReprHTMLMixin, VisualBlock, format_value
from ._ext import HAS_CPP, _cpp

_ir = _cpp.ir


def _dense_sq_matrix(mat: Optional[Any], n_nodes: int) -> Optional[np.ndarray]:
    if mat is None:
        return None
    if sp_sparse.issparse(mat):
        arr = np.asarray(mat.toarray(), dtype=np.float64)
    else:
        arr = np.ascontiguousarray(mat, dtype=np.float64)
    if arr.shape != (n_nodes, n_nodes):
        raise ValueError(f"Expected ({n_nodes}, {n_nodes}) matrix, got {arr.shape}")
    return arr


def _resolve_model_and_params(
    model_or_name: Union[str, Any],
    params: Optional[np.ndarray] = None,
    *,
    n_nodes: int = 1,
    param_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, Any, np.ndarray]:
    """Resolve a TVB model name or ``Model`` instance into ``(name, info, params_f64)``."""
    from ..backend.cpp.ir_adapters import _lookup_model_info, pack_model_params

    if isinstance(model_or_name, str):
        model_name = model_or_name
        info = _ir.find_model_by_name(model_name)
        if info is None:
            raise ValueError(f"Unknown model {model_name!r}")
        if params is None:
            raise ValueError(
                f"params must be supplied when model {model_name!r} is passed by name"
            )
        p_arr = np.ascontiguousarray(params, dtype=np.float64).copy()
    else:
        info = _lookup_model_info(model_or_name, allow_custom=False)
        model_name = str(info.name)
        if params is None:
            p_arr = np.ascontiguousarray(
                pack_model_params(
                    model_or_name, int(n_nodes), model_info=info, dtype=np.float64
                ),
                dtype=np.float64,
            ).copy()
        else:
            p_arr = np.ascontiguousarray(params, dtype=np.float64).copy()

    if param_overrides:
        pnames = list(info.parm_names)
        n_nodes_i = int(n_nodes)
        for k, v in param_overrides.items():
            if k not in pnames:
                raise ValueError(
                    f"Unknown parameter {k!r} for model {model_name!r}; available: {pnames}"
                )
            idx = pnames.index(k)
            val = np.asarray(v, dtype=np.float64).ravel()
            if not np.all(np.isfinite(val)):
                raise ValueError(f"Non-finite value in param_overrides[{k!r}]")
            if val.size not in (1, n_nodes_i):
                raise ValueError(
                    f"param_overrides[{k!r}] expected size 1 or n_nodes={n_nodes_i}, got {val.size}"
                )
            if p_arr.ndim == 1:
                if val.size == 1:
                    p_arr[idx] = float(val[0])
                else:
                    p_arr = np.broadcast_to(
                        p_arr[None, :], (n_nodes_i, p_arr.shape[0])
                    ).copy()
                    p_arr[:, idx] = val
            else:
                if p_arr.shape[0] != n_nodes_i:
                    raise ValueError(
                        f"2D params has {p_arr.shape[0]} rows, expected n_nodes={n_nodes_i}"
                    )
                p_arr[:, idx] = float(val[0]) if val.size == 1 else val
    return model_name, info, p_arr


def _model_rs_kwargs(
    model_or_name: Union[str, Any],
    model_name: str,
    p_arr: np.ndarray,
    n_modes: int,
) -> Dict[str, Any]:
    if isinstance(model_or_name, str) or model_name not in (
        "ReducedSetFitzHughNagumo",
        "ReducedSetHindmarshRose",
    ):
        return {}
    rs_nu = int(getattr(model_or_name, "nu", 1500))
    rs_nv = int(getattr(model_or_name, "nv", 1500))
    rs_corr = bool(getattr(model_or_name, "corrected_d_p", True))
    kwargs: Dict[str, Any] = {
        "rs_nu": rs_nu,
        "rs_nv": rs_nv,
        "rs_corrected_d_p": rs_corr,
    }
    if (
        rs_nu != 1500
        or rs_nv != 1500
        or (model_name == "ReducedSetHindmarshRose" and not rs_corr)
    ):
        p0 = p_arr if p_arr.ndim == 1 else p_arr[0]
        kwargs["derived"] = _ir.recompute_reduced_set_derived(
            model_name,
            np.ascontiguousarray(p0, dtype=np.float64),
            n_modes=int(n_modes),
            nu=rs_nu,
            nv=rs_nv,
            corrected_d_p=rs_corr,
            with_jac=False,
        )
    return kwargs


_LC_KIND_MAP: Dict[Any, str] = {
    "StateVar": "svar",
    "StateDiff": "diff",
    "LarterBreakspearQV": "lb_qv",
    "svar": "svar",
    "diff": "diff",
    "lb_qv": "lb_qv",
    0: "svar",
    1: "diff",
    2: "lb_qv",
}


def _lookup_ir_model_info(model_name: str) -> Optional[Any]:
    if not HAS_CPP or not model_name:
        return None
    finder = getattr(_ir, "find_model_by_name", None)
    return finder(model_name) if finder is not None else None


def _resolve_cvar_indices(
    cvar_idx: Optional[Union[int, Sequence[int]]],
    model_or_name: Union[str, Any],
    n_svar: int,
    n_cvar: int,
    info: Optional[Any] = None,
) -> List[int]:
    if cvar_idx is None:
        if not isinstance(model_or_name, str) and hasattr(model_or_name, "cvar"):
            out = [int(i) for i in np.atleast_1d(model_or_name.cvar).ravel()]
        else:
            mi = info
            if mi is None and isinstance(model_or_name, str):
                mi = _lookup_ir_model_info(model_or_name)
            cvar_meta = getattr(mi, "cvar_indices", None) if mi is not None else None
            if cvar_meta is not None and len(cvar_meta) > 0:
                out = [int(i) for i in cvar_meta]
            else:
                out = [0] if n_cvar > 0 else []
    elif isinstance(cvar_idx, (int, np.integer)):
        out = [int(cvar_idx)]
    elif isinstance(cvar_idx, (str, bytes)):
        raise TypeError(f"cvar_idx must be an int or sequence of ints, got {type(cvar_idx).__name__}")
    else:
        out = [int(i) for i in np.asarray(cvar_idx).ravel()]

    if n_cvar > 0 and len(out) == 0:
        raise ValueError("cvar_idx must contain at least one index when model n_cvar > 0")
    if len(out) > n_cvar:
        raise ValueError(
            f"cvar_idx length ({len(out)}) exceeds model n_cvar ({n_cvar})"
        )
    for idx in out:
        if idx < 0 or idx >= n_svar:
            raise ValueError(f"cvar_idx={idx} out of range [0, {n_svar})")
    return out


def _map_lc_source_kind(raw_kind: Any) -> str:
    key = raw_kind.name if hasattr(raw_kind, "name") else raw_kind
    mapped = _LC_KIND_MAP.get(key)
    if mapped is None and isinstance(raw_kind, str) and "." in raw_kind:
        mapped = _LC_KIND_MAP.get(raw_kind.rsplit(".", 1)[-1])
    if mapped is None:
        raise ValueError(f"Unsupported local coupling source kind {raw_kind!r}")
    return mapped


_KNOWN_MODEL_LC_SOURCES: Dict[str, Tuple[Tuple[str, int, int], ...]] = {
    "JansenRit": (("diff", 1, 2),),
    "ZetterbergJansen": (("svar", 10, -1),),
    "LarterBreakspear": (("lb_qv", 0, -1),),
    "WilsonCowan": (("svar", 0, -1), ("svar", 1, -1)),
    "ZerlautAdaptationFirstOrder": (("svar", 0, -1), ("svar", 1, -1)),
    "ZerlautAdaptationSecondOrder": (("svar", 0, -1), ("svar", 1, -1)),
    "EpileptorRestingState": (("svar", 0, -1), ("svar", 6, -1)),
}


def _unpack_info_lc_sources(
    raw_sources: Any, n_lc_channels: int
) -> List[Tuple[str, int, int]]:
    sources: List[Tuple[str, int, int]] = []
    for entry in list(raw_sources)[:n_lc_channels]:
        if isinstance(entry, tuple) and len(entry) == 3:
            raw_kind, sv_a, sv_b = entry
        else:
            raw_kind, sv_a, sv_b = entry.kind, entry.svar_a, entry.svar_b
        sources.append((_map_lc_source_kind(raw_kind), int(sv_a), int(sv_b)))
    return sources


def _resolve_local_coupling_sources(
    model_name: str,
    n_lc_channels: int,
    cvar_indices: Sequence[int],
    n_svar: int,
    info: Optional[Any] = None,
) -> List[Tuple[str, int, int]]:
    """Return local-coupling source specs ``(kind, svar_a, svar_b)`` matching TVB / C++ IR."""
    if n_lc_channels <= 0:
        return []
    mi = info if info is not None else _lookup_ir_model_info(model_name)
    raw_sources = getattr(mi, "local_coupling_sources", None) if mi is not None else None
    if raw_sources is not None and len(raw_sources) > 0:
        return _unpack_info_lc_sources(raw_sources, n_lc_channels)
    preset = _KNOWN_MODEL_LC_SOURCES.get(model_name)
    if preset is not None:
        return list(preset[:n_lc_channels])
    sources: List[Tuple[str, int, int]] = []
    for q in range(n_lc_channels):
        if q < len(cvar_indices):
            sv = cvar_indices[q]
        else:
            sv = q if q < n_svar else 0
        sources.append(("svar", int(sv), -1))
    return sources


def _larter_breakspear_qv_and_deriv(
    v: np.ndarray, info: Any, p_arr: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate LarterBreakspear local-coupling sigmoid ``QV(V)`` and ``dQV/dV``."""
    pnames = list(info.parm_names)
    p_view = p_arr if p_arr.ndim == 1 else p_arr.T
    vt = np.asarray(p_view[pnames.index("VT")], dtype=np.float64)
    d_v = np.asarray(p_view[pnames.index("d_V")], dtype=np.float64)
    qv_max = np.asarray(p_view[pnames.index("QV_max")], dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    d_v_nonzero = ~np.isclose(d_v, 0.0, atol=0.0, rtol=0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        arg = np.where(
            d_v_nonzero,
            (v_arr - vt) / d_v,
            np.where(v_arr == vt, 0.0, np.where(v_arr > vt, np.inf, -np.inf)),
        )
        th = np.tanh(arg)
        qv = 0.5 * qv_max * (1.0 + th)
        sech2 = 1.0 - th * th
        valid = np.isfinite(arg) & d_v_nonzero & (sech2 > 0.0)
        dqv_dv = np.where(valid, 0.5 * qv_max * sech2 / np.where(valid, d_v, 1.0), 0.0)
    return qv, dqv_dv


def _eval_lc_channel_source(
    kind: str,
    sv_a: int,
    sv_b: int,
    x_cur: np.ndarray,
    info: Any,
    p_arr: Optional[np.ndarray],
) -> np.ndarray:
    if kind == "diff":
        return x_cur[sv_a, :, 0] - x_cur[sv_b, :, 0]
    if kind == "lb_qv":
        if p_arr is None:
            raise ValueError(
                "LarterBreakspear local coupling requires parameter array p_arr"
            )
        src, _ = _larter_breakspear_qv_and_deriv(x_cur[sv_a, :, 0], info, p_arr)
        return src
    return x_cur[sv_a, :, 0]


def _build_c_lc_arrays(
    x_cur: np.ndarray,
    info: Any,
    w_mat: np.ndarray,
    lc_mat: Optional[np.ndarray],
    cvar_indices: Sequence[int],
    coupling_a: float,
    coupling_scale: float,
    coupling_b: float,
    p_arr: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    n_svar, n_nodes = int(x_cur.shape[0]), int(x_cur.shape[1])
    n_cvar = int(info.n_cvar)
    c_arr = None
    if n_cvar > 0:
        c_arr = np.zeros((n_cvar, n_nodes, 1), dtype=np.float64)
        for q, sv_q in enumerate(cvar_indices):
            c_arr[q, :, 0] = coupling_scale * (
                coupling_a * (w_mat @ x_cur[sv_q, :, 0]) + coupling_b
            )
    lc_arr = None
    n_lc = int(info.n_lc_channels)
    if lc_mat is not None and n_lc > 0:
        lc_sources = _resolve_local_coupling_sources(
            str(info.name), n_lc, cvar_indices, n_svar, info=info
        )
        lc_arr = np.zeros((n_lc, n_nodes, 1), dtype=np.float64)
        for q, (kind, sv_a, sv_b) in enumerate(lc_sources):
            src = _eval_lc_channel_source(kind, sv_a, sv_b, x_cur, info, p_arr)
            lc_arr[q, :, 0] = lc_mat @ src
    return c_arr, lc_arr


def _normalize_4d_jac(arr: np.ndarray, n_nodes: int, n_svar: int, label: str) -> np.ndarray:
    jac = np.asarray(arr, dtype=np.float64)
    if jac.ndim == 3 and jac.shape[:2] == (n_nodes, n_svar):
        jac = jac[:, None, :, :]
    if jac.ndim != 4:
        raise ValueError(f"Expected 4D or single-mode 3D {label}, got shape {jac.shape}")
    return jac


def _add_local_coupling_row(
    a0_row: np.ndarray,
    jlc_row: np.ndarray,
    lc_row: np.ndarray,
    lc_sources: Sequence[Tuple[str, int, int]],
    lb_dqv_dv: Optional[np.ndarray],
    n_nodes: int,
) -> None:
    for q, (kind, sv_a, sv_b) in enumerate(lc_sources):
        jlc_val = float(jlc_row[q])
        if abs(jlc_val) <= 0.0:
            continue
        if kind == "diff":
            a0_row[sv_a * n_nodes : (sv_a + 1) * n_nodes] += jlc_val * lc_row
            a0_row[sv_b * n_nodes : (sv_b + 1) * n_nodes] -= jlc_val * lc_row
        elif kind == "lb_qv" and lb_dqv_dv is not None:
            a0_row[sv_a * n_nodes : (sv_a + 1) * n_nodes] += jlc_val * (lc_row * lb_dqv_dv)
        else:
            a0_row[sv_a * n_nodes : (sv_a + 1) * n_nodes] += jlc_val * lc_row


def _prepare_lc_jacobian_meta(
    j_lc: Optional[np.ndarray],
    lc_mat: Optional[np.ndarray],
    n_lc_channels: int,
    cvar_indices: Sequence[int],
    n_svar: int,
    info: Optional[Any],
    x_cur: Optional[np.ndarray],
    p_arr: Optional[np.ndarray],
) -> Tuple[List[Tuple[str, int, int]], Optional[np.ndarray]]:
    if j_lc is None or lc_mat is None:
        return [], None
    n_lc_active = min(int(n_lc_channels), int(j_lc.shape[3]))
    mname_eff = str(info.name) if info is not None else ""
    lc_sources = _resolve_local_coupling_sources(
        mname_eff, n_lc_active, cvar_indices, n_svar, info=info
    )
    lb_sv_a = next((sv_a for k, sv_a, _ in lc_sources if k == "lb_qv"), None)
    if lb_sv_a is not None and info is not None and x_cur is not None and p_arr is not None:
        _, lb_dqv_dv = _larter_breakspear_qv_and_deriv(x_cur[lb_sv_a, :, 0], info, p_arr)
        return lc_sources, lb_dqv_dv
    return lc_sources, None


def _assemble_network_jacobians(
    res: Mapping[str, Any],
    n_svar: int,
    n_nodes: int,
    w_mat: np.ndarray,
    lc_mat: Optional[np.ndarray],
    cvar_indices: Sequence[int],
    coupling_a: float,
    coupling_scale: float,
    n_lc_channels: int,
    *,
    info: Optional[Any] = None,
    x_cur: Optional[np.ndarray] = None,
    p_arr: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    j_x = _normalize_4d_jac(res["J_x"], n_nodes, n_svar, "J_x")
    j_c = _normalize_4d_jac(res["J_c"], n_nodes, n_svar, "J_c")
    j_lc = (
        np.asarray(res["J_lc"], dtype=np.float64)
        if "J_lc" in res and lc_mat is not None
        else None
    )

    dim = n_svar * n_nodes
    a0 = np.zeros((dim, dim), dtype=np.float64)
    ac = np.zeros((dim, dim), dtype=np.float64)
    n_c_active = min(len(cvar_indices), int(j_c.shape[3]))
    lc_sources, lb_dqv_dv = _prepare_lc_jacobian_meta(
        j_lc, lc_mat, n_lc_channels, cvar_indices, n_svar, info, x_cur, p_arr
    )
    c_scale = coupling_scale * coupling_a
    for j in range(n_nodes):
        for r in range(n_svar):
            row_idx = r * n_nodes + j
            a0[row_idx, j::n_nodes] = j_x[j, 0, r, :]
            for q in range(n_c_active):
                jc_val = float(j_c[j, 0, r, q]) * c_scale
                if abs(jc_val) > 0.0:
                    sv_q = cvar_indices[q]
                    ac[row_idx, sv_q * n_nodes : (sv_q + 1) * n_nodes] += jc_val * w_mat[j, :]
            if lc_sources:
                _add_local_coupling_row(
                    a0[row_idx], j_lc[j, 0, r, :], lc_mat[j, :], lc_sources, lb_dqv_dv, n_nodes
                )
    return a0, ac


def model_jacobian(
    model_or_name: Union[str, Any],
    x: np.ndarray,
    c: Optional[np.ndarray] = None,
    *,
    lc: Optional[np.ndarray] = None,
    params: Optional[np.ndarray] = None,
    param_overrides: Optional[Mapping[str, Any]] = None,
    wrt: str = "all",
    dtype: str = "float64",
) -> Dict[str, np.ndarray]:
    """Evaluate C++ forward-mode model Jacobians accepting a TVB ``Model`` or model name."""
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    if x_arr.ndim != 3:
        raise ValueError(f"x must be 3D (n_svar, n_nodes, n_modes), got {x_arr.shape}")
    _, n_nodes, n_modes = x_arr.shape
    model_name, info, p_arr = _resolve_model_and_params(
        model_or_name, params, n_nodes=n_nodes, param_overrides=param_overrides
    )
    if c is None:
        c_arr = (
            None
            if int(info.n_cvar) == 0
            else np.zeros((int(info.n_cvar), n_nodes, n_modes), dtype=np.float64)
        )
    else:
        c_arr = np.ascontiguousarray(c, dtype=np.float64)
    lc_arr = None if lc is None else np.ascontiguousarray(lc, dtype=np.float64)
    rs_kwargs = _model_rs_kwargs(model_or_name, model_name, p_arr, n_modes)
    return _ir.eval_model_jacobian(
        model_name, x_arr, c_arr, p_arr, lc=lc_arr, wrt=wrt, dtype=dtype, **rs_kwargs
    )


def find_fixed_point(
    model_name: Union[str, Any],
    x_init: np.ndarray,
    params: Optional[np.ndarray] = None,
    *,
    weights: Optional[np.ndarray] = None,
    local_coupling: Optional[Any] = None,
    cvar_idx: Optional[Union[int, Sequence[int]]] = None,
    coupling_a: float = 1.0,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    state_bounds: Optional[Tuple[Optional[float], Optional[float]]] = None,
    tol: float = 1e-9,
    max_iter: int = 40,
    damping: float = 1e-6,
    param_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, bool]:
    """Damped Newton solver for ``dfun(x*, c(x*), lc(x*)) = 0`` using C++ Jacobians."""
    x = np.ascontiguousarray(x_init, dtype=np.float64).copy()
    if x.ndim != 3:
        raise ValueError(f"x_init must be 3D (n_svar, n_nodes, n_modes), got {x.shape}")
    n_svar, n_nodes, n_modes = x.shape
    if n_modes != 1:
        raise ValueError("find_fixed_point supports single-mode models")
    mname_eff, info, p_arr = _resolve_model_and_params(
        model_name, params, n_nodes=n_nodes, param_overrides=param_overrides
    )
    w_mat = (
        _dense_sq_matrix(weights, n_nodes)
        if weights is not None
        else np.zeros((n_nodes, n_nodes), dtype=np.float64)
    )
    lc_mat = _dense_sq_matrix(local_coupling, n_nodes)
    cvar_indices = _resolve_cvar_indices(
        cvar_idx, model_name, n_svar, int(info.n_cvar), info=info
    )
    rs_kwargs = _model_rs_kwargs(model_name, mname_eff, p_arr, 1)
    dim = n_svar * n_nodes
    eye_dim = np.eye(dim, dtype=np.float64)

    def _clip_state(arr: np.ndarray) -> np.ndarray:
        if state_bounds is None:
            return arr
        lo, hi = state_bounds
        return np.clip(arr, -np.inf if lo is None else float(lo), np.inf if hi is None else float(hi))

    def _solve_tikhonov(A: np.ndarray, f: np.ndarray, lam: float) -> np.ndarray:
        reg_sq = max(float(lam), 1e-12) ** 2
        ata = A.T @ A + reg_sq * eye_dim
        atf = A.T @ (-f)
        try:
            return np.linalg.solve(ata, atf)
        except np.linalg.LinAlgError:
            step_ls, _, _, _ = np.linalg.lstsq(ata, atf, rcond=None)
            return step_ls

    def _try_linesearch(x_base: np.ndarray, step: np.ndarray, norm_f: float) -> Optional[np.ndarray]:
        if not np.all(np.isfinite(step)):
            return None
        alpha = 1.0
        while alpha >= 1e-4:
            x_cand = x_base.copy()
            x_cand[:, :, 0] += alpha * step.reshape(n_svar, n_nodes)
            x_cand = _clip_state(x_cand)
            c_cand, lc_cand = _build_c_lc_arrays(
                x_cand,
                info,
                w_mat,
                lc_mat,
                cvar_indices,
                coupling_a,
                coupling_scale,
                coupling_b,
                p_arr=p_arr,
            )
            r_c = _ir.eval_model_jacobian(
                mname_eff, x_cand, c_cand, p_arr, lc=lc_cand, wrt="state", dtype="float64", **rs_kwargs
            )
            f_c = np.asarray(r_c["dx"], dtype=np.float64)[:, :, 0].ravel()
            if np.all(np.isfinite(f_c)) and float(np.linalg.norm(f_c)) < norm_f:
                return x_cand
            alpha *= 0.5
        return None

    x = _clip_state(x)
    for _ in range(max_iter):
        c_arr, lc_arr = _build_c_lc_arrays(
            x,
            info,
            w_mat,
            lc_mat,
            cvar_indices,
            coupling_a,
            coupling_scale,
            coupling_b,
            p_arr=p_arr,
        )
        res = _ir.eval_model_jacobian(
            mname_eff, x, c_arr, p_arr, lc=lc_arr, wrt="all", dtype="float64", **rs_kwargs
        )
        f = np.asarray(res["dx"], dtype=np.float64)[:, :, 0].ravel()
        if not np.all(np.isfinite(f)):
            return x, False
        norm_f = float(np.linalg.norm(f))
        if norm_f < tol:
            return x, True

        A0, Ac = _assemble_network_jacobians(
            res,
            n_svar,
            n_nodes,
            w_mat,
            lc_mat,
            cvar_indices,
            coupling_a,
            coupling_scale,
            int(info.n_lc_channels),
            info=info,
            x_cur=x,
            p_arr=p_arr,
        )
        A = A0 + Ac

        step: Optional[np.ndarray] = None
        used_tikhonov = False
        try:
            cand = np.linalg.solve(A, -f)
            if (
                np.all(np.isfinite(cand))
                and float(np.linalg.norm(A @ cand + f)) <= 1e-6 * max(1.0, norm_f)
                and float(np.linalg.norm(cand)) <= 1e8 * max(1.0, norm_f)
            ):
                step = cand
        except np.linalg.LinAlgError:
            step = None

        if step is None:
            step = _solve_tikhonov(A, f, damping)
            used_tikhonov = True

        x_next = _try_linesearch(x, step, norm_f)
        if x_next is None and not used_tikhonov:
            step_lm = _solve_tikhonov(A, f, max(float(damping), 1e-3))
            x_next = _try_linesearch(x, step_lm, norm_f)
        if x_next is None:
            return x, False
        x = x_next

    return x, False


def network_jacobian(
    model_name: Union[str, Any],
    x_star: np.ndarray,
    params: Optional[np.ndarray] = None,
    weights: Optional[np.ndarray] = None,
    *,
    local_coupling: Optional[Any] = None,
    cvar_idx: Optional[Union[int, Sequence[int]]] = None,
    coupling_a: float = 1.0,
    coupling_b: float = 0.0,
    coupling_scale: float = 1.0,
    param_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(A0_local_and_diag, A_coupling)`` in ms^-1 such that ``A = A0 + A_coupling``."""
    x = np.ascontiguousarray(x_star, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"x_star must be 3D (n_svar, n_nodes, n_modes), got {x.shape}")
    n_svar, n_nodes, n_modes = x.shape
    if n_modes != 1:
        raise ValueError("network_jacobian requires n_modes == 1")
    if weights is None and params is not None and not isinstance(model_name, str):
        if sp_sparse.issparse(params):
            weights = params
            params = None
        else:
            from ..backend.cpp.ir_adapters import _lookup_model_info

            info_pre = _lookup_model_info(model_name, allow_custom=False)
            p_cand = np.asarray(params)
            if (
                p_cand.ndim == 2
                and p_cand.shape == (n_nodes, n_nodes)
                and n_nodes != int(info_pre.n_parm)
            ):
                weights = params
                params = None
    if weights is None:
        raise ValueError("network_jacobian requires weights")
    mname_eff, info, p_arr = _resolve_model_and_params(
        model_name, params, n_nodes=n_nodes, param_overrides=param_overrides
    )
    w_mat = _dense_sq_matrix(weights, n_nodes)
    lc_mat = _dense_sq_matrix(local_coupling, n_nodes)
    cvar_indices = _resolve_cvar_indices(
        cvar_idx, model_name, n_svar, int(info.n_cvar), info=info
    )
    rs_kwargs = _model_rs_kwargs(model_name, mname_eff, p_arr, 1)

    c_arr, lc_arr = _build_c_lc_arrays(
        x,
        info,
        w_mat,
        lc_mat,
        cvar_indices,
        coupling_a,
        coupling_scale,
        coupling_b,
        p_arr=p_arr,
    )
    res = _ir.eval_model_jacobian(
        mname_eff, x, c_arr, p_arr, lc=lc_arr, wrt="all", dtype="float64", **rs_kwargs
    )
    return _assemble_network_jacobians(
        res,
        n_svar,
        n_nodes,
        w_mat,
        lc_mat,
        cvar_indices,
        coupling_a,
        coupling_scale,
        int(info.n_lc_channels),
        info=info,
        x_cur=x,
        p_arr=p_arr,
    )


def lyapunov_fc(
    A: np.ndarray,
    noise_cov: np.ndarray,
    *,
    obs_svar: int = 0,
    n_nodes: Optional[int] = None,
) -> np.ndarray:
    """Solve ``A Sigma + Sigma A^T + Q = 0`` and return normalized FC matrix."""
    A64 = np.ascontiguousarray(A, dtype=np.float64)
    Q64 = np.ascontiguousarray(noise_cov, dtype=np.float64)
    if A64.ndim != 2 or A64.shape[0] == 0 or A64.shape[1] != A64.shape[0]:
        raise ValueError(f"lyapunov_fc requires non-empty square 2D A matrix, got {A64.shape}")
    dim = A64.shape[0]
    if Q64.shape != (dim, dim):
        raise ValueError(f"lyapunov_fc noise_cov shape {Q64.shape} != ({dim}, {dim})")
    if not np.all(np.isfinite(A64)):
        raise ValueError("lyapunov_fc: A matrix contains non-finite values")
    if not np.all(np.isfinite(Q64)):
        raise ValueError("lyapunov_fc: noise_cov matrix contains non-finite values")
    N = int(n_nodes) if n_nodes is not None else dim
    if N <= 0 or dim % N != 0:
        raise ValueError(f"lyapunov_fc invalid n_nodes={N} for Jacobian dim={dim}")
    n_svar_eff = dim // N
    obs_svar_i = int(obs_svar)
    if obs_svar_i < 0 or obs_svar_i >= n_svar_eff:
        raise ValueError(f"obs_svar={obs_svar_i} out of range [0, {n_svar_eff})")
    max_real = float(np.max(np.real(np.linalg.eigvals(A64))))
    if not np.isfinite(max_real) or max_real >= -1e-12:
        raise ValueError(
            f"lyapunov_fc: A is not Hurwitz stable (max Re(eig)={max_real:.6g} >= -1e-12)"
        )
    sigma = sp_linalg.solve_continuous_lyapunov(A64, -Q64)
    sigma = 0.5 * (sigma + sigma.T)
    i0 = obs_svar_i * N
    sub = sigma[i0 : i0 + N, i0 : i0 + N]
    if not np.all(np.isfinite(sub)) or np.any(np.diag(sub) <= 0.0):
        raise ValueError(
            "lyapunov_fc obtained non-positive or non-finite variance on observed diagonal"
        )
    d = np.sqrt(np.diag(sub))
    fc = sub / np.outer(d, d)
    np.fill_diagonal(fc, 1.0)
    return fc


def analytical_psd(
    A0: np.ndarray,
    noise_cov: np.ndarray,
    freqs_hz: np.ndarray,
    *,
    A_delayed_edges: Optional[Sequence[Tuple[int, int, float, float]]] = None,
    Ac_full: Optional[np.ndarray] = None,
    obs_svar: int = 0,
    n_nodes: Optional[int] = None,
    time_unit: str = "ms",
) -> np.ndarray:
    """Compute two-sided frequency-domain auto-PSD via delay resolvent.

    Args:
        A0: Intrinsic node Jacobian matrix. By default (``time_unit="ms"``),
            units are ms^-1 matching TVB ``dfun`` Jacobians, which are scaled
            by 10^3 to s^-1 to match ``freqs_hz`` in Hz.
        noise_cov: Process noise covariance matrix (units matching ``A0``).
        freqs_hz: Frequencies in Hz.
        A_delayed_edges: Optional delayed coupling edges ``(row, col, gain, delay)``.
            Added additively to ``Ac_full`` if both are supplied. ``gain`` uses
            ``time_unit^-1`` and ``delay`` uses ``time_unit`` (ms by default).
        Ac_full: Optional instantaneous coupling Jacobian (same units as ``A0``).
        time_unit: ``"ms"`` (default for TVB Jacobians) or ``"s"``.
    """
    if time_unit == "ms":
        unit_scale = 1e3
        tau_scale = 1e-3
    elif time_unit == "s":
        unit_scale = 1.0
        tau_scale = 1.0
    else:
        raise ValueError(f"time_unit must be 'ms' or 's', got {time_unit!r}")

    A0_64 = np.ascontiguousarray(A0, dtype=np.complex128) * unit_scale
    Q64 = np.ascontiguousarray(noise_cov, dtype=np.complex128) * unit_scale
    Ac_mat = (
        np.asarray(Ac_full, dtype=np.complex128) * unit_scale
        if Ac_full is not None
        else None
    )
    if A0_64.ndim != 2 or A0_64.shape[0] == 0 or A0_64.shape[1] != A0_64.shape[0]:
        raise ValueError(f"analytical_psd requires non-empty square 2D A0 matrix, got {A0_64.shape}")
    dim = A0_64.shape[0]
    if Q64.shape != (dim, dim):
        raise ValueError(f"analytical_psd noise_cov shape {Q64.shape} != ({dim}, {dim})")
    if Ac_mat is not None and Ac_mat.shape != (dim, dim):
        raise ValueError(f"analytical_psd Ac_full shape {Ac_mat.shape} != ({dim}, {dim})")
    if not np.all(np.isfinite(A0_64)) or not np.all(np.isfinite(Q64)):
        raise ValueError("analytical_psd: A0 and noise_cov must contain finite values")
    if Ac_mat is not None and not np.all(np.isfinite(Ac_mat)):
        raise ValueError("analytical_psd: Ac_full must contain finite values")
    N = int(n_nodes) if n_nodes is not None else dim
    if N <= 0 or dim % N != 0:
        raise ValueError(f"analytical_psd invalid n_nodes={N} for Jacobian dim={dim}")
    n_svar_eff = dim // N
    obs_svar_i = int(obs_svar)
    if obs_svar_i < 0 or obs_svar_i >= n_svar_eff:
        raise ValueError(f"obs_svar={obs_svar_i} out of range [0, {n_svar_eff})")
    if A_delayed_edges is None:
        A_full = A0_64 + (Ac_mat if Ac_mat is not None else 0.0)
        max_real = float(np.max(np.real(np.linalg.eigvals(A_full))))
        if not np.isfinite(max_real) or max_real >= -1e-12:
            raise ValueError(
                f"analytical_psd: system Jacobian is not Hurwitz stable (max Re(eig)={max_real:.6g} >= -1e-12)"
            )
    i0 = obs_svar_i * N
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64)).ravel()
    if not np.all(np.isfinite(freqs)):
        raise ValueError("analytical_psd: freqs_hz must contain finite values")
    eye = np.eye(dim, dtype=np.complex128)
    psd = np.zeros((freqs.size, N), dtype=np.float64)

    for fi, f in enumerate(freqs):
        w = 2.0 * np.pi * float(f)
        Aw = A0_64.copy()
        if Ac_mat is not None:
            Aw += Ac_mat
        if A_delayed_edges is not None:
            for row_i, col_j, gain_val, tau_val in A_delayed_edges:
                Aw[row_i, col_j] += (
                    float(gain_val) * unit_scale * np.exp(-1j * w * (float(tau_val) * tau_scale))
                )
        R = (1j * w) * eye - Aw
        Rinv = np.linalg.solve(R, eye)
        Sxx = Rinv @ Q64 @ Rinv.conj().T
        psd[fi, :] = np.real(np.diag(Sxx))[i0 : i0 + N]
    return psd


def warmstart_fc(
    model_name: Union[str, Any],
    target_fc: np.ndarray,
    weights: np.ndarray,
    base_params: Optional[np.ndarray] = None,
    x_guess: Optional[np.ndarray] = None,
    *,
    optimize_param_indices: Sequence[int] = (),
    optimize_params: Sequence[str] = (),
    fit_coupling_a: bool = True,
    init_coupling_a: float = 0.5,
    cvar_idx: Optional[Union[int, Sequence[int]]] = None,
    obs_svar: int = 0,
    noise_var: float = 1e-4,
    noise_cov: Optional[np.ndarray] = None,
    local_coupling: Optional[Any] = None,
    maxiter: int = 40,
    param_overrides: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Fast Phase-0 linearized FC parameter warm-start using Nelder-Mead."""
    target_fc = np.asarray(target_fc, dtype=np.float64)
    if target_fc.ndim != 2 or target_fc.shape[0] < 2 or target_fc.shape[0] != target_fc.shape[1]:
        raise ValueError(
            f"target_fc must be a square 2D matrix with N >= 2, got shape {target_fc.shape}"
        )
    if not np.all(np.isfinite(target_fc)):
        raise ValueError("target_fc contains non-finite values")
    N = int(target_fc.shape[0])
    if weights is None:
        raise ValueError("warmstart_fc requires weights")
    w_mat = _dense_sq_matrix(weights, N)
    if not np.all(np.isfinite(w_mat)):
        raise ValueError("weights contains non-finite values")
    lc_mat = _dense_sq_matrix(local_coupling, N)
    if lc_mat is not None and not np.all(np.isfinite(lc_mat)):
        raise ValueError("local_coupling contains non-finite values")

    if x_guess is None and base_params is not None and not isinstance(model_name, str):
        if not sp_sparse.issparse(base_params):
            b_cand = np.asarray(base_params)
            if b_cand.ndim == 3 and b_cand.shape[1] == N and b_cand.shape[2] == 1:
                x_guess = base_params
                base_params = None
    if x_guess is None:
        raise ValueError("warmstart_fc requires x_guess")
    x_arr = np.asarray(x_guess, dtype=np.float64)
    if x_arr.ndim != 3 or x_arr.shape[1] != N or x_arr.shape[2] != 1:
        raise ValueError(f"x_guess must have shape (n_svar, {N}, 1), got {x_arr.shape}")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("x_guess contains non-finite values")
    n_svar = int(x_arr.shape[0])

    mname_eff, info, bp_in = _resolve_model_and_params(
        model_name, base_params, n_nodes=N, param_overrides=param_overrides
    )
    if n_svar != int(info.n_svar):
        raise ValueError(
            f"x_guess n_svar={n_svar} != model {mname_eff!r} n_svar={int(info.n_svar)}"
        )
    cvar_indices = _resolve_cvar_indices(
        cvar_idx, model_name, n_svar, int(info.n_cvar), info=info
    )
    obs_svar_i = int(obs_svar)
    if obs_svar_i < 0 or obs_svar_i >= n_svar:
        raise ValueError(f"obs_svar={obs_svar_i} out of range [0, {n_svar})")

    tril = np.tril_indices(N, -1)
    tgt_vec = target_fc[tril]
    opt_pidx = [int(i) for i in optimize_param_indices]
    pnames = list(info.parm_names)
    if optimize_params:
        for pname in optimize_params:
            if pname not in pnames:
                raise ValueError(
                    f"Unknown optimize_params entry {pname!r} for model {mname_eff!r}; "
                    f"available: {pnames}"
                )
            idx_p = pnames.index(pname)
            if idx_p not in opt_pidx:
                opt_pidx.append(idx_p)

    is_1d = bp_in.ndim == 1
    n_parm = int(info.n_parm)
    if is_1d:
        if bp_in.shape != (n_parm,):
            raise ValueError(
                f"1D base_params must have length n_parm={n_parm}, got shape {bp_in.shape}"
            )
        bp_2d = np.broadcast_to(bp_in[None, :], (N, n_parm)).copy()
    else:
        bp_2d = np.ascontiguousarray(bp_in, dtype=np.float64).copy()
    if bp_2d.shape != (N, n_parm):
        raise ValueError(
            f"base_params must have shape ({N}, {n_parm}), got {bp_2d.shape}"
        )
    if not np.all(np.isfinite(bp_2d)):
        raise ValueError("base_params contains non-finite values")
    for idx in opt_pidx:
        if idx < 0 or idx >= n_parm:
            raise IndexError(f"optimize_param_indices entry {idx} out of range for n_parm={n_parm}")

    dim_a = n_svar * N
    Q_fixed = (
        _dense_sq_matrix(noise_cov, dim_a)
        if noise_cov is not None
        else (float(noise_var) * np.eye(dim_a, dtype=np.float64))
    )
    if not np.all(np.isfinite(Q_fixed)):
        raise ValueError("noise_cov / noise_var produces non-finite Q matrix")

    v0: List[float] = []
    for idx in opt_pidx:
        v0.append(float(np.mean(bp_2d[:, idx])))
    if fit_coupling_a:
        v0.append(float(init_coupling_a))
    theta_init = np.array(v0, dtype=np.float64)
    if theta_init.size < 1:
        raise ValueError(
            "warmstart_fc requires at least one parameter to optimize "
            "(pass optimize_params, optimize_param_indices, or fit_coupling_a=True)"
        )

    had_valid_eval = False

    def _loss(v):
        nonlocal had_valid_eval
        p = bp_2d.copy()
        for k, pidx in enumerate(opt_pidx):
            p[:, pidx] = float(v[k])
        ca = float(v[len(opt_pidx)]) if fit_coupling_a else float(init_coupling_a)
        try:
            xs, ok = find_fixed_point(
                model_name,
                x_arr,
                p,
                weights=w_mat,
                local_coupling=lc_mat,
                cvar_idx=cvar_indices,
                coupling_a=ca,
            )
            if not ok:
                return 1e6
            A0, Ac = network_jacobian(
                model_name,
                xs,
                p,
                w_mat,
                local_coupling=lc_mat,
                cvar_idx=cvar_indices,
                coupling_a=ca,
            )
            A = A0 + Ac
            evals = np.linalg.eigvals(A)
            max_real = float(np.max(np.real(evals)))
            if not np.isfinite(max_real) or max_real >= -1e-4:
                return 1e6 + 1e3 * float(max(0.0, max_real + 1e-4) if np.isfinite(max_real) else 0.0)
            fc = lyapunov_fc(A, Q_fixed, obs_svar=obs_svar_i, n_nodes=N)
            diff = fc[tril] - tgt_vec
            loss_val = float(np.mean(diff * diff))
            if not np.isfinite(loss_val):
                return 1e6
            if loss_val < 1e6:
                had_valid_eval = True
            return loss_val
        except (np.linalg.LinAlgError, ValueError):
            return 1e6

    res = sp_optimize.minimize(
        _loss, theta_init, method="Nelder-Mead", options={"maxiter": int(maxiter)}
    )
    out_p_2d = bp_2d.copy()
    for k, pidx in enumerate(opt_pidx):
        out_p_2d[:, pidx] = float(res.x[k])
    ca_out = float(res.x[len(opt_pidx)]) if fit_coupling_a else float(init_coupling_a)
    return {
        "params": out_p_2d[0].copy() if is_1d else out_p_2d,
        "param_vector": out_p_2d[0].copy(),
        "param_names": pnames,
        "param_dict": {name: float(out_p_2d[0, i]) for i, name in enumerate(pnames)},
        "coupling_a": ca_out,
        "fc_mse": float(res.fun),
        "success": bool(
            res.success and had_valid_eval and np.isfinite(res.fun) and res.fun < 1e6
        ),
    }


class LinearizedMoments(ReprHTMLMixin):
    """Backwards-compatible namespace grouping linearized Phase-0 helpers.

    All five helpers are available directly as module functions in
    ``tvb.simulator.fit`` (``find_fixed_point``, ``network_jacobian``,
    ``lyapunov_fc``, ``analytical_psd``, ``warmstart_fc``).
    """

    find_fixed_point = staticmethod(find_fixed_point)
    network_jacobian = staticmethod(network_jacobian)
    lyapunov_fc = staticmethod(lyapunov_fc)
    analytical_psd = staticmethod(analytical_psd)
    warmstart_fc = staticmethod(warmstart_fc)

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        details = {
            "helpers": "find_fixed_point, network_jacobian, lyapunov_fc, analytical_psd, warmstart_fc"
        }
        for attr in ("n_nodes", "n_var", "max_real_eig", "stable"):
            val = getattr(self, attr, None)
            if val is not None:
                details[attr] = format_value(val)
        sub_parts = []
        if getattr(self, "n_nodes", None) is not None:
            sub_parts.append(f"n_nodes={self.n_nodes}")
        if getattr(self, "n_var", None) is not None:
            sub_parts.append(f"n_var={self.n_var}")
        subtitle = ", ".join(sub_parts) if sub_parts else "Phase-0 linearized moments"
        return VisualBlock(
            "single",
            (),
            names="LinearizedMoments",
            subtitles=subtitle,
            details=details,
            status="neutral",
        )
