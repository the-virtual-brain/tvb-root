# -*- coding: utf-8 -*-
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

"""Batched synchronous CRN FC/FCD fitting over the TVB IR sweep runner.

Every candidate ``theta`` is simulated across ``n_rep`` common-random-number
(CRN) noise realizations packed into one synchronous batch (``n_cand * n_rep``
rows) with ``retain_traces=False`` and online feature extraction
(``["fc_tril", "fc_summary", "fcd_summary"]``). Candidates with any
non-finite trajectory (``had_non_finite``) or non-finite feature receive a
bounded finite penalty loss.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import scipy.sparse as sp

from .backends import resolve_dl_device

SHARED_NOISE_BIT = 1 << 63
REP_SHIFT = 56
BASE_SEED_MASK = 0x00FFFFFFFFFFFFFF
_U64_MASK = 0xFFFFFFFFFFFFFFFF


def encode_crn_seed(base_seed: int, n_rep: int) -> int:
    """Encode ``(base_seed, n_rep)`` into a 64-bit CRN seed with bit 63 set."""
    rep = int(n_rep)
    if rep < 1 or rep > 127:
        raise ValueError(f"n_rep must be in [1, 127], got {n_rep}")
    return (int(base_seed) & BASE_SEED_MASK) | ((rep & 0x7F) << REP_SHIFT) | SHARED_NOISE_BIT


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (x ^ (x >> 31)) & _U64_MASK


def _philox_sweep_key(base_seed: int, rep_idx: int) -> int:
    try:
        from .. import _cpp

        fn = getattr(getattr(_cpp, "ir", None), "_philox4x32_sweep_key", None)
        if fn is not None:
            return int(fn(int(base_seed) & _U64_MASK, int(rep_idx)))
    except Exception:
        pass
    s = int(base_seed) & _U64_MASK
    if rep_idx == 0:
        return s
    return _splitmix64(s ^ _splitmix64(int(rep_idx)))


def _build_default_mpr_network(conn=None, dt: float = 0.05, nsig=(0.02, 0.02), noise_seed: int = 19):
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import integrators, models, noise
    from tvb.simulator.mosaic import IntraProjection, NetworkSet, Subnetwork, coupling as mc

    if conn is None:
        conn = Connectivity.from_file("connectivity_76.zip")
        conn.speed = np.array([3.0])
        conn.configure()

    w = np.asarray(conn.weights, dtype=np.float64).copy()
    lengths = np.asarray(conn.tract_lengths, dtype=np.float64).copy()
    np.fill_diagonal(w, 0.0)
    np.fill_diagonal(lengths, 0.0)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1.0)

    cv_val = float(np.atleast_1d(getattr(conn, "speed", np.array([3.0])))[0])
    if not np.isfinite(cv_val) or cv_val <= 0.0:
        cv_val = 3.0

    m = models.MontbrioPazoRoxin(
        eta=np.array([-4.6]),
        J=np.array([15.0]),
        Delta=np.array([1.0]),
        tau=np.array([1.0]),
    )
    m.configure()

    proj = IntraProjection(
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(lengths),
        cv=cv_val,
        dt=float(dt),
        cfun=mc.Linear(a=np.array([0.15])),
        source_cvar=np.r_[0],
        target_cvar=np.r_[0],
    )
    sn = Subnetwork(
        name="ctx",
        model=m,
        scheme=integrators.HeunStochastic(
            dt=float(dt),
            noise=noise.Additive(
                nsig=np.asarray(nsig, dtype=np.float64),
                noise_seed=int(noise_seed),
            ),
        ),
        nnodes=int(conn.number_of_regions),
        projections=[proj],
    ).configure()
    ns = NetworkSet(subnets=[sn]).configure()
    return ns, conn


def _infer_param_keys(network_set) -> tuple[str, str]:
    sn = network_set.subnets[0]
    avail = network_set.available_sweep_params()
    eta_key = f"{sn.name}.eta"
    if f"{sn.name}.intra.scale" in avail.get("projection", ()):
        return (f"{sn.name}.intra.scale", eta_key)
    if "coupling_scale" in avail.get("coupling", ()):
        return ("coupling_scale", eta_key)
    return (f"{sn.name}.intra.a", eta_key)


class FcFcdFitProblem:
    """Zero-trace-readback batched CRN FC/FCD fitting problem for 76-node MPR or custom NetworkSet."""

    FEATURES = ("fc_tril", "fc_summary", "fcd_summary")

    def __init__(
        self,
        conn=None,
        *,
        network_set=None,
        param_keys: Sequence[str] | None = None,
        n_steps: int = 1500,
        dt: float = 0.05,
        period: float = 0.5,
        burn: int = 25,
        win: int = 50,
        step: int = 15,
        nsig: tuple[float, float] = (0.02, 0.02),
        noise_seed: int = 19,
        truth: Sequence[float] = (5.0, -4.6),
        n_rep: int = 6,
        target_reps: int = 8,
        target_seed: int = 777,
        lo: Sequence[float] = (3.0, -4.9),
        hi: Sequence[float] = (8.0, -4.2),
        x0: Sequence[np.ndarray] | None = None,
        penalty: float = 10.0,
        width: int | None = None,
        target_device: str = "cpu",
        feature_subnet: str | int | None = None,
    ):
        if network_set is None:
            ns, conn_used = _build_default_mpr_network(
                conn=conn, dt=dt, nsig=nsig, noise_seed=noise_seed
            )
            self.network_set = ns
            self.conn = conn_used
            self.param_keys = tuple(param_keys) if param_keys is not None else ("ctx.intra.scale", "ctx.eta")
        else:
            self.network_set = network_set
            self.conn = conn
            self.param_keys = tuple(param_keys) if param_keys is not None else _infer_param_keys(network_set)

        self.dt = float(self.network_set.subnets[0].scheme.dt)
        self.period = float(period)
        self.monitor_period = max(1, int(round(self.period / self.dt)))
        self.n_steps = int(n_steps)
        self.burn = int(burn)
        self.burn_in_ms = float(self.burn) * float(self.monitor_period) * self.dt
        self.win = int(win)
        self.step = int(step)
        self.noise_seed = int(noise_seed)
        self.n_rep = int(n_rep)
        if self.n_rep < 1:
            raise ValueError(f"n_rep must be >= 1, got {n_rep}")
        subnets = list(self.network_set.subnets)
        subnet_names = [sn.name for sn in subnets]
        if feature_subnet is None:
            cand = self.param_keys[0].split(".", 1)[0] if self.param_keys else ""
            self.feature_subnet_name = cand if cand in subnet_names else subnet_names[0]
        elif isinstance(feature_subnet, (int, np.integer)):
            idx = int(feature_subnet)
            if idx < 0 or idx >= len(subnet_names):
                raise ValueError(
                    f"feature_subnet index {idx} out of range for {len(subnet_names)} subnets"
                )
            self.feature_subnet_name = subnet_names[idx]
        else:
            sname = str(feature_subnet)
            if sname not in subnet_names:
                raise ValueError(
                    f"Unknown feature_subnet {sname!r}; expected one of {subnet_names}"
                )
            self.feature_subnet_name = sname
        self.last_device_used: str | None = None
        self.truth = np.asarray(truth, dtype=np.float64)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.penalty = float(penalty)
        self.width = width

        if x0 is None:
            inits = []
            for sn in self.network_set.subnets:
                n_svar = len(sn.model.state_variables)
                n_modes = int(getattr(sn.model, "number_of_modes", 1))
                arr = np.zeros((n_svar, int(sn.nnodes), n_modes), dtype=np.float32)
                if n_svar >= 2:
                    arr[0] = 0.25
                    arr[1] = -0.8
                inits.append(arr)
            self.initial_states = inits
        else:
            self.initial_states = list(x0)

        # Build target ensemble with independent noise streams and retain_traces=False.
        t_res = self.run_zero_trace_sweep(
            self.truth[None, :],
            device=target_device,
            n_rep=int(target_reps),
            seed=int(target_seed),
        )
        t_feats = t_res.features(
            list(self.FEATURES), svar=0, subnet=self.feature_subnet_name
        )
        t_fc = np.asarray(t_feats["fc_tril"], dtype=np.float64)
        t_fc_sum = np.asarray(t_feats["fc_summary"], dtype=np.float64)
        t_fcd_sum = np.asarray(t_feats["fcd_summary"], dtype=np.float64)
        if (
            t_fc.size == 0
            or t_fc_sum.size == 0
            or t_fcd_sum.size == 0
            or not np.all(np.isfinite(t_fc))
            or not np.all(np.isfinite(t_fc_sum))
            or not np.all(np.isfinite(t_fcd_sum))
        ):
            raise ValueError(
                "FcFcdFitProblem target simulation produced empty or non-finite FC/FCD features"
            )
        self.target_fc = np.sort(t_fc.reshape(-1))
        self.target_mean_fc = float(np.nanmean(t_fc))
        self.target_fc_summary = t_fc_sum
        self.target_fcd_summary = t_fcd_sum
        self.target_fcd = np.sort(t_fcd_sum[2:5].reshape(-1))

    # -- CRN seeding & zero-trace sweep execution ---------------------------
    def crn_seed(self, n_rep: int | None = None, seed: int | None = None) -> int:
        K = self.n_rep if n_rep is None else int(n_rep)
        base = self.noise_seed if seed is None else int(seed)
        return encode_crn_seed(base, K)

    def crn_row_seeds(self, n_cand: int, n_rep: int | None = None, seed: int | None = None) -> list[int]:
        K = self.n_rep if n_rep is None else int(n_rep)
        base = (self.noise_seed if seed is None else int(seed)) & BASE_SEED_MASK
        rep_seeds = [_philox_sweep_key(base, k) for k in range(K)]
        return rep_seeds * int(n_cand)

    def sweep_kwargs(
        self, theta, *, n_rep: int | None = None, seed: int | None = None, device: str = "auto"
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Build ``(param_grid, ir_sweep_kwargs)`` with ``retain_traces=False`` and CRN seeds."""
        K = self.n_rep if n_rep is None else int(n_rep)
        if K < 1:
            raise ValueError(f"n_rep must be >= 1, got {K}")
        th = np.atleast_2d(np.asarray(theta, dtype=np.float32))
        if th.shape[1] != len(self.param_keys):
            raise ValueError(f"Expected theta with {len(self.param_keys)} cols, got {th.shape}")
        n_cand = th.shape[0]
        rep = np.repeat(th, K, axis=0)
        param_grid = {key: np.ascontiguousarray(rep[:, idx], dtype=np.float32) for idx, key in enumerate(self.param_keys)}
        eff_dev = resolve_dl_device(device)
        base = (self.noise_seed if seed is None else int(seed)) & BASE_SEED_MASK
        seed_val = self.crn_seed(n_rep=K, seed=seed) if K <= 127 else base
        kwargs: dict[str, Any] = {
            "monitor": "tavg",
            "monitor_period": self.monitor_period,
            "retain_traces": False,
            "features": list(self.FEATURES),
            "feature_params": {
                "burn_in_ms": self.burn_in_ms,
                "fcd_win_samples": self.win,
                "fcd_step_samples": self.step,
            },
            "initial_states": self.initial_states,
            "seed": seed_val,
            "row_seeds": self.crn_row_seeds(n_cand, n_rep=K, seed=seed),
            "rng_mode": "philox",
            "device": eff_dev,
        }
        if self.width is not None:
            kwargs["width"] = int(self.width)
        return param_grid, kwargs

    def run_zero_trace_sweep(
        self, theta, *, device: str = "auto", n_rep: int | None = None, seed: int | None = None
    ):
        """Execute a synchronous batched CRN sweep with ``retain_traces=False`` (zero trace readback)."""
        from .. import ir_adapters

        param_grid, kwargs = self.sweep_kwargs(theta, n_rep=n_rep, seed=seed, device=device)
        res = ir_adapters.run_ir_sweep_result(
            self.network_set,
            self.n_steps,
            param_grid,
            **kwargs,
        )
        self.last_device_used = getattr(res, "device_used", None) or kwargs.get("device")
        return res

    @staticmethod
    def _ks_sorted(a_sorted: np.ndarray, b_sorted: np.ndarray) -> float:
        allv = np.concatenate([a_sorted, b_sorted])
        cdf_a = np.searchsorted(a_sorted, allv, side="right") / float(a_sorted.size)
        cdf_b = np.searchsorted(b_sorted, allv, side="right") / float(b_sorted.size)
        return float(np.abs(cdf_a - cdf_b).max())

    def loss_from_result(self, res, n_rep: int | None = None) -> np.ndarray:
        """Compute per-candidate loss from online FC/FCD features without trace readback."""
        K = self.n_rep if n_rep is None else int(n_rep)
        feats = res.features(
            list(self.FEATURES), svar=0, subnet=self.feature_subnet_name
        )
        fc_tril = np.asarray(feats["fc_tril"], dtype=np.float64)
        fc_summary = np.asarray(feats["fc_summary"], dtype=np.float64)
        fcd_summary = np.asarray(feats["fcd_summary"], dtype=np.float64)

        R = fc_tril.shape[0]
        if R % K != 0:
            raise ValueError(f"Row count {R} not divisible by n_rep={K}")
        n_cand = R // K

        hnf = getattr(res, "had_non_finite", None)
        hnf_arr = np.asarray(hnf, dtype=bool) if hnf is not None else np.zeros(R, dtype=bool)

        out = np.empty(n_cand, dtype=np.float64)
        for i in range(n_cand):
            sl = slice(i * K, (i + 1) * K)
            fc_sub = fc_tril[sl]
            fc_sum_sub = fc_summary[:, sl]
            fcd_sub = fcd_summary[2:5, sl]
            fcd_full_sub = fcd_summary[:, sl]
            bad = (
                bool(np.any(hnf_arr[sl]))
                or not np.all(np.isfinite(fc_sub))
                or not np.all(np.isfinite(fc_sum_sub))
                or not np.all(np.isfinite(fcd_full_sub))
            )
            if bad:
                out[i] = self.penalty
            else:
                mean_fc_diff = abs(float(fc_sub.mean()) - self.target_mean_fc)
                ks_fc = self._ks_sorted(np.sort(fc_sub.reshape(-1)), self.target_fc)
                ks_fcd = self._ks_sorted(np.sort(fcd_sub.reshape(-1)), self.target_fcd)
                out[i] = mean_fc_diff + ks_fc + ks_fcd
        return out

    def eval_losses(
        self, theta, *, device: str = "auto", timing: dict | None = None
    ) -> np.ndarray:
        """Run one synchronous zero-trace sweep batch and return per-candidate losses."""
        th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
        t0 = time.perf_counter()
        res = self.run_zero_trace_sweep(th, device=device)
        t1 = time.perf_counter()
        loss = self.loss_from_result(res)
        t2 = time.perf_counter()
        if timing is not None:
            timing["sim_s"] += t1 - t0
            timing["feat_s"] += t2 - t1
            timing["rows"] += int(th.shape[0] * self.n_rep)
            timing["evals"] += int(th.shape[0])
        return loss


def _new_timing() -> dict[str, float | int]:
    return {"sim_s": 0.0, "feat_s": 0.0, "rows": 0, "evals": 0}


def fd_gradient(
    problem: FcFcdFitProblem,
    theta,
    eps,
    *,
    device: str = "auto",
    timing: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Central finite-difference gradient over all ``S`` rows in one synchronous batch."""
    th = np.atleast_2d(np.asarray(theta, dtype=np.float64))
    S, P = th.shape
    eps_arr = np.broadcast_to(np.asarray(eps, dtype=np.float64), (P,))
    rows = [th]
    for j in range(P):
        e = np.zeros(P, dtype=np.float64)
        e[j] = eps_arr[j]
        rows.append(th + e)
        rows.append(th - e)
    loss = problem.eval_losses(
        np.concatenate(rows, axis=0),
        device=device,
        timing=timing if timing is not None else _new_timing(),
    )
    grad = np.empty_like(th)
    for j in range(P):
        lp = loss[S * (1 + 2 * j) : S * (2 + 2 * j)]
        lm = loss[S * (2 + 2 * j) : S * (3 + 2 * j)]
        grad[:, j] = (lp - lm) / (2.0 * eps_arr[j])
    return grad, loss[:S]


def fit_es(
    problem: FcFcdFitProblem,
    *,
    device: str = "auto",
    gens: int = 8,
    pop: int = 32,
    seed: int = 0,
    mu0=None,
    sigma0=None,
    elite: float = 0.25,
) -> dict[str, Any]:
    """Elitist cross-entropy-method ES with batched CRN evaluation."""
    rng = np.random.default_rng(seed)
    P = problem.lo.size
    if mu0 is None:
        mu = np.array([5.5, -4.55], dtype=np.float64) if P == 2 else 0.5 * (problem.lo + problem.hi)
    else:
        mu = np.asarray(mu0, dtype=np.float64).copy()
    if sigma0 is None:
        sig0 = np.array([1.5, 0.15], dtype=np.float64) if P == 2 else 0.3 * (problem.hi - problem.lo)
    else:
        sig0 = np.asarray(sigma0, dtype=np.float64).copy()

    sig = sig0.copy()
    floor = 0.02 * (problem.hi - problem.lo)
    timing = _new_timing()
    best_loss, best_theta = np.inf, mu.copy()
    hist: list[dict[str, Any]] = []
    stall = 0
    t_all = time.perf_counter()

    for g in range(gens):
        theta = np.clip(mu + sig * rng.standard_normal((pop, P)), problem.lo, problem.hi)
        if np.isfinite(best_loss):
            theta[0] = best_theta  # elitism
        loss = problem.eval_losses(theta, device=device, timing=timing)
        order = np.argsort(loss)
        if loss[order[0]] < best_loss - 1e-9:
            best_loss = float(loss[order[0]])
            best_theta = theta[order[0]].copy()
            stall = 0
        else:
            stall += 1
        k = max(2, int(elite * pop))
        el = theta[order[:k]]
        mu = el.mean(axis=0)
        sig = np.maximum(el.std(axis=0), floor)
        if stall >= 3:
            mu, sig, stall = best_theta.copy(), 0.5 * sig0, 0
        hist.append({
            "gen": g,
            "gen_best_loss": float(loss[order[0]]),
            "best_loss": best_loss,
            "mean_loss": float(loss.mean()),
            "mu": mu.tolist(),
        })

    return {
        "method": "es",
        "device": problem.last_device_used or resolve_dl_device(device),
        "best_loss": best_loss,
        "best_theta": best_theta.tolist(),
        "history": hist,
        "timing": timing,
        "wall_s": time.perf_counter() - t_all,
    }


def fit_fd_adam(
    problem: FcFcdFitProblem,
    *,
    device: str = "auto",
    steps: int = 8,
    starts: int = 8,
    seed: int = 0,
    lr=None,
    eps=None,
) -> dict[str, Any]:
    """Multi-start central finite-difference Adam with cosine step/probe decay."""
    rng = np.random.default_rng(seed)
    P = problem.lo.size
    theta = problem.lo + (problem.hi - problem.lo) * rng.random((starts, P))
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    if lr is None:
        lr0 = np.array([0.25, 0.015], dtype=np.float64) if P == 2 else 0.05 * (problem.hi - problem.lo)
    else:
        lr0 = np.asarray(lr, dtype=np.float64)
    if eps is None:
        eps0 = np.array([0.25, 0.02], dtype=np.float64) if P == 2 else 0.03 * (problem.hi - problem.lo)
    else:
        eps0 = np.asarray(eps, dtype=np.float64)

    timing = _new_timing()
    hist: list[dict[str, Any]] = []
    best_loss, best_theta = np.inf, theta[0].copy()
    t_all = time.perf_counter()

    for k in range(steps):
        decay = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * k / max(1, steps)))
        grad, L0 = fd_gradient(problem, theta, eps0 * (0.5 + 0.5 * decay), device=device, timing=timing)
        i = int(np.argmin(L0))
        if L0[i] < best_loss:
            best_loss = float(L0[i])
            best_theta = theta[i].copy()
        t = k + 1
        m = 0.9 * m + 0.1 * grad
        v = 0.99 * v + 0.01 * grad * grad
        step_dir = (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.99 ** t)) + 1e-3)
        theta = np.clip(theta - lr0 * decay * step_dir, problem.lo, problem.hi)
        hist.append({
            "step": k,
            "gen_best_loss": float(L0.min()),
            "best_loss": best_loss,
            "mean_loss": float(L0.mean()),
        })

    L_end = problem.eval_losses(theta, device=device, timing=timing)
    i = int(np.argmin(L_end))
    if L_end[i] < best_loss:
        best_loss = float(L_end[i])
        best_theta = theta[i].copy()
    hist.append({
        "step": steps,
        "gen_best_loss": float(L_end.min()),
        "best_loss": best_loss,
        "mean_loss": float(L_end.mean()),
    })

    return {
        "method": "fd_adam",
        "device": problem.last_device_used or resolve_dl_device(device),
        "best_loss": best_loss,
        "best_theta": best_theta.tolist(),
        "history": hist,
        "timing": timing,
        "wall_s": time.perf_counter() - t_all,
    }


def fit_fc_fcd(
    problem: FcFcdFitProblem | None = None,
    device: str = "auto",
    method: str = "es",
    **kw,
) -> dict[str, Any]:
    """Run synchronous batched CRN FC/FCD fitting via ``'es'`` or ``'fd_adam'``."""
    prob = problem if problem is not None else FcFcdFitProblem()
    m = str(method).lower()
    if m == "es":
        return fit_es(prob, device=device, **kw)
    if m in ("fd", "fd_adam"):
        return fit_fd_adam(prob, device=device, **kw)
    raise ValueError(f"Unknown fitting method {method!r}; expected 'es' or 'fd_adam'")
