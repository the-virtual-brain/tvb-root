# -*- coding: utf-8 -*-
"""Multi-dt support tests: pinned-semantics parity for the mosaic backends.

Covers:
* Integer-multiple dt validation, master clock scheduling, linear-ramp delayed
  coupling interpolation, zero-delay ZOH, and independent naive Python oracle parity.
* Master-grid monitors (Raw, TemporalAverage, SubSample, AfferentCoupling),
  master-grid stimuli (including off-tick heterogeneous multi-dt sweeps and runs),
  unequal-dt merge guards, topology cache keys, and projection dt validation.
* IR multi-rate lowering, intra-then-inter projection ordering, mid-period IR
  checkpoint resume, non-dividing chunk sweeps, and online sweep features.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.datatypes import equations, patterns
from tvb.simulator import integrators, models, monitors, noise
from tvb.simulator.backend import mosaic_common
from tvb.simulator.backend.cpp import ir_adapters
from tvb.simulator.backend.cpp.backend import CppBackend
from tvb.simulator.backend.cpp.ir_adapters import run_mosaic_slice
from tvb.simulator.mosaic import coupling as mosaic_coupling
from tvb.simulator.mosaic.coupling import Linear as LinearCfun
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.stimulus import Stim
from tvb.simulator.mosaic.stimulus_utils import constant_stim, pulse_stim
from tvb.simulator.mosaic.subnetwork import Subnetwork
from tvb.simulator.integrators import (
    HeunDeterministic,
    HeunStochastic,
)
from tvb.simulator.models.infinite_theta import MontbrioPazoRoxin
from tvb.simulator.models.linear import Linear as LinearModel
from tvb.simulator.monitors import (
    GlobalAverage,
    Raw,
    SubSample,
    TemporalAverage,
)
from tvb.simulator.noise import Additive

_cpp = pytest.importorskip("tvb.simulator.backend.cpp._cpp")
if not hasattr(_cpp, "ir"):
    pytest.skip("_cpp.ir submodule not available in this build", allow_module_level=True)
ir = _cpp.ir

DT0 = 0.01

RTOL = 1e-4
ATOL = 1e-5



def _mpr_subnetwork(name, dt, nnodes=3, integrator_cls=HeunDeterministic,
                    node_indices=None):
    model = MontbrioPazoRoxin()
    model.configure()
    sn = Subnetwork(name=name, model=model, scheme=integrator_cls(dt=dt),
                    nnodes=nnodes)
    if node_indices is not None:
        sn.node_indices = np.asarray(node_indices, dtype=np.int64)
    sn.configure()
    return sn


def _linear_subnetwork(name, dt, nnodes=3, gamma=0.0, node_indices=None):
    model = LinearModel()
    model.gamma = np.array([gamma])
    model.configure()
    sn = Subnetwork(name=name, model=model, scheme=HeunDeterministic(dt=dt),
                    nnodes=nnodes)
    if node_indices is not None:
        sn.node_indices = np.asarray(node_indices, dtype=np.int64)
    sn.configure()
    return sn


def _projection(src, tgt, src_dt, delay_steps=0, scale=1.0, seed=42,
                density=0.6):
    """InterProjection with uniform per-edge delay ``delay_steps`` (source steps).

    ``idelays = round(lengths / cv / dt)``; giving every nonzero edge the
    constant length ``delay_steps * src_dt`` (with ``dt=src_dt``) yields
    exactly ``delay_steps`` on every edge.  (Scaling lengths by the random
    weights would instead produce mixed 0/1 delays, which the naive oracle's
    per-edge delay matrix would faithfully mirror but is not the uniform
    delay the docstring promises.)
    """
    n_src, n_tgt = src.nnodes, tgt.nnodes
    rng = np.random.RandomState(seed)
    W = np.zeros((n_tgt, n_src), np.float32)
    for i in range(n_tgt):
        for j in range(n_src):
            if i != j and rng.rand() < density:
                W[i, j] = rng.rand()
    proj = InterProjection(
        source=src, target=tgt,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(W),
        lengths=sp.csr_matrix((W != 0) * float(delay_steps * src_dt)),
        cfun=LinearCfun(),
        scale=scale, cv=1.0, dt=src_dt,
    )
    return proj


def _coupled_net(dt_a, dt_b, delay_steps=1, scale=0.01, bidirectional=True,
                 nnodes=3, integrator_cls=HeunDeterministic):
    A = _mpr_subnetwork("A", dt_a, nnodes=nnodes,
                        integrator_cls=integrator_cls)
    B = _mpr_subnetwork("B", dt_b, nnodes=nnodes,
                        integrator_cls=integrator_cls)
    projections = [_projection(A, B, dt_a, delay_steps=delay_steps,
                               scale=scale, seed=7)]
    if bidirectional:
        projections.append(_projection(B, A, dt_b, delay_steps=delay_steps,
                                       scale=scale, seed=11))
    ns = NetworkSet(subnets=[A, B], projections=projections)
    ns.configure()
    return ns


def _assert_parity(ref_out, cpp_out, rtol=RTOL, atol=ATOL, n_subnets=2):
    assert len(cpp_out) == len(ref_out) == n_subnets
    for (t_ref, d_ref, c_ref), (t_cp, d_cp, c_cp) in zip(ref_out, cpp_out):
        np.testing.assert_allclose(t_ref, t_cp, rtol=0, atol=0)
        assert d_cp.shape == d_ref.shape, (d_cp.shape, d_ref.shape)
        assert c_cp.shape == c_ref.shape, (c_cp.shape, c_ref.shape)
        np.testing.assert_allclose(d_cp, d_ref, rtol=rtol, atol=atol)
        np.testing.assert_allclose(c_cp, c_ref, rtol=rtol, atol=atol)


class _NaiveMultiDtOracle:
    """Pure-Python float32 implementation of the pinned multi-dt semantics.

    Deliberately independent of the Mako template and the C++ port: plain
    per-master-tick loops, per-subnet step counting, explicit history slots,
    and the pinned interpolation formula written out literally.  Supports MPR
    and Linear models with Heun / Euler deterministic integration and Linear
    coupling (single source cvar, per-edge delays).

    The dfuns are evaluated in float64 and the results rounded to float32
    before the float32 Heun/Euler step, matching the pinned multi-dt spec.
    """

    def __init__(self, network_set):
        self._ns = network_set
        dts = [float(sn.scheme.dt) for sn in network_set.subnets]
        self.dt0 = min(dts)
        self.subnets = []
        for sn in network_set.subnets:
            k = max(1, int(round(float(sn.scheme.dt) / self.dt0)))
            n_nodes = int(sn.nnodes)
            n_svar = int(sn.model.nvar)
            # H: power of two >= horizon+2 like the C++ kernel
            Hh = 1
            src_out_horizons = []
            # intra projections live on the subnetwork itself
            for pr in (sn.projections or []):
                src_out_horizons.append(int(getattr(pr, '_horizon', 1)))
            for pr in self._all_projections(self._ns):
                if getattr(pr, "source", None) is sn:
                    src_out_horizons.append(int(getattr(pr, '_horizon', 1)))
            while Hh < (max(src_out_horizons, default=0) + 2):
                Hh <<= 1
            Hh = max(Hh, 1)
            model = sn.model
            if type(model).__name__ == "MontbrioPazoRoxin":
                mkind = "mpr"
                params = {n: np.float64(float(np.asarray(
                    getattr(model, n)).ravel()[0]))
                    for n in ("tau", "Delta", "eta", "J", "I", "cr", "cv")}
                lo = {0: np.float32(0.0)}  # r >= 0
            elif type(model).__name__ == "Linear":
                mkind = "linear"
                params = {"gamma": np.float64(float(
                    np.asarray(model.gamma).ravel()[0]))}
                lo = {}
            else:
                raise NotImplementedError(type(model).__name__)
            # zero init mirrors the backend default when no initial_states
            # are supplied (Model.initial() needs history_shape/rng and is
            # not how the backends seed the state).
            state = np.zeros((n_svar, n_nodes), dtype=np.float32)
            buf = np.repeat(state[:, :, np.newaxis], Hh, axis=2)
            self.subnets.append({
                "name": sn.name, "k": k, "dt": np.float32(float(sn.scheme.dt)),
                "n_nodes": n_nodes, "n_svar": n_svar, "H": Hh,
                "mkind": mkind, "params": params, "lo": lo,
                "state": state, "buf": buf,
                "c": np.zeros((len(sn.model.cvar), n_nodes), dtype=np.float32),
                "n_cvar": len(sn.model.cvar),
                "model": model,
            })
        by_name = {sn.name: i for i, sn in enumerate(network_set.subnets)}
        self.projections = []
        for pr in self._all_projections(network_set):
            if getattr(pr, "source", None) is None:
                # intra projection: source and target are the owning subnet
                owner = next(sn for sn in network_set.subnets
                             if pr in (sn.projections or []))
                src_i = tgt_i = by_name[owner.name]
            else:
                src_i = by_name[pr.source.name]
                tgt_i = by_name[pr.target.name]
            W = np.asarray(pr.weights.todense(), dtype=np.float32)
            # per-edge delays: idelays is flat over the weights' CSR entries
            # in CSR order (the projection configure keeps explicit-zero
            # epsilon entries in the structure; their weights are zero, so
            # they never contribute, but the delay slots must line up)
            delays = np.zeros(W.shape, dtype=np.int64)
            flat = np.asarray(pr.idelays).ravel()
            Wm = pr.weights.tocsr()
            assert Wm.data.size == len(flat), (
                type(pr).__name__, Wm.data.size, len(flat))
            for row in range(Wm.shape[0]):
                for pos in range(Wm.indptr[row], Wm.indptr[row + 1]):
                    delays[row, Wm.indices[pos]] = int(flat[pos])
            self.projections.append({
                "src": src_i, "tgt": tgt_i,
                "k_src": self.subnets[src_i]["k"],
                "H_src": self.subnets[src_i]["H"],
                "delays": delays,
                "W": W, "scale": float(pr.scale),
                "src_cvar": int(np.asarray(pr.source_cvar).ravel()[0]),
                "tgt_cvar": int(np.asarray(pr.target_cvar).ravel()[0]),
            })

    @staticmethod
    def _all_projections(network_set):
        if isinstance(network_set, NetworkSet):
            out = []
            for sn in network_set.subnets:
                out.extend(sn.projections or [])
            out.extend(network_set.projections or [])
            return out
        return []  # a single Subnetwork: no projections

    # -- model dynamics (float64 evaluation, float32 result) ----------------

    def _dfun(self, sn, node, c):
        p = sn["params"]
        x = sn["state"][:, node].astype(np.float64)
        if sn["mkind"] == "mpr":
            tau = p["tau"]
            r, V = x
            dr = 1.0 / tau * (p["Delta"] / (math.pi * tau) + 2.0 * V * r)
            dV = 1.0 / tau * (
                V * V - math.pi * math.pi * tau * tau * r * r
                + p["eta"] + p["J"] * tau * r + p["I"]
                + p["cr"] * c[0] + p["cv"] * c[1])
            return np.asarray([dr, dV], dtype=np.float32)
        gamma = p["gamma"]
        dx = gamma * x[0] + c[0]
        return np.asarray([dx], dtype=np.float32)

    def _clamp(self, sn, state):
        out = state.copy()
        for v, lo in sn["lo"].items():
            out[v] = np.maximum(out[v], lo)
        return out

    def _apply_coupling(self, t):
        for pr in self.projections:
            src, tgt = self.subnets[pr["src"]], self.subnets[pr["tgt"]]
            k = pr["k_src"]; H = pr["H_src"]
            cv = pr["src_cvar"]
            n_tgt = tgt["n_nodes"]
            n_src = src["n_nodes"]
            for j in range(n_tgt):
                wsum = np.float32(0.0)
                for i in range(n_src):
                    w = pr["W"][j, i]
                    if w == 0.0:
                        continue
                    d = int(pr["delays"][j, i])
                    if pr["src"] == pr["tgt"]:
                        # intra-subnet projection (decision 3): exact
                        # single-step read (t // k) - 1 - d, never
                        # interpolated, at every master tick
                        i0 = t // k - 1 - d
                        s0 = i0 % H
                        x = src["buf"][cv, i, s0]
                    else:
                        # pinned inter read rule (decisions 1/3):
                        # tau = (t-1)/k - d, i0 = floor(tau),
                        # alpha = frac(tau) = ((t-1) mod k)/k; a zero-delay
                        # edge has i1 = m+1 (not pushed yet) so alpha is
                        # zeroed and the value holds x0 (zero-order hold)
                        i0 = (t - 1) // k - d
                        s0 = i0 % H
                        s1 = (i0 + 1) % H
                        x0 = src["buf"][cv, i, s0]
                        x1 = src["buf"][cv, i, s1]
                        if d >= 1:
                            alpha = np.float32((t - 1) % k) / np.float32(k)
                        else:
                            alpha = np.float32(0.0)
                        x = x0 + alpha * (x1 - x0)
                    wsum = wsum + np.float32(w) * x
                wsum = np.float32(pr["scale"]) * wsum
                tgt["c"][pr["tgt_cvar"], j] += wsum

    def run(self, nstep, chunk_size=1, monitors=None):
        """Return per-subnet (times, tavg, ctavg) on the per-sample contract.

        The backends emit per-SAMPLE arrays of shape ``(nstep, n_svar,
        n_nodes, n_modes)`` (tavg) and ``(nstep, n_cvar, n_nodes, n_modes)``
        (ctavg) with times ``t * dt0`` on the master grid; the naive oracle
        mirrors that shape exactly (append a trailing modes axis of size 1).
        """
        del monitors
        cs = max(1, int(chunk_size) if chunk_size else 1)
        n_chunks = (nstep + cs - 1) // cs
        ts = float(np.float32(self.dt0))
        out = []
        for sn in self.subnets:
            out.append([
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,) + (sn["n_svar"], sn["n_nodes"], 1),
                         dtype=np.float32),
                np.zeros((0,) + (sn["n_cvar"], sn["n_nodes"], 1),
                         dtype=np.float32),
            ])
        for ch in range(n_chunks):
            start = ch * cs
            end = min(nstep, start + cs)
            cnt = 0
            tacc = [np.zeros((sn["n_svar"], sn["n_nodes"]), dtype=np.float32)
                    for sn in self.subnets]
            cacc = [np.zeros((sn["n_cvar"], sn["n_nodes"]), dtype=np.float32)
                    for sn in self.subnets]
            for t in range(start + 1, end + 1):
                for sn in self.subnets:
                    sn["c"][:] = np.float32(0.0)
                self._apply_coupling(t)
                for sn in self.subnets:
                    cacc[self.subnets.index(sn)] += sn["c"]
                self._integrate(t)
                for sn in self.subnets:
                    tacc[self.subnets.index(sn)] += sn["state"]
                cnt += 1
            # chunk midpoint in master-grid seconds, matching the nb template.
            mid_t = (start + 1 + end) * 0.5 * ts
            for si, sn in enumerate(self.subnets):
                out[si][0] = np.concatenate([
                    out[si][0],
                    np.asarray([mid_t], dtype=np.float64)])
                out[si][1] = np.concatenate([
                    out[si][1],
                    (tacc[si] / np.float32(cnt))[..., np.newaxis][np.newaxis]])
                out[si][2] = np.concatenate([
                    out[si][2],
                    (cacc[si] / np.float32(cnt))[..., np.newaxis][np.newaxis]])
        return out

    def _integrate(self, t):
        for si, sn in enumerate(self.subnets):
            if t % sn["k"] != 0:
                continue
            dt = np.float32(sn["dt"])
            c = sn["c"]
            for node in range(sn["n_nodes"]):
                # Heun: k1 at the current state; predict an intermediate
                # state x1 = x + dt*k1 (clamped); evaluate k2 at x1; then
                # final x = x + dt/2*(k1+k2) (clamped).  _dfun reads the
                # node state out of sn["state"], so stage x1 in place.
                state0 = sn["state"][:, node].astype(np.float32)
                k1 = self._dfun(sn, node, c[:, node])
                sn["state"][:, node] = self._clamp(
                    sn, state0 + dt * k1).astype(np.float32)
                k2 = self._dfun(sn, node, c[:, node])
                sn["state"][:, node] = self._clamp(
                    sn, state0 + dt * np.float32(0.5) * (k1 + k2)).astype(
                        np.float32)
            # push into the history ring (own slot = own step count mod H)
            sn["buf"][:, :, (t // sn["k"]) % sn["H"]] = sn["state"]


def test_accepts_integer_multiple_dts():
    ns = _coupled_net(0.01, 0.02)
    cpp = CppBackend().compile(ns)
    assert cpp is not None


def test_rejects_non_integer_multiple_dt():
    A = _mpr_subnetwork("A", 0.01)
    B = _mpr_subnetwork("B", 0.015)  # 1.5 master ticks: invalid
    ns = NetworkSet(subnets=[A, B], projections=[
        _projection(A, B, 0.01, delay_steps=0)])
    ns.configure()
    with pytest.raises(ValueError, match="[Ii]nteger multiple|master tick"):
        CppBackend().compile(ns)


@pytest.mark.parametrize("ratio_msg,dts", [
    ("2:1", (0.01, 0.02)),
    ("1:2", (0.02, 0.01)),
    ("4:1", (0.005, 0.02)),
    ("1:4", (0.02, 0.005)),
    ("1:1 control", (0.01, 0.01)),
])
def test_cpp_matches_oracle_ratios(ratio_msg, dts):
    del ratio_msg
    nstep = 48
    ns = _coupled_net(dts[0], dts[1], delay_steps=1, scale=0.01)
    naive = _NaiveMultiDtOracle(ns).run(nstep, chunk_size=1)
    cpp_out = CppBackend().compile(ns).run(nstep)
    _assert_parity(naive, cpp_out)
    for _, data, _ in naive:
        assert np.isfinite(data).all()
    for _, data, _ in cpp_out:
        assert np.isfinite(data).all()


def test_degenerate_k1_golden_sums():
    """k=1 degenerate gate: outputs match the golden sum and naive oracle."""
    A = _mpr_subnetwork("A", 0.01, nnodes=2)
    B = _mpr_subnetwork("B", 0.01, nnodes=2)
    ns = NetworkSet(subnets=[A, B], projections=[])
    ns.configure()
    naive = _NaiveMultiDtOracle(ns).run(10, chunk_size=1)
    cpp = CppBackend().run_network(ns, 10)
    assert abs(float(np.asarray(cpp[0][1]).sum()) - (-4.9287872314453125)) <= 1e-5
    _assert_parity(naive, cpp)


@pytest.mark.parametrize("dts", [(0.01, 0.02), (0.02, 0.01), (0.01, 0.01)])
def test_naive_oracle_matches_cpp(dts):
    """Independent naive oracle vs CppBackend at the same tolerance."""
    nstep = 48
    ns = _coupled_net(dts[0], dts[1], delay_steps=1, scale=0.01)
    cpp = CppBackend().compile(ns).run(nstep)
    naive = _NaiveMultiDtOracle(ns).run(nstep, chunk_size=1)
    _assert_parity(naive, cpp)


def _linear_ramp_net(dt_src, dt_tgt, delay_steps, scale=0.5, nnodes=2):
    """Slow Linear source (constant stim drive, gamma=0 => exact linear ramp)
    projecting into a faster target; BOTH backends must agree bit-for-bit and
    match the analytic interpolation of the ramp."""
    A = _linear_subnetwork("A", dt_src, nnodes=nnodes, gamma=0.0)
    # simulation_length only drives Stim.configure (dt + pattern time
    # vector); the constant amplitude makes the value length-independent
    stim = constant_stim(A, amplitude=1.0, target_node=0, target_cvar=0,
                         simulation_length=1.0)
    A.stimuli = [stim]
    A.configure()
    B = _linear_subnetwork("B", dt_tgt, nnodes=1, gamma=0.0)
    B.configure()
    W = np.zeros((1, nnodes), np.float32)
    W[0, 0] = 1.0
    proj = InterProjection(
        source=A, target=B,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(W),
        lengths=sp.csr_matrix(W * (delay_steps * dt_src)),
        cfun=LinearCfun(), scale=scale, cv=1.0, dt=dt_src,
    )
    ns = NetworkSet(subnets=[A, B], projections=[proj])
    ns.configure()
    return ns


def _analytic_ramp_coupling(ns, dt0, dt_src, delay_steps, scale, nstep):
    """Expected per-tick coupling into B under the PINNED read semantics
    (documented in ``tvb/simulator/backend/cpp/README.md``, "Multi-dt execution semantics"), which for the linear ramp are
    closed-form:

    * read position in source-step units: tau = (t-1)/k_src - delay
      (t = 1-based master tick, k_src = dt_src/dt0);
    * tau < 0: the IC-prefilled ring slots hold the ramp's initial value
      0 (decision 4) — no extrapolation below the initial state;
    * delay == 0: i1 = m+1 is never pushed, so alpha is zeroed (decision 3
      clamp) and the value is the zero-order hold x(floor(tau)) — the
      staircase between source pushes, NOT the interpolated ramp;
    * delay >= 1 and tau >= 0: both bracketing samples are pushed, and for
      the linear ramp the interpolation x(i0) + alpha*(x(i0+1)-x(i0)) is
      exact: the value is the ramp at tau source steps, tau*dt_src.

    The source ramp (constant stim drive, gamma=0) is Euler-exact:
    x(step s) = s * dt_src.
    """
    k = max(1, int(round(dt_src / dt0)))
    expected = []
    for t in range(1, nstep + 1):
        tau = (t - 1) / k - delay_steps
        if tau < 0:
            val = 0.0
        elif delay_steps == 0:
            val = math.floor(tau) * dt_src
        else:
            val = tau * dt_src
        expected.append(scale * val)
    return np.asarray(expected, dtype=np.float64)


@pytest.mark.parametrize("dt_src,dt_tgt,delay_steps", [
    (0.02, 0.01, 0),   # fast target, zero delay: ZOH staircase (decision 3)
    (0.04, 0.01, 0),   # fast target, zero delay: ZOH at quarter steps
    (0.02, 0.01, 1),   # fast target with one source-step delay
    (0.01, 0.02, 0),   # slow target: aligned reads only (alpha=0)
    (0.01, 0.02, 2),   # slow target, delayed aligned reads
])
def test_linear_ramp_interpolation_bitexact(dt_src, dt_tgt, delay_steps):
    nstep = 32
    dt0 = min(dt_src, dt_tgt)
    scale = 0.5
    ns = _linear_ramp_net(dt_src, dt_tgt, delay_steps, scale=scale)
    cpp = CppBackend().compile(ns).run(nstep)
    # analytic check: target coupling equals the ramp sampled at the pinned
    # read position (linear => interpolation exact)
    expected = _analytic_ramp_coupling(ns, dt0, dt_src, delay_steps, scale,
                                       nstep)
    got = np.asarray(cpp[1][2])[:, 0, 0, 0]      # (T,) coupling, node 0
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
    # target state also matches exact Euler integration of the pinned coupling
    k_tgt = max(1, int(round(dt_tgt / dt0)))
    expected_state = []
    val = 0.0
    for t in range(1, nstep + 1):
        if t % k_tgt == 0:
            val += dt_tgt * expected[t - 1]
        expected_state.append(val)
    got_state = np.asarray(cpp[1][1])[:, 0, 0, 0]
    np.testing.assert_allclose(got_state, expected_state, rtol=1e-5, atol=1e-6)


def _slow_intra_net(delay_steps, nnodes=3):
    """A k=2 subnetwork with a delayed intra-subnet projection, next to a
    k=1 subnet that sets the master clock (dt0 = 0.01)."""
    A = _mpr_subnetwork("A", 0.01, nnodes=2)
    B = _mpr_subnetwork("B", 0.02, nnodes=nnodes)
    rng = np.random.RandomState(3)
    W = np.zeros((nnodes, nnodes), np.float32)
    for i in range(nnodes):
        for j in range(nnodes):
            if i != j and rng.rand() < 0.8:
                W[i, j] = rng.rand() * 0.5
    intra = IntraProjection(
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(W),
        lengths=sp.csr_matrix((W != 0) * float(delay_steps * 0.02)),
        cv=1.0, dt=0.02, scale=0.05,
    )
    B.projections = [intra]
    B.configure()
    ns = NetworkSet(subnets=[A, B], projections=[])
    ns.configure()
    return ns


@pytest.mark.parametrize("delay_steps", [0, 1, 2])
def test_slow_intra_exact_read(delay_steps):
    """Intra-subnet projections never interpolate (decision 3): at master
    tick t the read is the exact source step (t // k) - 1 - delay — e.g. at
    an integration tick of a k=2 subnet with delay 1, step t/2 - 1, NOT the
    alpha=0.5 blend of steps t/2-1 and t/2 that the inter rule would give.
    The independent naive oracle (which implements the pinned intra rule)
    confirms the semantics."""
    nstep = 40
    ns = _slow_intra_net(delay_steps)
    cpp_out = CppBackend().compile(ns).run(nstep)
    naive = _NaiveMultiDtOracle(ns).run(nstep, chunk_size=1)
    _assert_parity(naive, cpp_out)


def test_stochastic_parity_2to1():
    """Stochastic multi-dt (2:1) is repeatable on reseed, varies with seed,
    and matches across split/resume at an odd master tick."""
    nstep, split = 40, 19

    def _build(seed=99):
        A = _mpr_subnetwork("A", 0.01, integrator_cls=HeunStochastic)
        B = _mpr_subnetwork("B", 0.02, integrator_cls=HeunStochastic)
        proj = _projection(A, B, 0.01, delay_steps=1, scale=0.01, seed=7)
        for sn in (A, B):
            sn.scheme.noise = Additive(nsig=np.array([1e-3, 1e-3]),
                                       noise_seed=seed)
        ns = NetworkSet(subnets=[A, B], projections=[proj])
        ns.configure()
        return ns

    ns1 = _build(seed=99)
    cpp1 = CppBackend().compile(ns1)
    out1 = cpp1.run(nstep)

    ns2 = _build(seed=99)
    cpp2 = CppBackend().compile(ns2)
    p1, snap = cpp2.run(split, return_snapshot=True)
    p2 = cpp2.resume(snap, nstep - split)

    for (t_c, d_c, c_c), (t1, d1, c1), (t2, d2, c2) in zip(out1, p1, p2):
        assert np.isfinite(d_c).all()
        np.testing.assert_allclose(np.concatenate([t1, t2]), t_c, rtol=0, atol=0)
        assert np.array_equal(np.concatenate([d1, d2], axis=0), d_c)
        assert np.array_equal(np.concatenate([c1, c2], axis=0), c_c)

    ns_diff = _build(seed=100)
    out_diff = CppBackend().compile(ns_diff).run(nstep)
    assert not np.allclose(out_diff[0][1], out1[0][1])
    assert not np.allclose(out_diff[1][1], out1[1][1])


def test_raw_hold_values_slow_subnet():
    """Raw (chunk_size=1): a slow subnet's state holds between its own
    integration ticks, matching the naive oracle."""
    nstep = 20
    ns = _coupled_net(0.01, 0.02, delay_steps=0, scale=0.01)
    naive = _NaiveMultiDtOracle(ns).run(nstep, chunk_size=1)
    cpp_out = CppBackend().compile(ns).run(nstep, chunk_size=1, monitors=[Raw()])
    assert len(cpp_out) == 1  # one monitor
    cpp_data = cpp_out[0]
    assert len(cpp_data) == 2  # per-subnet
    (t_nv, d_nv, _), (t_cp, d_cp) = naive[1], cpp_data[1]
    np.testing.assert_allclose(t_nv, t_cp, rtol=0, atol=0)
    np.testing.assert_allclose(d_cp, d_nv, rtol=RTOL, atol=ATOL)
    # B integrates on even master ticks (t=2,4,...): off ticks (odd t with
    # index tt = t-1 even) hold the previous sample
    d = np.asarray(d_cp)[:, :, :, 0]
    for tt in range(2, d.shape[0], 2):
        assert np.array_equal(d[tt], d[tt - 1]), (
            f"B state must hold on off-tick index {tt}")


def test_temporal_average_parity():
    nstep = 64
    ns = _coupled_net(0.01, 0.02, delay_steps=1, scale=0.01)
    mon = TemporalAverage(period=0.08)  # 8 master ticks at dt0=0.01
    naive = _NaiveMultiDtOracle(ns).run(nstep, chunk_size=1)
    cpp_out = CppBackend().compile(ns).run(nstep, monitors=[mon])
    cpp_m = cpp_out[0]
    assert len(cpp_m) == 2
    for (_, d_nv, _), (t_cp, d_cp) in zip(naive, cpp_m):
        # 8-step complete-window averages from the naive oracle
        ref_d = d_nv.reshape(nstep // 8, 8, *d_nv.shape[1:]).mean(axis=1)
        ref_t = (np.arange(8, nstep + 1, 8) - 4.0) * 0.01
        np.testing.assert_allclose(t_cp, ref_t, rtol=1e-5, atol=1e-6)
        assert d_cp.shape == ref_d.shape
        np.testing.assert_allclose(d_cp, ref_d, rtol=RTOL, atol=ATOL)


def test_subsample_master_grid():
    nstep = 40
    ns = _coupled_net(0.01, 0.02, delay_steps=1, scale=0.01)
    mon = SubSample(period=0.05)  # every 5 master ticks
    naive = _NaiveMultiDtOracle(ns).run(nstep, chunk_size=1)
    cpp_out = CppBackend().compile(ns).run(nstep, chunk_size=1, monitors=[mon])
    cpp_m = cpp_out[0]
    assert len(cpp_m) == 2
    idx = np.arange(4, nstep, 5)
    for (t_nv, d_nv, _), (t_cp, d_cp) in zip(naive, cpp_m):
        np.testing.assert_allclose(t_cp, t_nv[idx], rtol=1e-6, atol=1e-7)
        assert d_cp.shape == d_nv[idx].shape
        np.testing.assert_allclose(d_cp, d_nv[idx], rtol=RTOL, atol=ATOL)


def test_stimulus_master_grid_parity():
    """Stimulus on the slow subnet evaluates on the master dt0 grid (decision 7)."""
    nstep = 30
    A = _mpr_subnetwork("A", 0.01, nnodes=3)
    B = _mpr_subnetwork("B", 0.02, nnodes=3)
    stim = constant_stim(B, amplitude=0.7, target_node=None, target_cvar=0,
                         simulation_length=1.0)
    B.stimuli = [stim]
    B.configure()
    proj = _projection(A, B, 0.01, delay_steps=1, scale=0.01, seed=7)
    ns = NetworkSet(subnets=[A, B], projections=[proj])
    ns.configure()
    cpp_out = CppBackend().compile(ns).run(nstep)

    # Compare stimulated vs unstimulated: B's ctavg differs by +0.7 on every master tick
    ns_no_stim = _coupled_net(0.01, 0.02, delay_steps=1, scale=0.01, bidirectional=False)
    no_stim_out = CppBackend().compile(ns_no_stim).run(nstep)
    assert not np.array_equal(cpp_out[1][1], no_stim_out[1][1])
    np.testing.assert_allclose(
        cpp_out[1][2][:, 0] - no_stim_out[1][2][:, 0], 0.7, rtol=1e-4, atol=1e-5
    )


def test_sweep_stimulus_master_grid():
    """Multi-dt sweep with time-varying pulse stimulus on slow subnet matches single runs."""
    from tvb.simulator.mosaic.stimulus_utils import pulse_stim

    nstep = 40

    def build(scale):
        a = _mpr_subnetwork("A", 0.01, nnodes=2)
        b = _mpr_subnetwork("B", 0.02, nnodes=2)
        stim = pulse_stim(b, amplitude=1.0, onset=0.05, period=0.2,
                          pulse_width=0.05, target_node=0, target_cvar=0,
                          simulation_length=0.5)
        b.stimuli = [stim]
        b.configure()
        proj = _projection(a, b, 0.01, delay_steps=1, scale=1.0)
        proj.cfun = LinearCfun(a=np.array([scale]))
        ns = NetworkSet(subnets=[a, b], projections=[proj])
        ns.configure()
        return ns

    values = np.array([0.01, 0.05], np.float32)
    backend = CppBackend()
    res = backend.sweep(build(float(values[0])),
                        {"coupling_scale": values}, nstep=nstep,
                        n_workers=2)
    for k, v in enumerate(values):
        single = backend.run_network(build(float(v)), nstep)[1][1]
        np.testing.assert_allclose(res.tavg["B"][k], single,
                                   rtol=1e-4, atol=1e-5,
                                   err_msg="sweep disagrees with the "
                                           "single-run stimulus timing")


def _mergeable_net(equal_dt):
    nA, nB = 3, 2
    dt = 0.01 if equal_dt else (0.01, 0.02)
    A = _mpr_subnetwork("A", dt[0] if isinstance(dt, tuple) else dt,
                        nnodes=nA, node_indices=np.arange(nA))
    B = _mpr_subnetwork("B", dt[1] if isinstance(dt, tuple) else dt,
                        nnodes=nB, node_indices=nA + np.arange(nB))
    ns = NetworkSet(subnets=[A, B], projections=[])
    ns.configure()
    return ns


def test_merge_guard_requires_equal_dt():
    from tvb.simulator.backend.mosaic_common import _can_merge_subnets

    nstep = 8
    mon = GlobalAverage(period=0.02)
    ns_diff = _mergeable_net(equal_dt=False)
    ns_eq = _mergeable_net(equal_dt=True)
    backend = CppBackend()
    assert not _can_merge_subnets(backend.compile(ns_diff)._analysis.subnets)
    assert _can_merge_subnets(backend.compile(ns_eq)._analysis.subnets)

    cpp_diff = backend.compile(ns_diff).run(nstep, monitors=[mon])
    # Eligible GlobalAverage stages one gathered C++ window stream.
    assert len(cpp_diff[0]) == 1

    cpp_eq = backend.compile(ns_eq).run(nstep, monitors=[mon])
    assert len(cpp_eq[0]) == 1


def test_resume_split_matches_continuous_oracle():
    """Splitting a 2:1 multi-dt run at an arbitrary master tick (incl. odd)
    reproduces the continuous run bit-for-bit (phase derives from t_abs)."""
    nstep = 48
    split = 25  # odd: subnet B (k=2) is mid-period at the split
    ns = _coupled_net(0.01, 0.02, delay_steps=2, scale=0.01)
    cpp = CppBackend().compile(ns)
    cont, _ = cpp.run(nstep, return_snapshot=True)

    cpp2 = CppBackend().compile(ns)
    _, snap1 = cpp2.run(split, return_snapshot=True)
    res = cpp2.resume(snap1, nstep - split)

    assert len(res) == len(cont) == 2
    for (t_c, d_c, c_c), (t_r, d_r, c_r) in zip(cont, res):
        np.testing.assert_allclose(t_r, t_c[split:], rtol=0, atol=0)
        assert d_r.shape == d_c[split:].shape
        assert c_r.shape == c_c[split:].shape
        assert np.array_equal(d_r, d_c[split:]), "resume data diverged"
        assert np.array_equal(c_r, c_c[split:]), "resume ctavg diverged"


def test_cpp_topology_cache_key_includes_dt_vector():
    """Decision 12: the cpp compiled-network hash embeds each
    subnet's dt and K, so a dt-vector change invalidates the C++ kernel cache
    while topologically identical networks (same dt vector) keep one hash."""
    cpp = CppBackend()
    keys, dtks = [], []
    for dts in [(0.01, 0.01), (0.01, 0.02), (0.02, 0.01)]:
        ns = _coupled_net(dts[0], dts[1], delay_steps=1, scale=0.01)
        compiled = cpp.compile(ns)
        keys.append(int(compiled._compiled_net.network_hash))
        dtks.append([(float(sn.dt), int(sn.K)) for sn in compiled._compiled_net.subnets])
    assert keys[0] != keys[1], "cpp network_hash must cover the dt vector"
    assert keys[1] != keys[2], "cpp network_hash must cover the dt vector"
    # the differing key material is the per-subnet dt/K pair
    assert dtks[0] == [(0.01, 1), (0.01, 1)]
    assert dtks[1] == [(0.01, 1), (0.02, 2)]
    assert dtks[2] == [(0.02, 2), (0.01, 1)]
    assert len({tuple(d) for d in dtks}) == 3
    # identical topologies (identical dt vectors) keep the same hash
    ns_again = _coupled_net(0.01, 0.02, delay_steps=1, scale=0.01)
    assert int(cpp.compile(ns_again)._compiled_net.network_hash) == keys[1]


@pytest.mark.parametrize("projection_kind", ["inter", "intra"])
@pytest.mark.parametrize("source_dt,target_dt,projection_dt,valid", [
    pytest.param(0.02, 0.01, 0.02, True, id="slow-source-clock"),
    pytest.param(0.01, 0.02, 0.01, True, id="fast-source-clock"),
    pytest.param(0.02, 0.01, 0.01, False, id="wrong-master-clock"),
    pytest.param(0.01, 0.02, 0.02, False, id="wrong-target-clock"),
    pytest.param(0.02, 0.01, None, True, id="unspecified"),
    pytest.param(0.01, 0.02, 0.01 * (1 + 1e-10), True, id="clock-tolerance"),
])
def test_projection_dt_matches_source_clock(
        projection_kind, source_dt, target_dt, projection_dt, valid):
    """Delay units follow the source, not the target or the master clock."""
    src = _mpr_subnetwork("source", source_dt)
    tgt = _mpr_subnetwork("target", target_dt)
    kwargs = dict(source_cvar=np.array([0]), target_cvar=np.array([0]),
                  weights=sp.csr_matrix(np.eye(3)),
                  lengths=sp.csr_matrix(np.eye(3) * source_dt),
                  cv=1.0, dt=source_dt if projection_dt is None else projection_dt)
    if projection_kind == "inter":
        projection = InterProjection(source=src, target=tgt, **kwargs)
        inter_projections = [projection]
    else:
        projection = IntraProjection(**kwargs)
        src.projections = [projection]
        src.configure()
        inter_projections = []
    net = NetworkSet(subnets=[src, tgt], projections=inter_projections)
    net.configure()
    if projection_dt is None:
        # Exercise the backend's unspecified-dt policy without asking the
        # projection constructor to quantize nonzero lengths without a dt.
        projection.dt = None
    original_delays = projection.idelays.copy()
    backend = CppBackend()
    if valid:
        assert backend.compile(net, eager=False) is not None
        np.testing.assert_array_equal(projection.idelays, original_delays)
        assert projection.dt == projection_dt
    else:
        with pytest.raises(ValueError, match="Projection dt=.*source subnetwork 'source'"):
            backend.compile(net, eager=False)



# ===========================================================================
# IR multi-rate rules, intra/inter ordering & checkpoint resume
# ===========================================================================


def test_multirate_fast_to_slow_and_slow_to_fast_ir():
    dt_fast = 0.05
    dt_slow = 0.10
    nstep = 100

    m_fast = models.Linear(gamma=np.array([-0.4]))
    m_fast.configure()
    sn_fast = Subnetwork(
        name="fast",
        model=m_fast,
        scheme=integrators.HeunDeterministic(dt=dt_fast),
        nnodes=3,
        node_indices=np.array([0, 1, 2], dtype=np.int64),
    )

    m_slow = models.Linear(gamma=np.array([-0.3]))
    m_slow.configure()
    sn_slow = Subnetwork(
        name="slow",
        model=m_slow,
        scheme=integrators.HeunDeterministic(dt=dt_slow),
        nnodes=2,
        node_indices=np.array([3, 4], dtype=np.int64),
    )

    # Intra projections with nonzero delays.
    w_ff = np.array(
        [[0.0, 0.2, 0.1], [0.15, 0.0, 0.25], [0.3, 0.05, 0.0]], dtype=np.float32
    )
    l_ff = np.array(
        [[0.0, 1.0, 2.0], [0.0, 0.0, 1.0], [2.0, 0.0, 0.0]], dtype=np.float32
    ) * dt_fast
    sn_fast.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_ff),
            lengths=sp.csr_matrix(l_ff),
            cfun=mosaic_coupling.Linear(a=0.4, b=0.0),
            scale=1.0,
            cv=1.0,
            dt=dt_fast,
        )
    ]
    sn_fast.configure()

    w_ss = np.array([[0.0, 0.3], [0.2, 0.0]], dtype=np.float32)
    l_ss = np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float32) * dt_slow
    sn_slow.projections = [
        IntraProjection(
            source_cvar=np.array([0], dtype=np.int_),
            target_cvar=np.array([0], dtype=np.int_),
            weights=sp.csr_matrix(w_ss),
            lengths=sp.csr_matrix(l_ss),
            cfun=mosaic_coupling.Linear(a=0.35, b=0.0),
            scale=1.0,
            cv=1.0,
            dt=dt_slow,
        )
    ]
    sn_slow.configure()

    # Asymmetric bidirectional inter-projections (fast -> slow and slow -> fast).
    w_f2s = np.array([[0.4, 0.15, 0.25], [0.1, 0.5, 0.2]], dtype=np.float32)
    l_f2s = np.array([[0.0, 1.0, 2.0], [2.0, 0.0, 1.0]], dtype=np.float32) * dt_fast
    p_f2s = InterProjection(
        source=sn_fast,
        target=sn_slow,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_f2s),
        lengths=sp.csr_matrix(l_f2s),
        cfun=mosaic_coupling.Linear(a=0.5, b=0.01),
        scale=1.0,
        cv=1.0,
        dt=dt_fast,
    )

    w_s2f = np.array([[0.3, 0.2], [0.1, 0.45], [0.25, 0.35]], dtype=np.float32)
    l_s2f = np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 2.0]], dtype=np.float32) * dt_slow
    p_s2f = InterProjection(
        source=sn_slow,
        target=sn_fast,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w_s2f),
        lengths=sp.csr_matrix(l_s2f),
        cfun=mosaic_coupling.Linear(a=0.45, b=-0.02),
        scale=1.0,
        cv=1.0,
        dt=dt_slow,
    )

    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[p_f2s, p_s2f])
    ns.configure()

    x0_fast = np.array([[[0.5], [-0.3], [0.9]]], dtype=np.float32)
    x0_slow = np.array([[[-0.7], [0.4]]], dtype=np.float32)
    x0s = [x0_fast.copy(), x0_slow.copy()]

    # Reference: existing CppBackend.
    cpp_out = CppBackend().compile(ns).run(
        nstep, chunk_size=1, initial_states=x0s, monitors=[monitors.Raw()]
    )
    assert len(cpp_out) == 1
    assert len(cpp_out[0]) == 2
    (t_cpp_fast, d_cpp_fast), (t_cpp_slow, d_cpp_slow) = cpp_out[0]

    # Global Raw via IR adapter (master clock, gathered across node_indices).
    # UnifiedV2 (default) uses exact double dt0; MosaicLegacy quantizes via float64(float32(dt0)) (Rule 10).
    ir_global = run_mosaic_slice(
        ns, nstep=nstep, initial_states=x0s, monitors=[monitors.Raw()]
    )
    assert len(ir_global) == 1
    t_ir_g, d_ir_g = ir_global[0]
    assert d_ir_g.shape == (nstep, 1, 5, 1)
    np.testing.assert_allclose(t_ir_g, np.arange(1, nstep + 1) * dt_fast, rtol=0, atol=1e-12)
    ir_global_leg = run_mosaic_slice(
        ns, nstep=nstep, initial_states=x0s, monitors=[monitors.Raw()],
        profile=ir.ScientificProfile.MosaicLegacy,
    )
    np.testing.assert_allclose(
        ir_global_leg[0][0], np.arange(1, nstep + 1) * float(np.float32(dt_fast)), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(d_ir_g[:, :, :3, :], d_cpp_fast, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(d_ir_g[:, :, 3:, :], d_cpp_slow, rtol=1e-5, atol=1e-6)

    # Slow subnet holds on off-ticks in global Raw.
    for tt in range(2, nstep, 2):
        np.testing.assert_array_equal(d_ir_g[tt, :, 3:, :], d_ir_g[tt - 1, :, 3:, :])

    # Local Raw via IR adapter (monitors=None => per-subnet cadence).
    ir_local = run_mosaic_slice(ns, nstep=nstep, initial_states=x0s, monitors=None)
    assert len(ir_local) == 2
    (t_loc_f, d_loc_f), (t_loc_s, d_loc_s) = ir_local
    assert d_loc_f.shape == (nstep, 1, 3, 1)
    assert d_loc_s.shape == (nstep // 2, 1, 2, 1)
    np.testing.assert_allclose(t_loc_f, np.arange(1, nstep + 1) * dt_fast, rtol=0, atol=1e-12)
    np.testing.assert_allclose(t_loc_s, np.arange(1, nstep // 2 + 1) * dt_slow, rtol=0, atol=1e-12)
    np.testing.assert_allclose(d_loc_f, d_cpp_fast, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(d_loc_s, d_cpp_slow[1::2], rtol=1e-5, atol=1e-6)


def _m4_make_linear_subnet(
    name: str,
    *,
    dt: float,
    nnodes: int,
    gamma: float = -0.2,
    node_indices=None,
    integrator_cls=integrators.HeunDeterministic,
    stochastic_seed: int | None = None,
    nsig: float = 0.02,
    intra_weights: np.ndarray | None = None,
    intra_delay_steps: np.ndarray | None = None,
    intra_a: float = 0.05,
) -> Subnetwork:
    model = models.Linear(gamma=np.array([float(gamma)]))
    model.configure()
    if stochastic_seed is not None:
        nz = noise.Additive(nsig=np.array([float(nsig)]), noise_seed=int(stochastic_seed))
        scheme = integrators.HeunStochastic(dt=float(dt), noise=nz)
    else:
        scheme = integrator_cls(dt=float(dt))
    sn = Subnetwork(
        name=name,
        model=model,
        scheme=scheme,
        nnodes=int(nnodes),
        node_indices=(
            np.asarray(node_indices, dtype=np.int64)
            if node_indices is not None
            else None
        ),
    )
    if intra_weights is not None:
        w = np.asarray(intra_weights, dtype=np.float32)
        if intra_delay_steps is not None:
            l = np.asarray(intra_delay_steps, dtype=np.float32) * float(dt)
        else:
            l = (w != 0).astype(np.float32) * float(dt)
        sn.projections = [
            IntraProjection(
                source_cvar=np.array([0], dtype=np.int_),
                target_cvar=np.array([0], dtype=np.int_),
                weights=sp.csr_matrix(w),
                lengths=sp.csr_matrix(l),
                cfun=mosaic_coupling.Linear(a=np.array([float(intra_a)]), b=np.array([0.0])),
                scale=1.0,
                cv=1.0,
                dt=float(dt),
            )
        ]
    sn.configure()
    return sn


def _m4_make_inter_proj(
    src: Subnetwork,
    tgt: Subnetwork,
    weights: np.ndarray,
    delay_steps: np.ndarray,
    *,
    a: float = 0.2,
    b: float = 0.0,
    scale: float = 1.0,
) -> InterProjection:
    src_dt = float(src.scheme.dt)
    w = np.asarray(weights, dtype=np.float32)
    l = np.asarray(delay_steps, dtype=np.float32) * src_dt
    return InterProjection(
        source=src,
        target=tgt,
        source_cvar=np.array([0], dtype=np.int_),
        target_cvar=np.array([0], dtype=np.int_),
        weights=sp.csr_matrix(w),
        lengths=sp.csr_matrix(l),
        cfun=mosaic_coupling.Linear(a=np.array([float(a)]), b=np.array([float(b)])),
        scale=float(scale),
        cv=1.0,
        dt=src_dt,
    )


def test_multirate_rules_linear_ramp_interp_and_zoh():
    """Verify Rules 1, 3, 4, 7, 8: slow->fast (K_src=4, K_tgt=1) delayed
    linear-ramp interpolation (alpha=((t1-1)%K)/K for d>0) and zero-delay ZOH
    (alpha=0 for d==0) analytically, on IrRunner, SweepRunner, and CppBackend."""
    dt0 = 0.25
    k_slow = 4
    dt_slow = k_slow * dt0  # 1.0 ms
    nstep = 20

    # Slow source S: Linear(gamma=0) + constant stimulus 1.0 -> exact integer ramp
    # x_S = 1, 2, 3, 4, 5 at ticks t1 = 4, 8, 12, 16, 20.
    sn_s = _m4_make_linear_subnet(
        "S",
        dt=dt_slow,
        nnodes=1,
        gamma=0.0,
        integrator_cls=integrators.EulerDeterministic,
    )
    pat_const = patterns.StimuliRegion.from_weights(
        weight=np.array([1.0], dtype=np.float64),
        temporal=equations.Linear(parameters={"a": 0.0, "b": 1.0}),
    )
    sn_s.stimuli = [
        Stim(
            target=sn_s,
            stimulus=pat_const,
            target_cvar=np.array([0], dtype=np.int_),
            projection_scale=1.0,
        )
    ]
    sn_s.configure(simulation_length=nstep * dt0)

    # Fast target F: 2 nodes. Node 0 gets delayed edge (d=1), node 1 gets ZOH edge (d=0).
    sn_f = _m4_make_linear_subnet(
        "F",
        dt=dt0,
        nnodes=2,
        gamma=0.0,
        integrator_cls=integrators.EulerDeterministic,
    )
    proj_sf = _m4_make_inter_proj(
        sn_s,
        sn_f,
        weights=np.array([[1.0], [1.0]], dtype=np.float32),
        delay_steps=np.array([[1.0], [0.0]], dtype=np.float32),
        a=1.0,
        b=0.0,
        scale=1.0,
    )
    ns = NetworkSet(subnets=[sn_s, sn_f], projections=[proj_sf]).configure()

    x0s = [
        np.zeros((1, 1, 1), dtype=np.float32),
        np.zeros((1, 2, 1), dtype=np.float32),
    ]

    # Exact analytical coupling on F for master ticks t1 = 1..nstep.
    t1 = np.arange(1, nstep + 1, dtype=np.int64)
    m = (t1 - 1) // k_slow
    alpha = ((t1 - 1) % k_slow).astype(np.float32) / np.float32(k_slow)
    b0_del = np.maximum(0, m - 1).astype(np.float32)
    b1_del = m.astype(np.float32)
    expected_c_delayed = b0_del + alpha * (b1_del - b0_del)
    expected_c_zoh = m.astype(np.float32)
    expected_c = np.stack([expected_c_delayed, expected_c_zoh], axis=1)  # (nstep, 2)
    expected_x_f = np.cumsum(expected_c, axis=0, dtype=np.float64) * dt0

    ir_out = ir_adapters.run_mosaic_slice(
        ns,
        nstep,
        initial_states=x0s,
        monitors=[],
        subnet_monitors={"F": [monitors.AfferentCoupling(), monitors.Raw()]},
    )
    _, ir_c_f = ir_out[0]
    _, ir_x_f = ir_out[1]

    np.testing.assert_allclose(ir_c_f[:, 0, :, 0], expected_c, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(ir_x_f[:, 0, :, 0], expected_x_f, rtol=0.0, atol=1e-6)

    # Verify parity against CppBackend (both tavg state and ctavg coupling).
    cpp_out = CppBackend().compile(ns).run(nstep, initial_states=x0s)
    _, cpp_x_f, cpp_c_f = cpp_out[1]
    np.testing.assert_allclose(cpp_c_f[:, 0, :, 0], expected_c, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(cpp_x_f[:, 0, :, 0], expected_x_f, rtol=0.0, atol=1e-6)

    # Verify SweepRunner produces identical interpolation scaled across SIMD lanes.
    sw_res = CppBackend().sweep_ir(
        ns,
        nstep,
        {"S_to_F.scale": np.array([1.0, 2.0, 0.5], dtype=np.float32)},
        initial_states=x0s,
        width=4,
        n_threads=1,
    )
    _, sw_x_f = sw_res.monitor_outputs[1]
    np.testing.assert_allclose(sw_x_f[0, :, 0, :, 0], expected_x_f, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(sw_x_f[1, :, 0, :, 0], 2.0 * expected_x_f, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(sw_x_f[2, :, 0, :, 0], 0.5 * expected_x_f, rtol=0.0, atol=1e-6)


def test_multirate_fast_to_slow_and_intra_then_inter_order():
    """Verify Rules 2, 5, 6, 9: fast->slow (K_src=1, K_tgt=3) read-time parity,
    intra-before-inter projection ordering, and canonical global gather over
    non-contiguous node_indices ([3, 0, 4] and [1, 2])."""
    dt_fast = 0.125
    k_slow = 3
    dt_slow = k_slow * dt_fast  # 0.375 ms (exact binary float)
    nstep = 30  # 10 slow steps

    sn_f = _m4_make_linear_subnet(
        "F",
        dt=dt_fast,
        nnodes=3,
        gamma=-0.15,
        node_indices=[3, 0, 4],
        intra_weights=np.array(
            [[0.0, 0.25, 0.10], [0.15, 0.0, 0.30], [0.20, 0.05, 0.0]],
            dtype=np.float32,
        ),
        intra_delay_steps=np.array(
            [[0.0, 1.0, 2.0], [2.0, 0.0, 1.0], [1.0, 3.0, 0.0]],
            dtype=np.float32,
        ),
        intra_a=0.12,
    )
    sn_s = _m4_make_linear_subnet(
        "S",
        dt=dt_slow,
        nnodes=2,
        gamma=-0.10,
        node_indices=[1, 2],
        intra_weights=np.array([[0.0, 0.35], [0.20, 0.0]], dtype=np.float32),
        intra_delay_steps=np.array([[0.0, 1.0], [2.0, 0.0]], dtype=np.float32),
        intra_a=0.15,
    )
    p_fs = _m4_make_inter_proj(
        sn_f,
        sn_s,
        weights=np.array([[0.4, 0.2, 0.1], [0.15, 0.3, 0.25]], dtype=np.float32),
        delay_steps=np.array([[1.0, 2.0, 1.0], [2.0, 1.0, 3.0]], dtype=np.float32),
        a=0.25,
    )
    p_sf = _m4_make_inter_proj(
        sn_s,
        sn_f,
        weights=np.array([[0.2, 0.1], [0.1, 0.3], [0.25, 0.15]], dtype=np.float32),
        delay_steps=np.array([[1.0, 1.0], [1.0, 2.0], [2.0, 1.0]], dtype=np.float32),
        a=0.18,
    )
    ns = NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    x0_f = np.array([[[0.4], [-0.3], [0.6]]], dtype=np.float32)
    x0_s = np.array([[[-0.5], [0.7]]], dtype=np.float32)
    x0s = [x0_f, x0_s]

    # Rule 2: CompiledNetwork preserves all 4 projections (2 intra + 2 inter) in deterministic order.
    net_spec, _ = ir_adapters.lower_mosaic_network(ns)
    cnet = ir.compile_network(net_spec)
    assert cnet.n_projections == 4

    # Local IR runs vs CppBackend (fast->slow Rule 5 + intra/inter parity).
    ir_local = ir_adapters.run_mosaic_slice(ns, nstep, initial_states=x0s, monitors=None)
    t_f, y_f = ir_local[0]
    t_s, y_s = ir_local[1]
    assert y_f.shape == (nstep, 1, 3, 1)
    assert y_s.shape == (nstep // k_slow, 1, 2, 1)

    cpp_raw = CppBackend().compile(ns).run(nstep, initial_states=x0s)
    _, cpp_y_f, _ = cpp_raw[0]
    _, cpp_y_s, _ = cpp_raw[1]
    np.testing.assert_allclose(y_f, cpp_y_f, rtol=1e-5, atol=1e-6)
    # Slow subnet commits on active ticks t1 = 3, 6, ..., 30 (0-based indices 2, 5, ..., 29).
    np.testing.assert_allclose(y_s, cpp_y_s[k_slow - 1 :: k_slow], rtol=1e-5, atol=1e-6)

    # Global gather over non-contiguous node_indices [3, 0, 4] and [1, 2].
    ir_global = ir_adapters.run_mosaic_slice(
        ns,
        nstep,
        initial_states=x0s,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=dt_slow)],
    )
    _, g_raw = ir_global[0]
    t_gtavg, g_tavg = ir_global[1]
    assert g_raw.shape == (nstep, 1, 5, 1)
    np.testing.assert_array_equal(g_raw[:, :, [3, 0, 4], :], y_f)
    np.testing.assert_array_equal(g_raw[k_slow - 1 :: k_slow, :, [1, 2], :], y_s)
    # Rule 9: slow nodes hold previous committed value on off-ticks.
    np.testing.assert_array_equal(g_raw[0][:, [1, 2], :], x0_s)
    np.testing.assert_array_equal(g_raw[1][:, [1, 2], :], x0_s)
    np.testing.assert_array_equal(g_raw[3][:, [1, 2], :], y_s[0])

    # Global TemporalAverage matches exact 3-tick window mean and CppBackend.
    assert g_tavg.shape == (nstep // k_slow, 1, 5, 1)
    expected_tavg = g_raw.reshape(nstep // k_slow, k_slow, 1, 5, 1).mean(axis=1)
    np.testing.assert_allclose(g_tavg, expected_tavg, rtol=1e-6, atol=1e-6)
    cpp_tavg = CppBackend().compile(ns).run(
        nstep,
        initial_states=x0s,
        monitors=[monitors.TemporalAverage(period=dt_slow)],
    )[0][0]
    np.testing.assert_allclose(t_gtavg, cpp_tavg[0], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(g_tavg, cpp_tavg[1], rtol=1e-5, atol=1e-6)


def test_multirate_partial_windows_and_unequal_dt_merge_guard():
    """Verify complete-window TemporalAverage suppresses trailing partial windows
    and unequal-dt subnets enforce Rule 12 on unified SweepResult."""
    dt_fast = 0.125
    dt_slow = 0.25
    sn_f = _m4_make_linear_subnet("fast", dt=dt_fast, nnodes=2, gamma=-0.2, node_indices=[0, 1])
    sn_s = _m4_make_linear_subnet("slow", dt=dt_slow, nnodes=2, gamma=-0.15, node_indices=[2, 3])
    proj = _m4_make_inter_proj(
        sn_f,
        sn_s,
        weights=np.array([[0.3, 0.1], [0.2, 0.25]], dtype=np.float32),
        delay_steps=np.array([[1.0, 2.0], [1.0, 1.0]], dtype=np.float32),
    )
    ns_unequal = NetworkSet(subnets=[sn_f, sn_s], projections=[proj]).configure()
    x0s = [
        np.array([[[0.5], [-0.4]]], dtype=np.float32),
        np.array([[[0.2], [0.6]]], dtype=np.float32),
    ]

    # 13 master ticks with period=0.5 (istep=4): 3 complete windows (4, 8, 12),
    # trailing tick 13 is a partial window and MUST NOT be emitted.
    nstep_partial = 13
    out = ir_adapters.run_mosaic_slice(
        ns_unequal,
        nstep_partial,
        initial_states=x0s,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=0.5)],
    )
    _, y_raw = out[0]
    t_tavg, y_tavg = out[1]
    assert y_raw.shape == (13, 1, 4, 1)
    assert t_tavg.shape == (3,)
    assert y_tavg.shape == (3, 1, 4, 1)
    np.testing.assert_allclose(t_tavg, np.array([0.25, 0.75, 1.25]), rtol=0.0, atol=1e-12)
    for w in range(3):
        np.testing.assert_allclose(
            y_tavg[w], y_raw[4 * w : 4 * (w + 1)].mean(axis=0), rtol=1e-6, atol=1e-6
        )

    # Rule 12: unequal-dt SweepResult keeps merged_tavg=None by default and raises
    # ValueError when merge=True is explicitly requested.
    grid = {"fast.gamma": np.array([-0.2, -0.4], dtype=np.float32)}
    res_unequal = ir_adapters.run_ir_sweep_result(
        ns_unequal,
        20,
        grid,
        initial_states=x0s,
        width=4,
        n_threads=1,
    )
    assert isinstance(res_unequal, mosaic_common.SweepResult)
    assert res_unequal.merged_tavg is None
    assert res_unequal.tavg["fast"].shape == (2, 20, 1, 2, 1)
    assert res_unequal.tavg["slow"].shape == (2, 10, 1, 2, 1)

    with pytest.raises(ValueError, match="unequal dt"):
        ir_adapters.run_ir_sweep_result(
            ns_unequal,
            20,
            grid,
            initial_states=x0s,
            width=4,
            n_threads=1,
            merge=True,
        )

    cpp_sw = CppBackend().sweep(
        ns_unequal, grid, nstep=20, initial_states=x0s, width=4, n_workers=1
    )
    assert cpp_sw.merged_tavg is None

    # Equal-dt control: merge=True succeeds and places nodes at canonical node_indices.
    sn_a = _m4_make_linear_subnet("fast", dt=0.1, nnodes=2, gamma=-0.2, node_indices=[2, 0])
    sn_b = _m4_make_linear_subnet("slow", dt=0.1, nnodes=1, gamma=-0.15, node_indices=[1])
    p_eq = _m4_make_inter_proj(
        sn_a,
        sn_b,
        weights=np.array([[0.3, 0.2]], dtype=np.float32),
        delay_steps=np.array([[1.0, 1.0]], dtype=np.float32),
    )
    ns_equal = NetworkSet(subnets=[sn_a, sn_b], projections=[p_eq]).configure()
    x0_eq = [
        np.array([[[0.5], [-0.4]]], dtype=np.float32),
        np.array([[[0.2]]], dtype=np.float32),
    ]
    res_equal = ir_adapters.run_ir_sweep_result(
        ns_equal,
        12,
        grid,
        initial_states=x0_eq,
        width=4,
        n_threads=1,
        merge=True,
    )
    assert res_equal.merged_tavg is not None
    assert res_equal.merged_tavg.shape == (2, 12, 1, 3, 1)
    np.testing.assert_array_equal(
        res_equal.merged_tavg[:, :, :, [2, 0], :], res_equal.tavg["fast"]
    )
    np.testing.assert_array_equal(
        res_equal.merged_tavg[:, :, :, [1], :], res_equal.tavg["slow"]
    )


def test_multirate_mid_period_checkpoint_resume():
    """Verify Rule 14 & Rule 15: mid-slow-period (t_abs % K_slow != 0)
    IrCheckpoint byte round-trip matches unsplit multi-rate stochastic run
    bitwise, and cadence changes invalidate network_hash."""
    dt_fast = 0.125
    k_slow = 4
    dt_slow = k_slow * dt_fast  # 0.5 ms (exact binary float)
    n_total = 35
    n_split = 13  # 13 % 4 == 1 (mid-slow-period AND mid-TemporalAverage-window)

    def _build_mr_net(slow_dt: float):
        sn_f = _m4_make_linear_subnet(
            "fast",
            dt=dt_fast,
            nnodes=2,
            gamma=-0.2,
            node_indices=[0, 1],
            stochastic_seed=555,
            nsig=0.02,
        )
        sn_s = _m4_make_linear_subnet(
            "slow",
            dt=slow_dt,
            nnodes=1,
            gamma=-0.12,
            node_indices=[2],
            stochastic_seed=777,
            nsig=0.02,
        )
        p_fs = _m4_make_inter_proj(
            sn_f,
            sn_s,
            weights=np.array([[0.35, 0.2]], dtype=np.float32),
            delay_steps=np.array([[1.0, 2.0]], dtype=np.float32),
            a=0.25,
        )
        p_sf = _m4_make_inter_proj(
            sn_s,
            sn_f,
            weights=np.array([[0.2], [0.3]], dtype=np.float32),
            delay_steps=np.array([[1.0], [2.0]], dtype=np.float32),
            a=0.15,
        )
        return NetworkSet(subnets=[sn_f, sn_s], projections=[p_fs, p_sf]).configure()

    ns = _build_mr_net(dt_slow)
    x0s = [
        np.array([[[0.3], [-0.25]]], dtype=np.float32),
        np.array([[[0.45]]], dtype=np.float32),
    ]
    net_spec, mon_specs = ir_adapters.lower_mosaic_network(
        ns,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=dt_slow)],
        subnet_monitors={"slow": [monitors.Raw()]},
        rng_mode="philox",
    )
    cnet = ir.compile_network(net_spec)
    mplan = ir.plan_monitors(cnet, mon_specs)

    # Unsplit reference.
    r_ref = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r_ref.set_initial_state(si, x0)
    ref_out = r_ref.run(n_total)
    ref_states = [r_ref.state(si).copy() for si in range(2)]

    # Split mid-slow-period via canonical checkpoint bytes.
    r1 = ir.IrRunner(cnet, mplan)
    for si, x0 in enumerate(x0s):
        r1.set_initial_state(si, x0)
    part1 = r1.run(n_split)
    assert int(r1.t_abs) == n_split
    assert (n_split % k_slow) != 0

    blob = r1.snapshot().to_bytes()
    ckpt = ir.IrCheckpoint.from_bytes(blob)

    r2 = ir.IrRunner(cnet, mplan)
    r2.restore(ckpt)
    assert int(r2.t_abs) == n_split
    part2 = r2.run(n_total - n_split)
    assert int(r2.t_abs) == n_total

    for mi, ((t_ref, y_ref), (t1, y1), (t2, y2)) in enumerate(zip(ref_out, part1, part2)):
        np.testing.assert_array_equal(
            np.concatenate([t1, t2]), t_ref, err_msg=f"monitor {mi} times"
        )
        np.testing.assert_array_equal(
            np.concatenate([y1, y2], axis=0), y_ref, err_msg=f"monitor {mi} data"
        )
    for si in range(2):
        np.testing.assert_array_equal(r2.state(si), ref_states[si])

    # Rule 15: changing slow dt alters network_hash and rejects checkpoint restore.
    ns_alt = _build_mr_net(2 * dt_fast)
    alt_spec, alt_mons = ir_adapters.lower_mosaic_network(
        ns_alt,
        monitors=[monitors.Raw(), monitors.TemporalAverage(period=dt_slow)],
        subnet_monitors={"slow": [monitors.Raw()]},
        rng_mode="philox",
    )
    cnet_alt = ir.compile_network(alt_spec)
    assert cnet_alt.network_hash != cnet.network_hash
    r_alt = ir.IrRunner(cnet_alt, ir.plan_monitors(cnet_alt, alt_mons))
    with pytest.raises(ValueError):
        r_alt.restore(ckpt)



# ===========================================================================
# Heterogeneous multi-dt sweeps, non-dividing chunks & afferents
# ===========================================================================


def test_multidt_sweep_no_double_expansion_and_multimode_afferent():
    # 1. Multi-dt sweep with chunk_size=4 (multiple of K=2) must NOT double-expand slow subnet
    s_fast = Subnetwork(
        name="fast", model=models.Linear(gamma=np.array([-0.2])),
        scheme=integrators.EulerDeterministic(dt=0.1), nnodes=2,
    ).configure()
    s_slow = Subnetwork(
        name="slow", model=models.Linear(gamma=np.array([-0.3])),
        scheme=integrators.EulerDeterministic(dt=0.2), nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[s_fast, s_slow], projections=[]).configure()
    be = CppBackend()
    sw = be.sweep(ns, {"fast.gamma": np.array([-0.2, -0.4], dtype=np.float32)}, nstep=20, chunk_size=4, width=1)
    assert sw.times.shape == (5,)
    assert sw.tavg["fast"].shape[1] == 5
    assert sw.tavg["slow"].shape[1] == 5
    assert sw.ctavg["fast"].shape[1] == 5
    assert sw.ctavg["slow"].shape[1] == 5

    # 2. Multi-mode AfferentCoupling preserves number_of_modes > 1
    m2 = models.Linear(gamma=np.array([-0.1]))
    m2.number_of_modes = 3
    m2.configure()
    sn_m = Subnetwork(name="mm", model=m2, scheme=integrators.EulerDeterministic(dt=0.1), nnodes=2).configure()
    ns_m = NetworkSet(subnets=[sn_m], projections=[]).configure()
    net_spec, mon_specs = ir_adapters.lower_mosaic_network(
        ns_m,
        monitors=[monitors.AfferentCoupling(), monitors.Raw()],
        profile=ir.ScientificProfile.MosaicLegacy,
    )
    assert mon_specs[0].mode_reduction == ir.ModeReduction.Preserve
    assert mon_specs[1].mode_reduction == ir.ModeReduction.Sum


def test_multirate_steps_to_next_emit_and_unified_v2_intra_offtick():
    # Slow subnet K=4 with SubSample(period=1.0) at dt0=0.05 (sn.dt=0.2, istep=5 -> 20 master ticks)
    s_fast = Subnetwork(name="fast", model=models.Linear(gamma=np.array([0.0])),
                        scheme=integrators.EulerDeterministic(dt=0.05), nnodes=1).configure()
    s_slow = Subnetwork(name="slow", model=models.Linear(gamma=np.array([0.0])),
                        scheme=integrators.EulerDeterministic(dt=0.20), nnodes=1).configure()
    ns = NetworkSet(subnets=[s_fast, s_slow], projections=[]).configure()
    net_spec, mon_specs = ir_adapters.lower_mosaic_network(
        ns,
        subnet_monitors={"slow": [monitors.SubSample(period=1.0)]},
        profile=ir.ScientificProfile.UnifiedV2,
    )
    cnet = ir.compile_network(net_spec)
    plan = ir.plan_monitors(cnet, mon_specs)
    runner = ir.IrRunner(cnet, plan)
    assert runner.steps_to_next_emit() == 20


def test_non_dividing_multidt_sweep():
    be = CppBackend()

    # Case 1: K=3, chunk_size=2, nstep=12 (6 chunks of 2 fast ticks)
    s_f1 = Subnetwork(
        name="fast", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1), nnodes=1,
    ).configure()
    s_s1 = Subnetwork(
        name="slow", model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.3), nnodes=1,
    ).configure()
    ns1 = NetworkSet(subnets=[s_f1, s_s1], projections=[]).configure()
    x0_1 = [np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1), dtype=np.float32)]
    sw1 = be.sweep(
        ns1, {"fast.gamma": np.array([-0.1, -0.2], dtype=np.float32)},
        nstep=12, chunk_size=2, initial_states=x0_1, width=1,
    )
    assert sw1.times.shape == (6,)
    assert sw1.tavg["fast"].shape == (2, 6, 1, 1, 1)
    assert sw1.tavg["slow"].shape == (2, 6, 1, 1, 1)
    # Slow Euler steps at dt=0.3, gamma=-0.5, x0=1.0 (K=3 -> slow steps at ticks 2,5,8,11):
    # ticks 0,1: init_obs=1.0; ticks 2,3,4: 0.85; ticks 5,6,7: 0.85^2; ticks 8,9,10: 0.85^3; tick 11: 0.85^4
    zoh1 = np.array(
        [1.0, 1.0, 0.85, 0.85, 0.85, 0.85**2, 0.85**2, 0.85**2, 0.85**3, 0.85**3, 0.85**3, 0.85**4],
        dtype=np.float64,
    )
    expected_slow1 = zoh1.reshape(6, 2).mean(axis=1)
    np.testing.assert_allclose(sw1.tavg["slow"][0, :, 0, 0, 0], expected_slow1, rtol=1e-5, atol=1e-5)
    # Also verify exact parity against single-run CompiledCppSim
    single1 = be.compile(ns1).run(12, chunk_size=2, initial_states=x0_1)
    np.testing.assert_allclose(sw1.tavg["slow"][0], single1[1][1], rtol=1e-5, atol=1e-5)

    # Case 2: K=4, chunk_size=6, nstep=24 (4 chunks of 6 fast ticks)
    s_f2 = Subnetwork(
        name="fast", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1), nnodes=1,
    ).configure()
    s_s2 = Subnetwork(
        name="slow", model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.4), nnodes=1,
    ).configure()
    ns2 = NetworkSet(subnets=[s_f2, s_s2], projections=[]).configure()
    sw2 = be.sweep(
        ns2, {"fast.gamma": np.array([-0.1, -0.2], dtype=np.float32)},
        nstep=24, chunk_size=6, initial_states=x0_1, width=1,
    )
    assert sw2.times.shape == (4,)
    assert sw2.tavg["slow"].shape == (2, 4, 1, 1, 1)
    # Slow Euler steps at dt=0.4, gamma=-0.5 -> factor 0.8 per slow tick (K=4 -> slow steps at 3,7,11,15,19,23)
    zoh2 = np.concatenate([
        np.full(3, 1.0),
        np.repeat([0.8**k for k in range(1, 6)], 4),
        np.full(1, 0.8**6),
    ])
    expected_slow2 = zoh2.reshape(4, 6).mean(axis=1)
    np.testing.assert_allclose(sw2.tavg["slow"][0, :, 0, 0, 0], expected_slow2, rtol=1e-5, atol=1e-5)
    single2 = be.compile(ns2).run(24, chunk_size=6, initial_states=x0_1)
    np.testing.assert_allclose(sw2.tavg["slow"][0], single2[1][1], rtol=1e-5, atol=1e-5)


def test_multidt_sweep_dividing_tails_afferent_and_mismatched_grids():
    be = CppBackend()

    # 1. Dividing chunk_size=6 with K=3, nstep=13 (1-tick tail!), both [fast, slow] and [slow, fast]
    for reverse in (False, True):
        sf = Subnetwork(
            name="fast", model=models.Linear(gamma=np.array([-0.1])),
            scheme=integrators.EulerDeterministic(dt=0.1), nnodes=1,
        ).configure()
        ss = Subnetwork(
            name="slow", model=models.Linear(gamma=np.array([-0.5])),
            scheme=integrators.EulerDeterministic(dt=0.3), nnodes=1,
        ).configure()
        subnets = [ss, sf] if reverse else [sf, ss]
        ns = NetworkSet(subnets=subnets, projections=[]).configure()
        x0 = [np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1), dtype=np.float32)]
        sw = be.sweep(
            ns, {"fast.gamma": np.array([-0.1, -0.2], dtype=np.float32)},
            nstep=13, chunk_size=6, initial_states=x0, width=1,
        )
        np.testing.assert_allclose(sw.times, [0.35, 0.95, 1.30], rtol=1e-5, atol=1e-5)
        assert sw.tavg["fast"].shape == (2, 3, 1, 1, 1)
        assert sw.tavg["slow"].shape == (2, 3, 1, 1, 1)
        # First 6 master ticks: [1.0, 1.0, 0.85, 0.85, 0.85, 0.7225] -> mean = 0.87875
        np.testing.assert_allclose(sw.tavg["slow"][0, 0, 0, 0, 0], 0.87875, rtol=1e-5, atol=1e-5)
        # Tail tick 13 holds 4th slow step 0.85^4 = 0.52200625
        np.testing.assert_allclose(sw.tavg["slow"][0, 2, 0, 0, 0], 0.85**4, rtol=1e-5, atol=1e-5)
        # Exact parity with single-run CompiledCppSim
        single = be.compile(ns).run(13, chunk_size=6, initial_states=x0)
        slow_idx = 0 if reverse else 1
        np.testing.assert_allclose(sw.tavg["slow"][0], single[slow_idx][1], rtol=1e-5, atol=1e-5)

    # 2. Heterogeneous 2-cvar slow JansenRit (ungatherable afferent) with nstep=13, chunk_size=2
    sf_j = Subnetwork(
        name="fast", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1), nnodes=2,
    ).configure()
    ss_j = Subnetwork(
        name="slow", model=models.JansenRit(),
        scheme=integrators.EulerDeterministic(dt=0.3), nnodes=2,
    ).configure()
    ns_j = NetworkSet(subnets=[sf_j, ss_j], projections=[]).configure()
    sw_j = be.sweep(
        ns_j, {"fast.gamma": np.array([-0.1, -0.2], dtype=np.float32)},
        nstep=13, chunk_size=2, width=1,
    )
    assert sw_j.times.shape == (7,)
    assert sw_j.tavg["fast"].shape[1] == 7
    assert sw_j.tavg["slow"].shape[1] == 7
    assert sw_j.ctavg["fast"].shape[1] == 7
    assert sw_j.ctavg["slow"].shape[1] == 7

    # 3. Short run with NO slow tick (nstep=2 < K=3, chunk_size=2)
    sf_s = Subnetwork(
        name="fast", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1), nnodes=1,
    ).configure()
    ss_s = Subnetwork(
        name="slow", model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.3), nnodes=1,
    ).configure()
    ns_s = NetworkSet(subnets=[sf_s, ss_s], projections=[]).configure()
    x0_s = [np.ones((1, 1, 1), dtype=np.float32), np.full((1, 1, 1), 3.0, dtype=np.float32)]
    sw_short = be.sweep(
        ns_s, {"fast.gamma": np.array([-0.1], dtype=np.float32)},
        nstep=2, chunk_size=2, initial_states=x0_s, width=1,
    )
    assert sw_short.times.shape == (1,)
    assert sw_short.tavg["slow"].shape == (1, 1, 1, 1, 1)
    np.testing.assert_allclose(sw_short.tavg["slow"][0, 0, 0, 0, 0], 3.0, rtol=1e-5, atol=1e-5)

    # 4. Direct run_ir_sweep_result(..., master_grid_zoh=True) with mismatched windowed periods
    #    (no K==1 monitor) rejects instead of silently returning mismatched lengths!
    s1 = Subnetwork(
        name="s1", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1), nnodes=1,
    ).configure()
    s2 = Subnetwork(
        name="s2", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.2), nnodes=1,
    ).configure()
    s3 = Subnetwork(
        name="s3", model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.3), nnodes=1,
    ).configure()
    ns_3 = NetworkSet(subnets=[s1, s2, s3], projections=[]).configure()
    with pytest.raises(ValueError, match="master_grid_zoh"):
        ir_adapters.run_ir_sweep_result(
            ns_3,
            nstep=12,
            param_grid={"s1.gamma": np.array([-0.1], dtype=np.float32)},
            subnet_monitors={
                "s2": [monitors.TemporalAverage(period=0.4)],
                "s3": [monitors.TemporalAverage(period=0.6)],
            },
            master_grid_zoh=True,
            width=1,
        )


def test_heterogeneous_multidt_ctavg_offtick_drive():
    """Slow subnet ctavg must capture off-tick master-rate stimuli even when fast subnet is heterogeneous."""
    be = CppBackend()

    def _build_pair(fast_is_jr: bool, reverse_order: bool = False):
        if fast_is_jr:
            m_fast = models.JansenRit()
            m_fast.configure()
        else:
            m_fast = models.Linear(gamma=np.array([-0.5]))
            m_fast.configure()
        m_slow = models.JansenRit()
        m_slow.configure()

        sn_fast = Subnetwork(
            name="fast",
            model=m_fast,
            scheme=integrators.EulerDeterministic(dt=0.1),
            nnodes=2,
        ).configure()
        sn_slow = Subnetwork(
            name="slow",
            model=m_slow,
            scheme=integrators.EulerDeterministic(dt=0.3),
            nnodes=2,
        ).configure()
        stim = pulse_stim(
            sn_slow,
            amplitude=1.0,
            onset=0.0,
            period=1.0,
            pulse_width=0.15,
            target_node=0,
            target_cvar=0,
            simulation_length=2.0,
        )
        sn_slow.stimuli = [stim]
        sn_slow.configure()

        subs = [sn_slow, sn_fast] if reverse_order else [sn_fast, sn_slow]
        ns = NetworkSet(subnets=subs, projections=[]).configure()
        ic_fast = np.zeros((m_fast.nvar, 2, 1), dtype=np.float32)
        ic_slow = np.zeros((m_slow.nvar, 2, 1), dtype=np.float32)
        ics = [ic_slow, ic_fast] if reverse_order else [ic_fast, ic_slow]
        return ns, ics

    # Case 1: nstep=13, chunk_size=2 (Sol's exact repro, normal + reversed order, width=1 and width=4)
    ns_hom, ic_hom = _build_pair(fast_is_jr=True)
    ns_het, ic_het = _build_pair(fast_is_jr=False)
    ns_rev, ic_rev = _build_pair(fast_is_jr=False, reverse_order=True)

    sw_hom = be.sweep(
        ns_hom, {"slow.A": np.array([3.25], dtype=np.float32)},
        nstep=13, chunk_size=2, initial_states=ic_hom, width=1,
    )
    sw_het = be.sweep(
        ns_het, {"slow.A": np.array([3.25], dtype=np.float32)},
        nstep=13, chunk_size=2, initial_states=ic_het, width=1,
    )
    sw_rev = be.sweep(
        ns_rev, {"slow.A": np.array([3.25], dtype=np.float32)},
        nstep=13, chunk_size=2, initial_states=ic_rev, width=1,
    )

    expected_c = np.array([0.5, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    np.testing.assert_allclose(sw_hom.ctavg["slow"][0, :, 0, 0, 0], expected_c, atol=1e-5)
    np.testing.assert_allclose(sw_het.ctavg["slow"][0, :, 0, 0, 0], expected_c, atol=1e-5)
    np.testing.assert_allclose(sw_rev.ctavg["slow"][0, :, 0, 0, 0], expected_c, atol=1e-5)
    np.testing.assert_allclose(sw_het.times, sw_hom.times, atol=1e-6)
    np.testing.assert_allclose(sw_rev.times, sw_hom.times, atol=1e-6)
    np.testing.assert_allclose(sw_het.tavg["slow"], sw_hom.tavg["slow"], rtol=1e-5, atol=1e-5)

    # Case 2: nstep=2, chunk_size=2 (before first slow integration tick at step 3!)
    sw_hom2 = be.sweep(
        ns_hom, {"slow.A": np.array([3.25], dtype=np.float32)},
        nstep=2, chunk_size=2, initial_states=ic_hom, width=1,
    )
    sw_het2 = be.sweep(
        ns_het, {"slow.A": np.array([3.25], dtype=np.float32)},
        nstep=2, chunk_size=2, initial_states=ic_het, width=1,
    )
    np.testing.assert_allclose(sw_hom2.ctavg["slow"][0, :, 0, 0, 0], [0.5], atol=1e-5)
    np.testing.assert_allclose(sw_het2.ctavg["slow"][0, :, 0, 0, 0], [0.5], atol=1e-5)

    # Case 3: width=4 heterogeneous sweep parity
    a_vals = np.array([3.25, 3.3, 3.35, 3.4], dtype=np.float32)
    sw_hom4 = be.sweep(
        ns_hom, {"slow.A": a_vals}, nstep=13, chunk_size=2, initial_states=ic_hom, width=4
    )
    sw_het4 = be.sweep(
        ns_het, {"slow.A": a_vals}, nstep=13, chunk_size=2, initial_states=ic_het, width=4
    )
    np.testing.assert_allclose(sw_het4.ctavg["slow"], sw_hom4.ctavg["slow"], rtol=1e-5, atol=1e-5)


def test_multidt_sweep_online_features_and_subsample():
    """Multi-rate sweep online features must match returned traces, and SubSample must sample on master ticks."""
    be = CppBackend()
    sn_f = Subnetwork(
        name="fast",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.1),
        nnodes=2,
    ).configure()
    sn_s = Subnetwork(
        name="slow",
        model=models.Linear(gamma=np.array([-0.5])),
        scheme=integrators.EulerDeterministic(dt=0.3),
        nnodes=2,
    ).configure()
    ns = NetworkSet(subnets=[sn_f, sn_s], projections=[]).configure()
    ics = [np.ones((1, 2, 1), dtype=np.float32), np.ones((1, 2, 1), dtype=np.float32)]
    pgrid = {"slow.gamma": np.array([-0.5], dtype=np.float32)}

    # 1. nstep=2, chunk_size=2 (before first slow tick): NO NaN in online features!
    sw_2 = be.sweep(
        ns, pgrid, nstep=2, chunk_size=2, initial_states=ics,
        features=["mean", "std"], width=1,
    )
    np.testing.assert_allclose(sw_2.tavg["slow"], 1.0, atol=1e-6)
    np.testing.assert_allclose(sw_2.online_features["slow"]["mean"], 1.0, atol=1e-5)
    np.testing.assert_allclose(sw_2.online_features["slow"]["std"], 0.0, atol=1e-5)

    sw_2_fo = be.sweep(
        ns, pgrid, nstep=2, chunk_size=2, initial_states=ics,
        monitor="features", features=["mean", "std"], width=1,
    )
    np.testing.assert_allclose(sw_2_fo.online_features["slow"]["mean"], 1.0, atol=1e-5)
    np.testing.assert_allclose(sw_2_fo.online_features["slow"]["std"], 0.0, atol=1e-5)

    # 2. nstep=13 across chunk_size=1, 2, 6: online mean/std match returned tavg trace!
    for cs in (1, 2, 6):
        sw_tr = be.sweep(
            ns, pgrid, nstep=13, chunk_size=cs, initial_states=ics,
            features=["mean", "std"], width=1,
        )
        sw_fo = be.sweep(
            ns, pgrid, nstep=13, chunk_size=cs, initial_states=ics,
            monitor="features", features=["mean", "std"], width=1,
        )
        for sname in ("fast", "slow"):
            trace_mean = sw_tr.tavg[sname].mean(axis=1)[..., 0]
            trace_std = sw_tr.tavg[sname].std(axis=1)[..., 0]
            np.testing.assert_allclose(
                sw_tr.online_features[sname]["mean"], trace_mean, rtol=1e-4, atol=1e-5
            )
            np.testing.assert_allclose(
                sw_tr.online_features[sname]["std"], trace_std, rtol=1e-4, atol=1e-5
            )
            np.testing.assert_allclose(
                sw_fo.online_features[sname]["mean"], trace_mean, rtol=1e-4, atol=1e-5
            )
            np.testing.assert_allclose(
                sw_fo.online_features[sname]["std"], trace_std, rtol=1e-4, atol=1e-5
            )

    # 3. Multi-dt sweep(..., monitor="subsample", monitor_period=2) works cleanly on master ticks
    #    Slow state under Euler dt=0.3, gamma=-0.5, x0=1:
    #      steps 1..2: 1.0; steps 3..5: 0.85; steps 6..8: 0.7225; steps 9..11: 0.614125; step 12..13: 0.52200625
    #    SubSample at master ticks [2, 4, 6, 8, 10, 12] -> [1.0, 0.85, 0.7225, 0.7225, 0.614125, 0.52200625]
    expected_slow_sub = np.array(
        [1.0, 0.85, 0.7225, 0.7225, 0.614125, 0.52200625], dtype=np.float32
    )
    sw_sub = be.sweep(
        ns, pgrid, nstep=13, monitor="subsample", monitor_period=2,
        initial_states=ics, width=1,
    )
    assert sw_sub.raw["fast"].shape[1] == 6
    assert sw_sub.raw["slow"].shape[1] == 6
    np.testing.assert_allclose(sw_sub.raw["slow"][0, :, 0, 0, 0], expected_slow_sub, rtol=1e-5, atol=1e-5)

    # Also with retain_traces=False + features on subsample
    sw_sub_f = be.sweep(
        ns, pgrid, nstep=13, monitor="subsample", monitor_period=2,
        initial_states=ics, retain_traces=False, features=["mean"], width=1,
    )
    np.testing.assert_allclose(
        sw_sub_f.online_features["slow"]["mean"][0, 0, 0],
        expected_slow_sub.mean(),
        rtol=1e-4,
        atol=1e-5,
    )


@pytest.mark.parametrize("width", [1, 4])
def test_single_run_heterogeneous_master_clock_afferents(width):
    """compile().run() and run_network() must preserve off-tick master afferents on heterogeneous multi-dt nets."""
    be = CppBackend()

    def _build_het(reverse_order: bool = False):
        fast = Subnetwork(
            name="fast",
            nnodes=2,
            model=models.Linear(),
            scheme=integrators.EulerDeterministic(dt=0.1),
        ).configure()
        slow = Subnetwork(
            name="slow",
            nnodes=2,
            model=models.JansenRit(),
            scheme=integrators.EulerDeterministic(dt=0.3),
        ).configure()
        slow.stimuli = [
            pulse_stim(
                slow,
                amplitude=1.0,
                onset=0.0,
                period=1.0,
                pulse_width=0.15,
                target_node=0,
                target_cvar=0,
                simulation_length=2.0,
            )
        ]
        slow.configure()
        subs = [slow, fast] if reverse_order else [fast, slow]
        ns = NetworkSet(subnets=subs, projections=[]).configure()
        x0 = [np.zeros((sn.model.nvar, 2, 1), dtype=np.float32) for sn in ns.subnets]
        slow_idx = 0 if reverse_order else 1
        return ns, x0, slow_idx

    expected_13 = np.array([0.5, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0], dtype=np.float32)
    expected_ts_13 = np.array([0.15, 0.35, 0.55, 0.75, 0.95, 1.15, 1.3], dtype=np.float64)

    # 1. compile().run() normal and reversed subnet order
    for rev in (False, True):
        ns, x0, s_idx = _build_het(reverse_order=rev)
        cc = be.compile(ns, width=width)
        ts, _, ctavg = cc.run(13, chunk_size=2, initial_states=x0)[s_idx]
        np.testing.assert_allclose(ts, expected_ts_13, atol=1e-6)
        if width == 1:
            np.testing.assert_allclose(ctavg[:, 0, 0, 0], expected_13, atol=1e-6)
        else:
            for lane in range(width):
                np.testing.assert_allclose(ctavg[:, 0, 0, lane], expected_13, atol=1e-6)

        # Short 2-tick run (before first slow integration tick at step 3)
        ts2, _, ctavg2 = cc.run(2, chunk_size=2, initial_states=x0)[s_idx]
        np.testing.assert_allclose(ts2, [0.15], atol=1e-6)
        if width == 1:
            np.testing.assert_allclose(ctavg2[:, 0, 0, 0], [0.5], atol=1e-6)
        else:
            np.testing.assert_allclose(ctavg2[:, 0, 0, 0], [0.5], atol=1e-6)

    # 2. run_network() matches compile().run() (width == 1)
    if width == 1:
        ns_rn, x0_rn, s_idx = _build_het()
        ts_rn, _, ctavg_rn = be.run_network(
            ns_rn, 13, chunk_size=2, initial_states=x0_rn
        )[s_idx]
        np.testing.assert_allclose(ts_rn, expected_ts_13, atol=1e-6)
        np.testing.assert_allclose(ctavg_rn[:, 0, 0, 0], expected_13, atol=1e-6)

    # 3. Split-resume at nonzero offset (steps 1..4 then 5..13, chunk_size=2 -> chunks [1..2],[3..4] + [5..6],[7..8],[9..10],[11..12],[13])
    ns_sp, x0_sp, s_idx = _build_het()
    cc_sp = be.compile(ns_sp, width=width)
    out_a, snap_a = cc_sp.run(4, chunk_size=2, initial_states=x0_sp, return_snapshot=True)
    out_b = cc_sp.resume(snap_a, 9, chunk_size=2)
    ts_cat = np.concatenate([out_a[s_idx][0], out_b[s_idx][0]], axis=0)
    c_cat = np.concatenate([out_a[s_idx][2], out_b[s_idx][2]], axis=0)
    np.testing.assert_allclose(ts_cat, expected_ts_13, atol=1e-6)
    np.testing.assert_allclose(c_cat[:, 0, 0, 0], expected_13, atol=1e-6)

    # 4. Explicit AfferentCoupling() and AfferentCouplingTemporalAverage(period=0.2) monitors
    ns_m, x0_m, s_idx = _build_het()
    cc_m = be.compile(ns_m, width=width)
    out_m = cc_m.run(
        13,
        chunk_size=1,
        initial_states=x0_m,
        monitors=[
            monitors.AfferentCoupling(),
            monitors.AfferentCouplingTemporalAverage(period=0.2),
        ],
    )
    # Point AfferentCoupling on ticks 1..13: pulse active on ticks 1, 10, 11 (t=0.0, 0.9, 1.0? Wait: t=(step-1)*dt -> step 1: t=0.0 (1.0), step 10: t=0.9? No: pulse at [0,0.15) and [1.0,1.15) -> steps 1, 2? Let's compare directly against expected_13 averages!)
    t_ac, d_ac = out_m[0][s_idx]
    assert len(t_ac) == 13
    # Pairwise means of point AfferentCoupling must equal expected_13
    pair_means = [
        float(d_ac[i : i + 2, 0, 0, 0].mean()) for i in range(0, 13, 2)
    ]
    np.testing.assert_allclose(pair_means, expected_13, atol=1e-6)
    t_act, d_act = out_m[1][s_idx]
    assert len(t_act) >= 6
    np.testing.assert_allclose(d_act[:6, 0, 0, 0], expected_13[:6], atol=1e-6)


def test_run_mosaic_slice_master_grid_zoh_preserves_periodic_monitor_grids():
    sn_fast = Subnetwork(
        name="fast",
        nnodes=1,
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.1),
    ).configure()
    sn_slow = Subnetwork(
        name="slow",
        nnodes=1,
        model=models.Linear(gamma=np.array([-0.1])),
        scheme=integrators.EulerDeterministic(dt=0.2),
    ).configure()
    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[]).configure()
    x0 = [np.ones((1, 1, 1), dtype=np.float32), np.ones((1, 1, 1), dtype=np.float32)]

    # 1. Point-raw monitors still ZOH-expand slow subnet onto the nstep=10 master grid.
    for mon in (monitors.Raw(), monitors.AfferentCoupling()):
        (t_f, y_f), (t_s, y_s) = run_mosaic_slice(
            ns,
            nstep=10,
            initial_states=x0,
            monitors=[mon],
            split_per_subnet=True,
            master_grid_zoh=True,
        )
        assert t_f.shape == (10,) and t_s.shape == (10,)
        assert y_f.shape[0] == 10 and y_s.shape[0] == 10
        np.testing.assert_allclose(t_s, t_f, rtol=1e-12, atol=1e-12)

    # 2. Periodic monitors with identical target grids (both istep_local > 1 and
    #    period == dt_slow) must NOT duplicate samples or timestamps on slow.
    for mon, exp_t in (
        (monitors.TemporalAverage(period=0.4), np.array([0.2, 0.6])),
        (monitors.SubSample(period=0.4), np.array([0.4, 0.8])),
        (monitors.AfferentCouplingTemporalAverage(period=0.4), np.array([0.2, 0.6])),
        (monitors.TemporalAverage(period=0.2), np.array([0.1, 0.3, 0.5, 0.7, 0.9])),
        (monitors.SubSample(period=0.2), np.array([0.2, 0.4, 0.6, 0.8, 1.0])),
    ):
        (t_f, y_f), (t_s, y_s) = run_mosaic_slice(
            ns,
            nstep=10,
            initial_states=x0,
            monitors=[mon],
            split_per_subnet=True,
            master_grid_zoh=True,
        )
        np.testing.assert_allclose(t_f, exp_t, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(t_s, exp_t, rtol=1e-6, atol=1e-6)
        assert y_s.shape == y_f.shape
        assert np.all(np.diff(t_s) > 0)


def test_multi_dt_banded_welch_rerun_preserves_n_sweep_and_rng_mode():
    from tvb.simulator.mosaic import Simulator as MosaicSimulator

    sn0 = Subnetwork(
        name="fast",
        model=models.Generic2dOscillator(),
        nnodes=2,
        scheme=integrators.EulerStochastic(dt=0.5),
    )
    sn1 = Subnetwork(
        name="slow",
        model=models.Generic2dOscillator(),
        nnodes=2,
        scheme=integrators.EulerStochastic(dt=1.0),
    )
    ns = NetworkSet(subnets=[sn0, sn1], projections=[])
    x0_0 = np.array([[[0.5], [1.0]], [[0.2], [-0.3]]], dtype=np.float32)
    x0_1 = np.array([[[0.5], [1.0]], [[0.2], [-0.3]]], dtype=np.float32)
    fp = {"lo": 0.1, "hi": 0.4, "welch_nperseg": 16, "welch_noverlap": 8}

    # 1. Explicit n_sweep with empty param_grid and retain_traces=False must propagate n_sweep to secondary banded rerun.
    r_ns = ir_adapters.run_ir_sweep_result(
        ns,
        nstep=64,
        n_sweep=3,
        initial_states=[x0_0, x0_1],
        features=["welch_psd"],
        feature_params=fp,
        retain_traces=False,
        seed=42,
        device="cpu",
    )
    assert r_ns.online_features["fast"]["welch_psd"].shape[0] == 3
    assert r_ns.online_features["slow"]["welch_psd"].shape[0] == 3

    # 2. mosaic.Simulator(rng_mode="numpy") with retain_traces=False must match retain_traces=True on slow subnet features.
    msim = MosaicSimulator(nets=ns, rng_mode="numpy", simulation_length=64.0).configure()
    kw = dict(
        param_grid={"slow.a": [-2.0, -1.8]},
        initial_states=[x0_0, x0_1],
        features=["welch_psd"],
        feature_params=fp,
        seed=42,
        device="cpu",
    )
    r_t = ir_adapters.run_ir_sweep_result(msim, retain_traces=True, **kw)
    r_f = ir_adapters.run_ir_sweep_result(msim, retain_traces=False, **kw)
    np.testing.assert_allclose(
        r_f.online_features["fast"]["welch_psd"],
        r_t.online_features["fast"]["welch_psd"],
        rtol=1e-6,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        r_f.online_features["slow"]["welch_psd"],
        r_t.online_features["slow"]["welch_psd"],
        rtol=1e-6,
        atol=1e-6,
    )


def test_multi_dt_stft_tokens_uses_per_subnet_fs_retained_and_rerun():
    """Secondary dt subnets must evaluate stft_tokens with per-subnet fs under retain_traces=True and False."""
    from tvb.simulator import coupling
    from tvb.simulator.backend.cpp import features as feat_mod

    m_fast = models.Generic2dOscillator(tau=np.array([1.0]))
    m_slow = models.Generic2dOscillator(tau=np.array([2.0]))
    sn_f = Subnetwork(
        name="fast",
        model=m_fast,
        nnodes=2,
        scheme=integrators.HeunDeterministic(dt=0.5),
    )
    sn_s = Subnetwork(
        name="slow",
        model=m_slow,
        nnodes=2,
        scheme=integrators.HeunDeterministic(dt=2.0),
    )
    W = np.array([[0.0, 0.1], [0.1, 0.0]], dtype=np.float64)
    ns = NetworkSet(
        subnets=[sn_f, sn_s],
        projections=[
            InterProjection(
                source=sn_f,
                target=sn_s,
                source_cvar="V",
                target_cvar="V",
                weights=W,
                coupling=coupling.Linear(),
            ),
            InterProjection(
                source=sn_s,
                target=sn_f,
                source_cvar="V",
                target_cvar="V",
                weights=W,
                coupling=coupling.Linear(),
            ),
        ],
    )
    x0 = [
        np.array([[[0.1], [0.2]], [[-0.1], [0.0]]], dtype=np.float32),
        np.array([[[0.2], [0.1]], [[0.0], [0.1]]], dtype=np.float32),
    ]
    fp = {"stft_win_samples": 16, "stft_hop_samples": 8, "stft_f_max_hz": 0.15}
    pgrid = {"slow.a": np.array([-2.0, -1.8], dtype=np.float32)}

    r_t = ir_adapters.run_ir_sweep_result(
        ns,
        nstep=256,
        param_grid=pgrid,
        initial_states=x0,
        features=["stft_tokens"],
        feature_params=fp,
        retain_traces=True,
        device="cpu",
    )
    r_f = ir_adapters.run_ir_sweep_result(
        ns,
        nstep=256,
        param_grid=pgrid,
        initial_states=x0,
        features=["stft_tokens"],
        feature_params=fp,
        retain_traces=False,
        device="cpu",
    )

    assert r_t.online_features["fast"]["stft_tokens"].shape == (2, 31, 4)
    assert r_t.online_features["slow"]["stft_tokens"].shape == (2, 7, 10)
    assert r_f.online_features["slow"]["stft_tokens"].shape == (2, 7, 10)
    for si in range(2):
        ref_fast = dict(
            feat_mod.compute_features(r_t.raw["fast"][si], ["stft_tokens"], fs=2.0, **fp)
        )["stft_tokens"]
        ref_slow = dict(
            feat_mod.compute_features(r_t.raw["slow"][si], ["stft_tokens"], fs=0.5, **fp)
        )["stft_tokens"]
        np.testing.assert_allclose(
            r_t.online_features["fast"]["stft_tokens"][si], ref_fast, rtol=1e-5, atol=1e-5
        )
        np.testing.assert_allclose(
            r_t.online_features["slow"]["stft_tokens"][si], ref_slow, rtol=1e-5, atol=1e-5
        )
    np.testing.assert_allclose(
        r_f.online_features["slow"]["stft_tokens"],
        r_t.online_features["slow"]["stft_tokens"],
        rtol=1e-5,
        atol=1e-5,
    )


def test_multi_dt_stft_token_shape_reflects_adjusted_subnet():
    """Verify SweepResult.stft_token_shape derives from adjusted online_features for multi-dt."""
    m_fast = LinearModel(gamma=np.array([-0.5]))
    m_fast.configure()
    m_slow = LinearModel(gamma=np.array([-0.25]))
    m_slow.configure()
    sn_fast = Subnetwork(name="fast", model=m_fast, scheme=HeunDeterministic(dt=0.5), nnodes=1).configure()
    sn_slow = Subnetwork(name="slow", model=m_slow, scheme=HeunDeterministic(dt=2.0), nnodes=1).configure()
    ns = NetworkSet(subnets=[sn_fast, sn_slow], projections=[]).configure()

    res = ir_adapters.run_ir_sweep_result(
        ns,
        nstep=64,
        param_grid={"slow.gamma": [-0.25, -0.5]},
        width=1,
        retain_traces=True,
        features=["stft_tokens"],
        feature_monitor_indices=[1],
        feature_params={
            "stft_win_samples": 4,
            "stft_hop_samples": 2,
            "stft_f_max_hz": 200.0,
        },
        device="cpu",
    )
    slow_tok = res.online_features["slow"]["stft_tokens"]
    assert res.stft_token_shape == slow_tok.shape[-2:]


