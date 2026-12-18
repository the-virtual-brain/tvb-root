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
Unit and end-to-end tests for ``tvb.inference.npe``: ``Standardizer``, ``NPE``
ensembles across all 4 estimators and backends, import isolation, online SBI
workflows on Mosaic ``NetworkSet``, Classic ``Simulator``, and callables.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy import sparse

from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.inference import AmortizedPosterior, PosteriorResult, SimulationBank
from tvb.inference import (
    BoxUniform,
    FeaturePipeline,
    Gamma,
    NPE,
    Normal,
    ProductPrior,
    Standardizer,
    infer_posterior,
    sample_prior_predictive,
    sbi_train_online,
)
from tvb.simulator import coupling, integrators, models, monitors, mosaic, noise
from tvb.simulator.simulator import Simulator as ClassicSimulator


def _has_cpp_infer() -> bool:
    try:
        from tvb.simulator.backend.cpp import _cpp

        return getattr(_cpp, "infer", None) is not None
    except Exception:
        return False


def _available_backends():
    return ["numpy", "cpp"] if _has_cpp_infer() else ["numpy"]


def _make_mosaic_net():
    w = np.ones((4, 4), dtype=np.float64) - np.eye(4)
    tl = np.ones((4, 4), dtype=np.float64) * 10.0
    conn = Connectivity(
        number_of_regions=4,
        weights=w,
        tract_lengths=tl,
        region_labels=np.array(["R0", "R1", "R2", "R3"]),
        centres=np.zeros((4, 3)),
    )
    conn.configure()
    proj = mosaic.IntraProjection(
        weights=sparse.csr_matrix(conn.weights),
        lengths=sparse.csr_matrix(conn.tract_lengths),
        dt=0.5,
        cv=3.0,
        cfun=mosaic.Linear(a=np.array([0.1])),
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
    )
    sn = mosaic.Subnetwork(
        name="r",
        model=models.Generic2dOscillator(),
        nnodes=4,
        scheme=integrators.HeunStochastic(
            dt=0.5, noise=noise.Additive(nsig=np.array([0.01]))
        ),
        monitors=[mosaic.Recorder(monitor=monitors.TemporalAverage(period=1.0))],
        projections=[proj],
    )
    net = mosaic.NetworkSet(subnets=[sn])
    net.configure()
    return net, conn


def test_import_isolation_subprocess():
    # 1) Standalone isolation: tvb.inference and tvb.datatypes.inference must
    #    import cleanly even when tvb_framework, tvb_storage, matplotlib, torch,
    #    sbi, emcee, fit, and mosaic are completely unavailable.
    blocked_code = (
        "import importlib.abc, sys\n"
        "bad = ('matplotlib', 'tvb.core', 'tvb.adapters', 'tvb.interfaces', "
        "'tvb_storage', 'tqdm', 'torch', 'sbi', 'emcee', "
        "'tvb.simulator.fit', 'tvb.simulator.mosaic')\n"
        "class _Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if any(name == b or name.startswith(b + '.') for b in bad):\n"
        "            raise ModuleNotFoundError(name)\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import tvb.inference, tvb.datatypes.inference\n"
        "found = [m for m in sys.modules if any(m == b or m.startswith(b + '.') for b in bad)]\n"
        "assert not found, found\n"
    )
    proc_blocked = subprocess.run(
        [sys.executable, "-c", blocked_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_blocked.returncode == 0, proc_blocked.stderr or proc_blocked.stdout

    # 2) Unblocked environment (including monorepo CI where tvb_framework is
    #    co-installed and tvb.basic.config.settings.WebSettings.__init__
    #    opportunistically probes the bare tvb.interfaces package): no heavy
    #    optional or framework submodules may be pulled in.
    unblocked_code = (
        "import sys, tvb.inference, tvb.datatypes.inference; "
        "bad = ('matplotlib', 'tvb.core', 'tvb.adapters', 'tvb.interfaces.', "
        "'tvb_storage', 'tqdm', 'torch', 'sbi', 'emcee'); "
        "found = [m for m in sys.modules if any("
        "(m.startswith(b) if b.endswith('.') else (m == b or m.startswith(b + '.'))) "
        "for b in bad)]; "
        "assert not found, found"
    )
    proc = subprocess.run(
        [sys.executable, "-c", unblocked_code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_standardizer():
    rng = np.random.default_rng(1)
    x = rng.normal(loc=5.0, scale=2.0, size=(30, 4))
    x[:, 2] = 3.14  # constant feature column
    st = Standardizer(x)
    assert st.std[2] == 1.0
    z = st.standardize(x)
    np.testing.assert_allclose(np.mean(z[:, [0, 1, 3]], axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.std(z[:, [0, 1, 3]], axis=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(st.destandardize(z), x, atol=1e-12)

    tok = rng.normal(loc=-2.0, scale=0.5, size=(12, 5, 3))
    st_tok = Standardizer(tok, axis=(0, 1))
    assert st_tok.mean.shape == (3,)
    np.testing.assert_allclose(st_tok.destandardize(st_tok.standardize(tok)), tok, atol=1e-12)


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("estimator", ["MDN", "MAF", "NSF", "AttnMAF"])
def test_npe_ensemble_fit_grad_subspace_and_roundtrip(backend, estimator, tmp_path):
    rng = np.random.default_rng(13)
    prior = ProductPrior(
        [
            BoxUniform([-2.0], [2.0], names=["alpha"]),
            Gamma(2.5, 1.5, name="beta"),
        ]
    )
    n = 48
    theta = prior.sample(n, rng=rng)
    if estimator == "AttnMAF":
        seq_len, tok_dim = 4, 3
        x = rng.normal(size=(n, seq_len, tok_dim)) + 0.5 * theta[:, 0:1, None]
        est_kw = {"d_model": 8, "n_heads": 2, "enc_blocks": 1, "flow_blocks": 2, "hidden_dims": (12, 12)}
        x_obs = x[0]
    else:
        x = np.column_stack(
            [
                theta[:, 0] + 0.1 * rng.normal(size=n),
                np.log(theta[:, 1]) + 0.1 * rng.normal(size=n),
                theta[:, 0] * theta[:, 1],
            ]
        )
        est_kw = {"hidden_dims": (16, 16)}
        x_obs = x[0]

    npe = NPE(estimator=estimator, ensemble_size=2, estimator_kwargs=est_kw, backend=backend)
    npe.fit(prior, theta, x, n_epochs=6, batch_size=24, seed=4)
    assert npe.is_trained
    assert len(npe.loss_histories) == 2

    # Serialization via bytes & AmortizedPosterior datatype & disk file
    npe_b = NPE.from_bytes(npe.to_bytes(), backend=backend)
    dt = npe.to_datatype(feature_names=[f"f{i}" for i in range(npe.feature_dim)])
    assert isinstance(dt, AmortizedPosterior)
    path = tmp_path / f"post_{estimator}_{backend}.npz"
    dt.save(path)
    dt_loaded = AmortizedPosterior.from_file(path)
    npe_dt = NPE.from_datatype(dt_loaded, backend=backend)

    # Bounded sampling & out-of-support -inf/0 grad
    samples = npe_dt.sample(x_obs, n_samples=32, seed=9)
    assert samples.shape == (32, 2)
    assert np.all(prior.in_support(samples))

    oob = np.array([[5.0, 1.0], [0.0, -0.5]])
    assert np.all(npe_dt.log_prob(oob, x_obs) == -np.inf)
    np.testing.assert_array_equal(npe_dt.grad_log_prob(oob, x_obs), 0.0)

    # Finite-difference check on grad_log_prob in physical space
    th_in = samples[:4].copy()
    lp = npe_dt.log_prob(th_in, x_obs)
    lp_b = npe_b.log_prob(th_in, x_obs)
    np.testing.assert_allclose(lp, lp_b, rtol=1e-6, atol=1e-6)
    ag = npe_dt.grad_log_prob(th_in, x_obs)
    eps = 1e-4 if backend == "cpp" else 1e-6
    tol = 3e-2 if backend == "cpp" else 1e-5
    for d in range(2):
        tp = th_in.copy()
        tp[:, d] += eps
        tm = th_in.copy()
        tm[:, d] -= eps
        fd = (npe_dt.log_prob(tp, x_obs) - npe_dt.log_prob(tm, x_obs)) / (2.0 * eps)
        np.testing.assert_allclose(ag[:, d], fd, rtol=tol, atol=tol)

    # infer_posterior & active subspace check
    res = infer_posterior(dt_loaded, x_obs, n_samples=40, seed=5, backend=backend)
    assert isinstance(res, PosteriorResult)
    assert res.samples.shape == (40, 2)
    assert res.active_eigenvalues.shape == (2,)
    assert res.active_eigenvalues[0] >= res.active_eigenvalues[1] >= -1e-12
    assert res.active_eigenvectors.shape == (2, 2)
    np.testing.assert_allclose(
        res.active_eigenvectors.T @ res.active_eigenvectors, np.eye(2), atol=1e-6
    )


@pytest.mark.parametrize("backend", _available_backends())
def test_gaussian_posterior_recovery(backend):
    # Analytic Normal-Normal conjugate problem: theta ~ N(0, 1^2), x | theta ~ N(theta, 0.3^2)
    prior = Normal(0.0, 1.0, name="mu")
    sigma_obs = 0.3
    rng = np.random.default_rng(77)
    n_train = 600
    theta = prior.sample(n_train, rng=rng)
    x = theta + sigma_obs * rng.normal(size=(n_train, 1))

    npe = NPE("MAF", ensemble_size=1, estimator_kwargs={"n_blocks": 3, "hidden_dims": (24, 24)}, backend=backend)
    npe.fit(prior, theta, x, n_epochs=60, batch_size=64, learning_rate=5e-3, patience=12, seed=1)

    x_obs = np.array([1.2])
    # Exact posterior mean = (1 / (1 + sigma_obs^2)) * x_obs, std = sqrt(sigma_obs^2 / (1 + sigma_obs^2))
    post_var = 1.0 / (1.0 + 1.0 / (sigma_obs ** 2))
    exact_mean = post_var * (x_obs[0] / (sigma_obs ** 2))
    exact_std = np.sqrt(post_var)

    samp = npe.sample(x_obs, n_samples=1500, seed=0)
    assert abs(float(np.mean(samp)) - exact_mean) < 0.15
    assert abs(float(np.std(samp)) - exact_std) < 0.12


@pytest.mark.parametrize("backend", _available_backends())
def test_mosaic_sample_prior_predictive_and_sbi_train_online(backend):
    net, conn = _make_mosaic_net()
    sc_tril = conn.weights[np.tril_indices(4, -1)]
    fp = FeaturePipeline(["mean", "std", "fc_summary"], sc_tril=sc_tril)
    prior = BoxUniform([-0.5, 0.0], [0.5, 0.3], names=["r.a", "r.intra.a"])

    progress_events = []
    chunk_events = []

    def p_cb(done, total):
        progress_events.append((done, total))

    def c_cb(cidx, th, feat, val):
        chunk_events.append((cidx, th.shape, feat.shape, val.shape))

    # Include state_abs_bound check cleanly
    bank = sample_prior_predictive(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=8,
        chunk_size=4,
        simulation_length=20.0,
        backend=backend,
        progress_cb=p_cb,
        chunk_cb=c_cb,
        discard_invalid=True,
    )
    assert isinstance(bank, SimulationBank)
    assert bank.n_sims == 8
    assert bank.n_valid == 8
    assert bank.theta.dtype == np.float32
    assert bank.features.dtype == np.float32
    assert len(chunk_events) >= 2
    assert progress_events[-1] == (8, 8)

    # Full online SBI workflow
    dt = sbi_train_online(
        net,
        prior,
        feature_pipeline=fp,
        n_sims=10,
        chunk_size=5,
        estimator="NSF",
        ensemble_size=1,
        estimator_kwargs={"n_blocks": 2, "hidden_dims": (12, 12)},
        train_kwargs={"n_epochs": 4, "batch_size": 5},
        simulation_length=20.0,
        backend=backend,
    )
    assert isinstance(dt, AmortizedPosterior)
    res = infer_posterior(dt, bank.features[0], n_samples=20, backend=backend)
    assert res.samples.shape == (20, 2)


def test_mosaic_stft_tokens_attnmaf_and_callable_fallback():
    net, _ = _make_mosaic_net()
    prior = BoxUniform([-0.5, 0.0], [0.5, 0.3], names=["r.a", "r.intra.a"])
    fp_tok = FeaturePipeline(
        ["stft_tokens"],
        stft_win_samples=16,
        stft_hop_samples=8,
        stft_f_max_hz=120.0,
        spatial_reduction="mean",
    )
    bk = "cpp" if _has_cpp_infer() else "numpy"
    dt_attn, bank_tok = sbi_train_online(
        net,
        prior,
        feature_pipeline=fp_tok,
        n_sims=8,
        chunk_size=4,
        estimator="AttnMAF",
        estimator_kwargs={"d_model": 8, "n_heads": 2, "enc_blocks": 1, "flow_blocks": 2, "hidden_dims": (10, 10)},
        train_kwargs={"n_epochs": 3, "batch_size": 4},
        simulation_length=40.0,
        backend=bk,
        return_bank=True,
    )
    assert bank_tok.features.ndim == 3
    assert "token_shape" in bank_tok.feature_config
    res = infer_posterior(dt_attn, bank_tok.features[0], n_samples=16, backend=bk)
    assert res.samples.shape == (16, 2)

    # Custom callable simulator + Classic simulator fallback
    def py_sim(theta_row, seed=0):
        rng = np.random.default_rng(seed)
        t = np.linspace(0.0, 1.0, 48)
        sig = theta_row[0] * np.sin(4.0 * np.pi * t) + theta_row[1] + 0.05 * rng.normal(size=48)
        return sig[:, None, None, None]

    fp_cust = FeaturePipeline([lambda tr: np.array([np.mean(tr), np.std(tr)])])
    bank_py = sample_prior_predictive(
        py_sim,
        BoxUniform([-1.0, -1.0], [1.0, 1.0], names=["amp", "offset"]),
        feature_pipeline=fp_cust,
        n_sims=6,
        chunk_size=3,
        backend="auto",
    )
    assert bank_py.features.shape == (6, 2)

    # Classic Simulator Python fallback check
    w = np.ones((3, 3)) - np.eye(3)
    conn = Connectivity(
        number_of_regions=3,
        weights=w,
        tract_lengths=np.ones((3, 3)) * 5.0,
        region_labels=np.array(["A", "B", "C"]),
        centres=np.zeros((3, 3)),
    )
    conn.configure()
    csim = ClassicSimulator(
        connectivity=conn,
        model=models.Generic2dOscillator(),
        coupling=coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunStochastic(dt=0.5, noise=noise.Additive(nsig=np.array([0.01]))),
        monitors=(monitors.TemporalAverage(period=1.0),),
        simulation_length=12.0,
    )
    csim.configure()
    bank_classic = sample_prior_predictive(
        csim,
        BoxUniform([-0.3, 0.05], [0.3, 0.2], names=["a", "coupling.a"]),
        feature_pipeline=FeaturePipeline(["mean", "std"]),
        n_sims=3,
        chunk_size=2,
        backend="numpy",
    )
    assert bank_classic.n_valid == 3
    assert bank_classic.features.shape[0] == 3


@pytest.mark.parametrize("bk", ["numpy", "cpp"])
def test_active_subspace_filters_out_of_support_rows(bk):
    if bk == "cpp" and not _has_cpp_infer():
        pytest.skip("_cpp.infer unavailable")
    rng = np.random.default_rng(88)
    prior = BoxUniform([-1.0, -1.0], [1.0, 1.0], names=["a", "b"])
    th_train = prior.sample(150, rng=rng)
    x_train = th_train + 0.1 * rng.normal(size=(150, 2))
    npe = NPE("MDN", estimator_kwargs={"n_components": 2, "hidden_dims": (16, 16)}, backend=bk)
    npe.fit(prior, th_train, x_train, n_epochs=15, batch_size=64, seed=4)

    x_obs = np.array([0.1, -0.2])
    th_in = rng.uniform(-0.7, 0.7, size=(20, 2))
    th_out = np.array([[2.5, 0.0], [-1.0, 0.3], [0.0, 5.0], [1.2, -1.2]])
    th_mixed = np.vstack([th_in, th_out])

    eval_clean, evec_clean = npe.active_subspace(x_obs, theta_samples=th_in)
    eval_mixed, evec_mixed = npe.active_subspace(x_obs, theta_samples=th_mixed)
    np.testing.assert_allclose(eval_mixed, eval_clean, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(np.abs(evec_mixed), np.abs(evec_clean), rtol=1e-8, atol=1e-8)


def test_resolve_attn_token_shape_kwargs_edges():
    from tvb.inference.npe import resolve_attn_token_shape_kwargs

    arr_2d = np.zeros((4, 6), dtype=np.float32)

    # Flattened 2D feature-major arrays default to per-scalar tokens rather than splitting across stats
    kw = {}
    resolve_attn_token_shape_kwargs("AttnMAF", {"features": ["mean", "std"]}, arr_2d, kw)
    assert kw == {"seq_len": 6, "token_dim": 1}

    # Explicit matching token_shape is honored
    kw_tok = {}
    resolve_attn_token_shape_kwargs("AttnMAF", {"token_shape": (2, 3)}, arr_2d, kw_tok)
    assert kw_tok == {"seq_len": 2, "token_dim": 3}

    # User-provided n_tokens / seq_len / token_dim is never overwritten
    kw_user = {"n_tokens": 3}
    resolve_attn_token_shape_kwargs("AttnMAF", {"token_shape": (2, 3)}, arr_2d, kw_user)
    assert kw_user == {"n_tokens": 3}

    # Malformed token_shape degrades gracefully to features_arr fallback
    for bad_tok in ((None, 3), ("bad", 3)):
        kw_bad = {}
        resolve_attn_token_shape_kwargs("AttnMAF", {"token_shape": bad_tok}, arr_2d, kw_bad)
        assert kw_bad == {"seq_len": 6, "token_dim": 1}

    # Non-AttnMAF estimators remain untouched
    kw_maf = {}
    resolve_attn_token_shape_kwargs("MAF", {"token_shape": (2, 3)}, arr_2d, kw_maf)
    assert kw_maf == {}


def test_npe_nsig_overrides_broadcast_scalar_nsig():
    """_apply_mosaic_overrides must broadcast scalar nsig before per-svar / per-node indexing."""
    from tvb.inference.npe import _apply_mosaic_overrides
    from tvb.simulator import integrators, models, noise
    from tvb.simulator.mosaic import NetworkSet, Subnetwork

    def _make_net():
        sn = Subnetwork(
            name="s0",
            nnodes=3,
            model=models.Generic2dOscillator(),
            scheme=integrators.HeunStochastic(
                dt=0.1, noise=noise.Additive(nsig=np.array([1e-3]))
            ),
        ).configure()
        return NetworkSet(subnets=[sn], projections=[]).configure(), sn

    # 1. Per-svar override on scalar default nsig
    net1, sn1 = _make_net()
    assert _apply_mosaic_overrides(net1, ["s0.nsig.W"], np.array([0.05]))
    ns1 = np.asarray(sn1.scheme.noise.nsig, dtype=np.float64)
    assert ns1.shape == (2, 3, 1)
    np.testing.assert_allclose(ns1[0], 1e-3)
    np.testing.assert_allclose(ns1[1], 0.05)

    # 2. Per-svar per-node override on scalar default nsig must not overwrite other nodes/svars
    net2, sn2 = _make_net()
    assert _apply_mosaic_overrides(net2, ["s0.nsig.V[2]"], np.array([0.05]))
    ns2 = np.asarray(sn2.scheme.noise.nsig, dtype=np.float64)
    assert ns2.shape == (2, 3, 1)
    np.testing.assert_allclose(ns2[0, :2, :], 1e-3)
    np.testing.assert_allclose(ns2[0, 2, :], 0.05)
    np.testing.assert_allclose(ns2[1, :, :], 1e-3)

    # 3. Negative node index [-1] must be rejected
    net3, _ = _make_net()
    with pytest.raises(ValueError, match="Negative node index"):
        _apply_mosaic_overrides(net3, ["s0.nsig.V[-1]"], np.array([0.05]))


def test_sample_prior_predictive_per_node_scalar_model_param_override_parity():
    """Per-node overrides like 'a[2]' / 'ctx.a[2]' on scalar default model params must broadcast cleanly."""
    from tvb.datatypes import connectivity
    from tvb.simulator import coupling, integrators, models, monitors, simulator
    from tvb.simulator import mosaic as M
    from tvb.inference.priors import BoxUniform
    from tvb.inference.features_pipeline import FeaturePipeline
    from tvb.inference.npe import sample_prior_predictive

    conn = connectivity.Connectivity(
        weights=np.zeros((4, 4)),
        tract_lengths=np.zeros((4, 4)),
        region_labels=np.array(["r0", "r1", "r2", "r3"]),
        centres=np.zeros((4, 3)),
    )
    conn.configure()
    sim = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.0])),
        integrator=integrators.HeunDeterministic(dt=1.0),
        monitors=(monitors.Raw(),),
        simulation_length=20.0,
        initial_conditions=np.zeros((1, 2, 4, 1)),
    ).configure()
    prior_classic = BoxUniform([0.5, -0.3], [0.5001, -0.2999], names=["a[2]", "a[0]"])
    pipe = FeaturePipeline(features=["mean"])

    bank_np = sample_prior_predictive(sim, prior_classic, feature_pipeline=pipe, n_sims=2, seed=0, backend="numpy")
    assert not np.allclose(bank_np.features[:, 0], bank_np.features[:, 2])
    assert np.allclose(bank_np.features[:, 1], bank_np.features[:, 3])
    if _has_cpp_infer():
        bank_cpp = sample_prior_predictive(sim, prior_classic, feature_pipeline=pipe, n_sims=2, seed=0, backend="cpp")
        np.testing.assert_allclose(bank_np.features, bank_cpp.features, rtol=1e-4, atol=1e-4)

    sn = M.Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(),
        nnodes=4,
        scheme=integrators.HeunDeterministic(dt=1.0),
    )
    net = M.NetworkSet(subnets=[sn], projections=[])
    prior_mosaic = BoxUniform([0.5, -0.3], [0.5001, -0.2999], names=["ctx.a[2]", "ctx.a[0]"])
    mb_np = sample_prior_predictive(
        net, prior_mosaic, feature_pipeline=pipe, n_sims=2, seed=0, backend="numpy", n_steps=20
    )
    assert not np.allclose(mb_np.features[:, 0], mb_np.features[:, 2])
    assert np.allclose(mb_np.features[:, 1], mb_np.features[:, 3])
    if _has_cpp_infer():
        mb_cpp = sample_prior_predictive(
            net, prior_mosaic, feature_pipeline=pipe, n_sims=2, seed=0, backend="cpp", n_steps=20
        )
        np.testing.assert_allclose(mb_np.features, mb_cpp.features, rtol=1e-4, atol=1e-4)


def test_npe_numpy_backend_accepts_flow_block_aliases():
    from tvb.inference import BoxUniform, NPE

    rng = np.random.default_rng(0)
    prior = BoxUniform([-1.0], [1.0], names=["a"])
    theta = prior.sample(16, rng=rng)
    x_tok = rng.normal(size=(16, 3, 2))
    x_vec = rng.normal(size=(16, 4))

    cases = [
        ("AttnMAF", {"d_model": 8, "n_heads": 2, "enc_blocks": 1, "n_blocks": 2, "hidden_dims": (8,)}, x_tok, "flow_blocks", 2),
        ("MAF", {"flow_blocks": 2, "hidden_dims": (8,)}, x_vec, "n_blocks", 2),
        ("NSF", {"flow_blocks": 2, "hidden_dims": (8,)}, x_vec, "n_blocks", 2),
    ]
    for est_kind, kw, x_in, attr_name, expected_blocks in cases:
        npe_np = NPE(est_kind, estimator_kwargs=kw, backend="numpy").fit(
            prior, theta, x_in, n_epochs=1, batch_size=8, seed=0
        )
        assert npe_np.is_trained
        assert getattr(npe_np._estimators[0], attr_name) == expected_blocks
        assert np.all(np.isfinite(npe_np.log_prob(theta[:2], x_in[0])))
        if _has_cpp_infer():
            npe_cpp = NPE(est_kind, estimator_kwargs=kw, backend="cpp").fit(
                prior, theta, x_in, n_epochs=1, batch_size=8, seed=0
            )
            assert npe_cpp.is_trained

