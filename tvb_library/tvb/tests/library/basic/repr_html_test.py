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

"""Tests for zero-JS rich HTML Jupyter representations across TVB APIs."""

import abc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from html.parser import HTMLParser
import re

import numpy as np
import pytest
import scipy.sparse as sp

from tvb.basic.neotraits.api import Attr, HasTraits
from tvb.basic.neotraits.info import trait_object_repr_html
from tvb.basic.repr_html import (
    DetailTable,
    ReprHTMLMixin,
    VisualBlock,
    format_value,
    html_repr,
)


_VOID_TAGS = frozenset({"input", "br", "hr", "img", "meta", "link"})


class _StructuralHTMLValidator(HTMLParser):
    """Strict HTML structural validator: balanced tags, unique IDs, matching checkboxes."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.ids = []
        self.input_ids = set()
        self.label_fors = []
        self.errors = []
        self.has_script = False

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "script":
            self.has_script = True
        for k in attr_map:
            if k.lower().startswith("on"):
                self.errors.append(f"Inline JS event handler found: {k}")
            if k.lower() == "style":
                self.errors.append(f"Inline style attribute found on <{tag}>")
        if "id" in attr_map:
            self.ids.append(attr_map["id"])
        if tag == "input" and "id" in attr_map:
            self.input_ids.add(attr_map["id"])
        if tag == "label" and "for" in attr_map:
            self.label_fors.append(attr_map["for"])
        if tag not in _VOID_TAGS:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in _VOID_TAGS:
            return
        if not self.stack:
            self.errors.append(f"Unexpected closing tag </{tag}>")
            return
        opened = self.stack.pop()
        if opened != tag:
            self.errors.append(f"Mismatched tags: <{opened}> closed by </{tag}>")


def assert_valid_tvb_html(html_str: str) -> None:
    """Validate structure, zero-JS policy, fallback presence, and ID uniqueness."""
    assert isinstance(html_str, str)
    assert len(html_str) > 0
    assert "<style>" in html_str
    assert "#tvb-root-id" not in html_str
    assert "$id" not in html_str
    assert 'class="tvb-text-repr-fallback"' in html_str
    assert 'class="tvb-container" hidden' in html_str

    parser = _StructuralHTMLValidator()
    parser.feed(html_str)
    parser.close()

    assert not parser.has_script, "Rich HTML repr must not emit <script> tags"
    assert not parser.errors, f"HTML structural errors: {parser.errors}"
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"
    assert len(parser.ids) == len(set(parser.ids)), f"Duplicate element IDs: {parser.ids}"
    for target in parser.label_fors:
        assert target in parser.input_ids, f"<label for={target!r}> has no matching <input id>"
    assert set(parser.label_fors) == parser.input_ids, (
        f"Mismatched checkbox inputs {parser.input_ids} vs labels {set(parser.label_fors)}"
    )


# ---------------------------------------------------------------------------
# Core renderer & mixin tests
# ---------------------------------------------------------------------------


def test_visual_block_invalid_kind():
    with pytest.raises(ValueError, match="VisualBlock kind"):
        VisualBlock("grid", ())


def test_core_layouts_and_scoped_ids():
    leaf_a = VisualBlock("single", (), names="StepA", details={"x": 1}, status=("ready", "OK"))
    leaf_b = VisualBlock("single", (), names="StepB", details={"y": 2.5}, status=("unready", "Pending"))
    par = VisualBlock("parallel", [leaf_a, leaf_b], title="ParallelGroup", status="neutral")
    ser = VisualBlock("serial", [par, leaf_a], title="Pipeline", details={"mode": "fast"})

    html1 = html_repr(ser)
    html2 = html_repr(ser)
    assert_valid_tvb_html(html1)
    assert_valid_tvb_html(html2)

    m1 = re.search(r'id="(tvb-container-[0-9a-f]+-\d+)"', html1)
    m2 = re.search(r'id="(tvb-container-[0-9a-f]+-\d+)"', html2)
    assert m1 is not None
    assert m2 is not None
    assert m1.group(1) != m2.group(1)
    assert f"#{m1.group(1)}" in html1
    assert "tvb-serial" in html1
    assert "tvb-parallel-multi" in html1
    assert "tvb-state-ready" in html1
    assert "tvb-state-unready" in html1


def test_thread_safe_unique_ids():
    blk = VisualBlock("single", (), names="Item", details={"k": "v"})
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs = list(pool.map(lambda _: html_repr(blk), range(16)))
    ids = [re.search(r'id="(tvb-container-[0-9a-f]+-\d+)"', h).group(1) for h in outputs]
    assert len(set(ids)) == 16


def test_cross_kernel_uuid_prevents_dom_collisions():
    """Resetting the process counter (like a kernel restart or second tab) must still yield unique IDs."""
    import itertools
    import tvb.basic.repr_html.renderer as renderer_mod

    blk = VisualBlock("single", (), names="Card", details={"k": 1})
    h1 = html_repr(blk)
    orig_counter = renderer_mod._ID_COUNTER
    try:
        renderer_mod._ID_COUNTER = itertools.count(1)
        h2 = html_repr(blk)
    finally:
        renderer_mod._ID_COUNTER = orig_counter

    ids1 = set(re.findall(r'id="(tvb-[^"]+)"', h1))
    ids2 = set(re.findall(r'id="(tvb-[^"]+)"', h2))
    assert ids1
    assert ids2
    assert ids1.isdisjoint(ids2)


def test_html_escaping_xss_safety():
    payload = '<script>alert("xss")</script> & \'quoted\''
    blk = VisualBlock(
        "single",
        (),
        names=payload,
        subtitles=payload,
        status=("ready", payload),
        details={
            payload: payload,
            "tbl": DetailTable(headers=(payload,), rows=((payload,),), caption=payload),
        },
    )
    out = html_repr(blk)
    assert_valid_tvb_html(out)
    assert "<script>" not in out
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in out


def test_cycle_guard_and_shared_dag():
    class Node(ReprHTMLMixin):
        def __init__(self, name):
            self.name = name
            self.links = []

        def _tvb_visual_block_(self):
            return VisualBlock("serial", self.links, title=self.name)

    a = Node("A")
    b = Node("B")
    a.links.append(b)
    b.links.append(a)  # cycle A -> B -> A

    out = a._repr_html_()
    assert_valid_tvb_html(out)
    assert "tvb-cycle-ref" in out
    assert "A" in out
    assert "B" in out

    # Non-cyclic shared DAG leaf should render normally in both branches
    shared = Node("Shared")
    root = VisualBlock("parallel", [shared, shared], title="DAG")
    dag_out = html_repr(root)
    assert_valid_tvb_html(dag_out)
    assert 'class="tvb-cycle-ref"' not in dag_out
    assert dag_out.count("Shared") >= 2


def test_high_cardinality_parallel_capping():
    items = [
        VisualBlock("single", (), names=f"Item{i}", subtitles=f"idx={i}")
        for i in range(15)
    ]
    blk = VisualBlock("parallel", items, title="ManyItems")
    out = html_repr(blk)
    assert_valid_tvb_html(out)
    assert "+8 more" in out
    assert "15 total" in out
    assert "Item14" in out  # present inside overflow summary table


def test_repr_html_mixin_dataclass_and_abc():
    @dataclass
    class PlainDC(ReprHTMLMixin):
        alpha: float = 0.5

        def _tvb_visual_block_(self):
            return VisualBlock("single", (), names="PlainDC", details={"alpha": self.alpha})

    class AbstractBase(ReprHTMLMixin, abc.ABC):
        @abc.abstractmethod
        def run(self):
            raise NotImplementedError

        def _tvb_visual_block_(self):
            return VisualBlock("single", (), names=type(self).__name__, details={"ok": True})

    class ConcreteImpl(AbstractBase):
        def run(self):
            return 42

    for obj in (PlainDC(), ConcreteImpl()):
        html_out = obj._repr_html_()
        assert_valid_tvb_html(html_out)
        bundle = obj._repr_mimebundle_()
        assert "text/plain" in bundle
        assert "text/html" in bundle
        assert_valid_tvb_html(bundle["text/html"])


def test_format_value_types():
    assert format_value(None) == "None"
    assert format_value(True) == "True"
    assert format_value(float("nan")) == "NaN"
    assert format_value(float("inf")) == "inf"
    assert format_value(np.array([1.25])) == "1.25"
    assert format_value(np.array([1.0, 2.0, 3.0])) == "[1, 2, 3]"
    assert "(empty)" in format_value(np.zeros((0, 3)))
    assert "(NaN)" in format_value(np.array([[1.0, np.nan], [2.0, 3.0]]))
    mat = sp.csr_matrix(np.eye(5))
    s = format_value(mat)
    assert "sparse csr" in s
    assert "(5, 5)" in s
    assert "nnz=5" in s
    assert format_value("x" * 120, max_len=20).endswith("\u2026")


# ---------------------------------------------------------------------------
# HasTraits backward compatibility & fallback tests
# ---------------------------------------------------------------------------


def test_hastraits_legacy_fallback_unchanged():
    from tvb.simulator.models import Generic2dOscillator

    model = Generic2dOscillator()
    assert not hasattr(model, "_tvb_visual_block_")
    uuid_re = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
    norm_actual = uuid_re.sub("<UUID>", model._repr_html_())
    norm_legacy = uuid_re.sub("<UUID>", trait_object_repr_html(model))
    assert norm_actual == norm_legacy
    assert "tvb-top-container" not in model._repr_html_()


def test_hastraits_broken_visual_block_falls_back():
    class BrokenHT(HasTraits):
        x = Attr(int, default=1)

        def _tvb_visual_block_(self):
            raise RuntimeError("boom")

    obj = BrokenHT()
    html_out = obj._repr_html_()
    assert "<table>" in html_out
    assert "tvb-top-container" not in html_out


# ---------------------------------------------------------------------------
# Classic Simulator tests
# ---------------------------------------------------------------------------


def test_classic_simulator_unconfigured_and_configured():
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import coupling, integrators, models, monitors, simulator

    conn = Connectivity(
        weights=np.array([[0.0, 0.5], [0.5, 0.0]]),
        tract_lengths=np.array([[0.0, 10.0], [10.0, 0.0]]),
        region_labels=np.array(["R0", "R1"]),
        centres=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )
    sim = simulator.Simulator(
        model=models.Generic2dOscillator(),
        connectivity=conn,
        coupling=coupling.Linear(a=np.array([0.1])),
        integrator=integrators.HeunDeterministic(dt=0.5),
        monitors=(monitors.Raw(), monitors.TemporalAverage(period=1.0)),
        simulation_length=10.0,
    )

    # Unconfigured: strictly read-only (must NOT configure simulator)
    html_unconf = sim._repr_html_()
    assert_valid_tvb_html(html_unconf)
    assert "Unconfigured" in html_unconf
    assert "tvb-state-unready" in html_unconf
    assert sim.history is None
    assert "Generic2dOscillator" in html_unconf
    assert "HeunDeterministic" in html_unconf
    assert "TemporalAverage" in html_unconf

    # Configured
    sim.configure()
    html_conf = sim._repr_html_()
    assert_valid_tvb_html(html_conf)
    assert "Configured" in html_conf
    assert "tvb-state-ready" in html_conf


# ---------------------------------------------------------------------------
# Mosaic API tests
# ---------------------------------------------------------------------------


def test_mosaic_objects_rich_html():
    from tvb.datatypes.equations import PulseTrain
    from tvb.datatypes.patterns import StimuliRegion
    from tvb.simulator import integrators, models, monitors
    from tvb.simulator.mosaic import (
        InterProjection,
        IntraProjection,
        Linear,
        LocalConnectivityProjection,
        NetworkSet,
        Recorder,
        Sigmoidal,
        Simulator as MosaicSimulator,
        Stim,
        Subnetwork,
    )

    w2 = sp.csr_matrix(np.array([[0.0, 0.2], [0.2, 0.0]], dtype=np.float64))
    l2 = sp.csr_matrix(np.array([[0.0, 5.0], [5.0, 0.0]], dtype=np.float64))
    w_inter = sp.csr_matrix(np.array([[0.1, 0.0], [0.0, 0.1]], dtype=np.float64))

    cfun_lin = Linear(a=0.5, b=0.0)
    cfun_sig = Sigmoidal()
    assert_valid_tvb_html(cfun_lin._repr_html_())
    assert_valid_tvb_html(cfun_sig._repr_html_())
    assert "Linear" in cfun_lin._repr_html_()

    intra = IntraProjection(weights=w2, lengths=l2, cv=3.0, dt=0.5, source_cvar=np.array([0]), target_cvar=np.array([0]), cfun=cfun_lin)
    local_proj = LocalConnectivityProjection(matrix=sp.csr_matrix(np.eye(2)), n_vertices=2, n_rois=1)
    rec = Recorder(monitor=monitors.TemporalAverage(period=1.0))

    ctx = Subnetwork(
        name="cortex",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
        projections=[intra],
        local_connectivity=local_proj,
        monitors=[rec],
    )
    thal = Subnetwork(
        name="thalamus",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )

    stim_pat = StimuliRegion(
        temporal=PulseTrain(parameters={"onset": 1.0, "T": 10.0, "tau": 2.0, "amp": 1.0}),
        weight=np.array([1.0, 0.0]),
    )
    stim = Stim(stimulus=stim_pat, target=ctx, target_cvar=np.array([0]), projection_scale=0.5)
    ctx.stimuli = [stim]

    inter = InterProjection(
        source=ctx,
        target=thal,
        weights=w_inter,
        source_cvar=np.array([0]),
        target_cvar=np.array([0]),
        cfun=cfun_lin,
    )

    nets = NetworkSet(subnets=[ctx, thal], projections=[inter])
    msim = MosaicSimulator(
        nets=nets,
        monitors=[monitors.TemporalAverage(period=1.0)],
        simulation_length=5.0,
        backend="python",
    )

    # Unconfigured checks (also verifies Subnetwork <-> Stim cycle safety)
    for obj in (intra, inter, local_proj, rec, stim, ctx, nets, msim):
        out = obj._repr_html_()
        assert_valid_tvb_html(out)
    assert "Unconfigured" in msim._repr_html_()
    assert "cortex[0] \u2192 thalamus[0]" in inter._repr_html_()
    assert "intra[0]" in intra._repr_html_()

    # Configured check
    msim.configure()
    conf_out = msim._repr_html_()
    assert_valid_tvb_html(conf_out)
    assert "Configured" in conf_out
    assert "tvb-state-ready" in conf_out


# ---------------------------------------------------------------------------
# Fit API tests
# ---------------------------------------------------------------------------


def test_fit_value_and_result_objects():
    from tvb.inference.priors import Normal
    from tvb.simulator.fit.inference_bridge import InferencePrior
    from tvb.simulator.fit.linearized import LinearizedMoments
    from tvb.simulator.fit.optimizers import AdamWOptimizer, ScipyOptimizer
    from tvb.simulator.fit.params import FitParameter
    from tvb.simulator.fit.priors import (
        GaussianPrior,
        GraphLaplacianPrior,
        LaplacePrior,
        RegularizedHorseshoePrior,
    )
    from tvb.simulator.fit.result import FitEvalResult, FitResult
    from tvb.simulator.fit.targets import CustomTarget, FeatureTarget, TrajectoryTarget

    fp = FitParameter("cortex.a", bounds=(-2.0, 2.0), initial=0.5)
    traj_t = TrajectoryTarget(target_data=np.zeros((10, 1, 2, 1)), loss="mse")
    feat_t = FeatureTarget(feature="mean", target_value=np.zeros((1, 2)), loss="mse")
    cust_t = CustomTarget(fn=lambda y: (0.0, np.zeros_like(y)))

    g_pr = GaussianPrior("cortex.a", mean=0.0, std=1.0)
    l_pr = LaplacePrior("cortex.a", loc=0.0, scale=0.5)
    gl_pr = GraphLaplacianPrior("cortex.a", laplacian=np.eye(2), alpha=0.1)
    hs_pr = RegularizedHorseshoePrior("proj.weights", mode="collapsed")
    inf_pr = InferencePrior("cortex.a", marginal=Normal(0.0, 1.0, name="a"))

    opt1 = AdamWOptimizer(lr=1e-2, weight_decay=1e-4, lr_multipliers={"cortex.a": 0.5})
    opt2 = ScipyOptimizer(method="L-BFGS-B", maxiter=50)

    ev = FitEvalResult(
        loss=1.23,
        grad_z=np.array([0.1, -0.2]),
        theta=np.array([0.5, 0.2]),
        data_loss=1.0,
        prior_loss=0.23,
        target_losses=[1.0],
    )
    res_ok = FitResult(
        params={"cortex.a": np.array([0.5])},
        theta=np.array([0.5]),
        z=np.array([0.5]),
        loss=0.05,
        data_loss=0.04,
        prior_loss=0.01,
        success=True,
        n_iter=25,
        message="Converged cleanly",
        elapsed_seconds=0.42,
    )
    res_fail = FitResult(
        params={"cortex.a": np.array([0.5])},
        theta=np.array([0.5]),
        z=np.array([0.5]),
        loss=10.5,
        data_loss=10.0,
        prior_loss=0.5,
        success=False,
        n_iter=5,
        message="Max iterations reached",
    )
    lin = LinearizedMoments()

    for obj in (
        fp, traj_t, feat_t, cust_t, g_pr, l_pr, gl_pr, hs_pr, inf_pr,
        opt1, opt2, ev, res_ok, res_fail, lin,
    ):
        assert_valid_tvb_html(obj._repr_html_())
        bundle = obj._repr_mimebundle_()
        assert "text/html" in bundle
        assert "text/plain" in bundle

    assert "Converged" in res_ok._repr_html_()
    assert "Not converged" in res_fail._repr_html_()
    assert "FeatureTarget(mean)" in feat_t._repr_html_()


def test_fit_problem_and_shooting_problem_when_cpp_available():
    from tvb.simulator.fit._ext import HAS_CPP

    if not HAS_CPP:
        pytest.skip("_cpp extension not available")

    from tvb.simulator import integrators, models, monitors
    from tvb.simulator.fit import (
        FitParameter,
        FitProblem,
        GaussianPrior,
        ShootingProblem,
        TrajectoryTarget,
    )
    from tvb.simulator.mosaic import NetworkSet, Subnetwork

    sn = Subnetwork(
        name="s0",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )
    nets = NetworkSet(subnets=[sn], projections=[])
    target_arr = np.zeros((8, 1, 2, 1), dtype=np.float64)

    prob = FitProblem(
        nets,
        targets=[TrajectoryTarget(target_data=target_arr, monitor_idx=0)],
        params=[FitParameter("s0.a", bounds=(-2.0, 2.0))],
        priors=[GaussianPrior("s0.a", mean=0.0, std=1.0)],
        monitors=[monitors.Raw()],
        n_steps=8,
    )
    prob_html = prob._repr_html_()
    assert_valid_tvb_html(prob_html)
    assert "Compiled" in prob_html
    assert "ParamLayout" in prob_html
    assert "s0.a" in prob_html
    assert_valid_tvb_html(prob.layout._repr_html_())

    shoot = ShootingProblem(
        nets,
        target_data=target_arr,
        params=[FitParameter("s0.a", bounds=(-2.0, 2.0))],
        n_windows=2,
        monitors=[monitors.Raw()],
        steps_per_window=4,
    )
    shoot_html = shoot._repr_html_()
    assert_valid_tvb_html(shoot_html)
    assert "ShootingProblem" in shoot_html
    assert "2 windows" in shoot_html


# ---------------------------------------------------------------------------
# Inference API & datatypes tests
# ---------------------------------------------------------------------------


def test_inference_priors_pipeline_likelihood_cde_npe_and_datatypes():
    from tvb.datatypes.inference import (
        AmortizedPosterior,
        PosteriorCalibrationReport,
        PosteriorResult,
        SimulationBank,
    )
    from tvb.inference.cde import (
        AttnMAFEstimator,
        MAFEstimator,
        MDNEstimator,
        NSFEstimator,
    )
    from tvb.inference.features_pipeline import FeaturePipeline
    from tvb.inference.likelihood import GaussianObservationLikelihood, LogPosterior
    from tvb.inference.npe import NPE, Standardizer
    from tvb.inference.priors import (
        BoxUniform,
        Gamma,
        LogNormal,
        Normal,
        ProductPrior,
        TruncatedNormal,
    )

    p_unif = BoxUniform([0.0], [1.0], names=["g"])
    p_norm = Normal(0.0, 1.0, name="a")
    p_trunc = TruncatedNormal(0.0, 1.0, -2.0, 2.0, name="b")
    p_gamma = Gamma(2.0, 1.0, name="tau")
    p_logn = LogNormal(0.0, 0.5, name="sigma")
    prod_small = ProductPrior([p_unif, p_norm, p_gamma])
    prod_large = ProductPrior([Normal(0.0, 1.0, name=f"p{i}") for i in range(10)])

    for pr in (p_unif, p_norm, p_trunc, p_gamma, p_logn, prod_small, prod_large):
        out = pr._repr_html_()
        assert_valid_tvb_html(out)
    assert "tvb-parallel-multi" in prod_small._repr_html_()
    assert "tvb-data-table" in prod_large._repr_html_()

    fp1 = FeaturePipeline(["mean", "std", "fc"], burn_in_ms=50.0, spatial_reduction="mean")
    fp2 = FeaturePipeline({"eeg": ["mean", "psd"], "bold": ["fc"]}, fs={"eeg": 100.0, "bold": 1.0})
    assert_valid_tvb_html(fp1._repr_html_())
    assert_valid_tvb_html(fp2._repr_html_())

    lik = GaussianObservationLikelihood(lambda th: th[:2], y_obs=np.array([0.1, 0.2]), sigma_obs=0.5)
    lp = LogPosterior(prod_small, lik)
    assert_valid_tvb_html(lik._repr_html_())
    lp_html = lp._repr_html_()
    assert_valid_tvb_html(lp_html)
    assert "LogPosterior" in lp_html

    stdz = Standardizer(data=np.arange(12, dtype=np.float64).reshape(4, 3))
    assert_valid_tvb_html(stdz._repr_html_())
    assert "Fitted" in stdz._repr_html_()

    mdn = MDNEstimator(param_dim=2, feature_dim=4, n_components=2, hidden_dims=[8], backend="numpy")
    maf = MAFEstimator(param_dim=2, feature_dim=4, n_blocks=2, hidden_dims=[8], backend="numpy")
    nsf = NSFEstimator(param_dim=2, feature_dim=4, n_blocks=2, hidden_dims=[8], backend="numpy")
    attn = AttnMAFEstimator(param_dim=2, seq_len=3, token_dim=4, d_model=8, n_heads=2, enc_blocks=1, flow_blocks=1, hidden_dims=[8], backend="numpy")
    for est in (mdn, maf, nsf, attn):
        out = est._repr_html_()
        assert_valid_tvb_html(out)
        assert "Untrained" in out

    # NPE untrained & trained (tiny fast numpy fit)
    npe = NPE(
        estimator="MDN",
        ensemble_size=1,
        prior=ProductPrior([Normal(0.0, 1.0, name="p0"), Normal(0.0, 1.0, name="p1")]),
        backend="numpy",
        n_components=2,
        hidden_dims=[8],
    )
    untrained_html = npe._repr_html_()
    assert_valid_tvb_html(untrained_html)
    assert "Untrained" in untrained_html

    rng = np.random.default_rng(0)
    theta = rng.normal(size=(24, 2))
    x = theta @ np.array([[1.0, 0.5, -0.2], [0.0, 1.0, 0.3]]) + 0.1 * rng.normal(size=(24, 3))
    npe.train(theta, x, max_epochs=2, batch_size=12, val_fraction=0.25, seed=0)
    trained_html = npe._repr_html_()
    assert_valid_tvb_html(trained_html)
    assert "Trained" in trained_html
    assert "Standardizers" in trained_html

    # Inference HasTraits datatypes (empty & populated)
    bank_empty = SimulationBank()
    bank_pop = SimulationBank(
        theta=theta.astype(np.float32),
        features=x.astype(np.float32),
        param_names=["p0", "p1"],
        feature_names=["f0", "f1", "f2"],
    )
    ap_empty = AmortizedPosterior()
    ap_pop = AmortizedPosterior(
        estimator_kind="MDN",
        backend_kind="numpy",
        param_names=["p0", "p1"],
        tvbn_blob=np.frombuffer(b"demo-blob", dtype=np.uint8),
        loss_history=np.array([2.0, 1.5]),
    )
    cal_empty = PosteriorCalibrationReport()
    cal_pop = PosteriorCalibrationReport(
        param_names=["p0", "p1"],
        n_calibration=10,
        n_posterior_samples=50,
        ks_pvalues=np.array([0.42, 0.77]),
        shrinkage=np.full((10, 2), 0.8),
        zscore=np.zeros((10, 2)),
    )
    post_empty = PosteriorResult()
    post_pop = PosteriorResult(
        param_names=["p0", "p1"],
        samples=theta,
        map_estimate=np.array([0.1, -0.2]),
        posterior_mean=np.array([0.12, -0.18]),
        posterior_std=np.array([0.3, 0.25]),
        posterior_q05=np.array([-0.4, -0.6]),
        posterior_q50=np.array([0.1, -0.2]),
        posterior_q95=np.array([0.6, 0.2]),
    )

    for dt in (bank_empty, bank_pop, ap_empty, ap_pop, cal_empty, cal_pop, post_empty, post_pop):
        assert_valid_tvb_html(dt._repr_html_())

    assert "Empty" in bank_empty._repr_html_()
    assert "24/24 valid" in bank_pop._repr_html_()
    assert "Posterior Summary" in post_pop._repr_html_()
    assert "Calibration Diagnostics" in cal_pop._repr_html_()


# ---------------------------------------------------------------------------
# Code-review regression & edge-case tests
# ---------------------------------------------------------------------------


def test_partially_initialized_and_default_hastraits():
    from tvb.simulator import simulator
    from tvb.simulator.mosaic import (
        Coupling,
        InterProjection,
        IntraProjection,
        LocalConnectivityProjection,
        NetworkSet,
        Recorder,
        Simulator as MosaicSimulator,
        Stim,
        Subnetwork,
    )

    objs = [
        simulator.Simulator(),
        Subnetwork(),
        Subnetwork(name="ctx"),
        Subnetwork(name="ctx", nnodes=4),
        Recorder(),
        InterProjection(),
        IntraProjection(),
        LocalConnectivityProjection(),
        NetworkSet(),
        MosaicSimulator(),
        Stim(),
        Coupling(),
    ]
    for obj in objs:
        out = obj._repr_html_()
        assert_valid_tvb_html(out)
        assert "tvb-top-container" in out

    # Ensure internal gid UUID is never leaked on Mosaic Coupling
    from tvb.simulator.mosaic import Linear

    lin_html = Linear(a=0.5)._repr_html_()
    assert_valid_tvb_html(lin_html)
    assert "<th>gid</th>" not in lin_html


def test_strict_read_only_no_dict_or_rng_mutation():
    from tvb.datatypes.connectivity import Connectivity
    from tvb.simulator import integrators, simulator

    sim = simulator.Simulator(integrator=integrators.HeunStochastic(dt=0.5))
    conn = Connectivity()

    sim_dict_before = dict(sim.__dict__)
    integ_dict_before = dict(sim.integrator.__dict__)
    conn_dict_before = dict(conn.__dict__)
    np_rng_before = np.random.get_state()[1].copy()

    out = sim._repr_html_()
    assert_valid_tvb_html(out)
    assert_valid_tvb_html(html_repr(conn))

    assert set(sim.__dict__.keys()) == set(sim_dict_before.keys())
    assert set(sim.integrator.__dict__.keys()) == set(integ_dict_before.keys())
    assert set(conn.__dict__.keys()) == set(conn_dict_before.keys())
    assert np.array_equal(np.random.get_state()[1], np_rng_before)


def test_depth_limit_and_additional_xss_slots():
    class Chain(ReprHTMLMixin):
        def __init__(self, name, child=None):
            self.name = name
            self.child = child

        def __repr__(self):
            return f"<Chain name={self.name!r}>"

        def _tvb_visual_block_(self):
            kids = [self.child] if self.child is not None else []
            return VisualBlock("serial", kids, title=self.name)

    payload = '<img src=x onerror="alert(1)">'
    node = Chain(payload)
    for i in range(15):
        node = Chain(f"L{i}", node)

    out = node._repr_html_()
    assert_valid_tvb_html(out)
    assert 'class="tvb-cycle-ref"' in out
    assert "<img" not in out

    # Role labels, child subtitles, raw string details, headerless details, expanded
    blk = VisualBlock(
        "serial",
        [VisualBlock("single", (), details=payload, expanded=True)],
        names=[payload],
        subtitles=[payload],
        title="Root",
        details=DetailTable(headers=("h",), rows=()),
    )
    out2 = html_repr(blk)
    assert_valid_tvb_html(out2)
    assert "<img" not in out2
    assert "tvb-details-always" in out2


def test_format_value_edge_cases_and_mimebundle_filtering():
    assert format_value(np.float64(3.25)) == "3.25"
    assert format_value(np.int64(7)) == "7"
    assert format_value(np.bool_(False)) == "False"
    assert format_value(np.array(2.5)) == "2.5"
    assert "(all NaN)" in format_value(np.array([[np.nan, np.nan]]))
    assert "(non-finite)" in format_value(np.array([[np.nan, np.inf]]))

    cyc_list = []
    cyc_list.append(cyc_list)
    assert isinstance(format_value(cyc_list), str)

    cyc_dict = {}
    cyc_dict["self"] = cyc_dict
    assert isinstance(format_value(cyc_dict), str)

    class Demo(ReprHTMLMixin):
        def _tvb_visual_block_(self):
            return VisualBlock("single", (), names="Demo", expanded=True, details={"k": 1})

    d = Demo()
    assert list(d._repr_mimebundle_(include=["text/plain"]).keys()) == ["text/plain"]
    assert list(d._repr_mimebundle_(exclude=["text/html"]).keys()) == ["text/plain"]
    assert " checked>" in d._repr_html_()


def test_inference_and_fit_edge_cases():
    import warnings

    from tvb.datatypes.inference import (
        AmortizedPosterior,
        PosteriorCalibrationReport,
        PosteriorResult,
    )
    from tvb.inference.features_pipeline import FeaturePipeline
    from tvb.inference.likelihood import GaussianObservationLikelihood, LogPosterior
    from tvb.inference.npe import NPE
    from tvb.inference.priors import Normal
    from tvb.simulator.fit.params import FitParameter
    from tvb.simulator.fit.result import FitEvalResult
    from tvb.simulator.fit.targets import CustomTarget

    class CallableObj:
        def __call__(self, x):
            return 0.0, np.zeros_like(x)

    # 0-D / 2-D arrays & all-NaN / 0-row calibration without RuntimeWarning
    ap_2d = AmortizedPosterior(
        loss_history=np.array([[2.0, 1.5], [1.9, 1.4]]),
        val_loss_history=np.array(1.3),
        tvbn_blob=np.frombuffer(b"abcd", dtype=np.uint8),
    )
    cal_nan = PosteriorCalibrationReport(
        param_names=["p0", "p1"],
        n_calibration=2,
        n_posterior_samples=10,
        ks_pvalues=np.array([[0.2, 0.8]]),
        shrinkage=np.full((2, 2), np.nan),
        zscore=np.zeros((0, 2)),
    )
    post_0d = PosteriorResult(
        samples=np.array([[0.1], [0.2]]),
        map_estimate=np.array(0.15),
        posterior_mean=np.array([[0.15]]),
        posterior_std=np.array(0.05),
        posterior_q05=np.array(0.1),
        posterior_q95=np.array(0.2),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        for obj in (ap_2d, cal_nan, post_0d):
            assert_valid_tvb_html(obj._repr_html_())
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # Callables without __name__, full covariance likelihood, malformed bounds, NaN eval, NPE prior=None
    ct = CustomTarget(fn=CallableObj())
    fp_callable = FeaturePipeline([CallableObj()], voi_indices=[0])
    lik_full = GaussianObservationLikelihood(
        CallableObj(), y_obs=np.array([0.0, 1.0]), sigma_obs=np.eye(2)
    )
    lp_obj = LogPosterior(Normal(0.0, 1.0, name="a"), CallableObj())
    bad_fp = FitParameter("cortex.a", bounds=(2.0, 1.0))
    nan_ev = FitEvalResult(
        loss=float("nan"),
        grad_z=np.zeros(0),
        theta=np.array([0.0]),
        data_loss=float("nan"),
        prior_loss=0.0,
    )
    npe_noprior = NPE(estimator="MAF", ensemble_size=2, prior=None, backend="numpy")

    for obj in (ct, fp_callable, lik_full, lp_obj, bad_fp, nan_ev, npe_noprior):
        assert_valid_tvb_html(obj._repr_html_())
    assert "InvalidBounds" in bad_fp._repr_html_()
    assert "Non-finite" in nan_ev._repr_html_()
    assert "voi_indices" in fp_callable._repr_html_()


# ---------------------------------------------------------------------------
# Matrix heatmap PNG & distribution SVG sparkline tests
# ---------------------------------------------------------------------------


def test_connectivity_rich_html_heatmaps_and_read_only():
    import base64
    from tvb.datatypes.connectivity import Connectivity

    empty_conn = Connectivity()
    empty_dict = dict(empty_conn.__dict__)
    empty_html = empty_conn._repr_html_()
    assert_valid_tvb_html(empty_html)
    assert "Empty" in empty_html
    assert set(empty_conn.__dict__.keys()) == set(empty_dict.keys())

    pytest.importorskip("tvb_data")
    conn = Connectivity.from_file()
    conn_dict = dict(conn.__dict__)
    conn_html = conn._repr_html_()
    assert_valid_tvb_html(conn_html)
    assert set(conn.__dict__.keys()) == set(conn_dict.keys())
    assert "log1p" in conn_html
    assert "tvb-cbar-viridis" in conn_html
    assert "tvb-cbar-plasma" in conn_html
    assert " checked>" in conn_html  # expanded at root

    png_b64s = re.findall(r'src="data:image/png;base64,([A-Za-z0-9+/=]+)"', conn_html)
    assert len(png_b64s) == 2
    for b64 in png_b64s:
        raw = base64.b64decode(b64)
        assert raw.startswith(b"\x89PNG\r\n\x1a\n")
        assert b"IHDR" in raw
        assert b"IDAT" in raw
        assert b"IEND" in raw


def test_matrix_heatmap_dense_sparse_negative_and_nan():
    from tvb.basic.repr_html import matrix_heatmap_html

    # Empty returns None
    assert matrix_heatmap_html(np.zeros((0, 0)), title="empty") is None

    # Negative weights switch to diverging rdbu + ±log1p
    signed = np.array([[-2.0, 0.5], [1.0, 0.0]])
    snip_signed = matrix_heatmap_html(signed, title="signed", scale="log1p")
    assert snip_signed is not None
    assert "tvb-cbar-rdbu" in snip_signed.html
    assert "\u00b1log1p" in snip_signed.html

    # NaN handling & XSS escaping
    with_nan = np.array([[1.0, np.nan], [0.0, 2.0]])
    snip_nan = matrix_heatmap_html(with_nan, title='<script>"x"</script>', unit="mm")
    assert snip_nan is not None
    assert "<script>" not in snip_nan.html
    assert "NaN" in snip_nan.html

    # Large sparse matrix binned in O(nnz) without densifying
    big_sp = sp.diags([np.ones(1500), np.full(1499, 0.5)], [0, 1], format="csr")
    snip_sp = matrix_heatmap_html(big_sp, title="local", scale="log1p")
    assert snip_sp is not None
    assert "1500\u00d71500" in snip_sp.html


def test_distribution_and_histogram_svg_sparklines():
    from tvb.basic.repr_html import svg_distribution_pdf, svg_sample_histogram
    from tvb.datatypes.inference import PosteriorCalibrationReport, PosteriorResult
    from tvb.inference.priors import (
        BoxUniform,
        Gamma,
        LogNormal,
        Normal,
        ProductPrior,
        TruncatedNormal,
    )

    for kw in (
        dict(dist_kind="boxuniform", low=0.0, high=2.0),
        dict(dist_kind="normal", mu=-1.0, sigma=0.5),
        dict(dist_kind="truncatednormal", mu=0.0, sigma=1.0, low=-1.5, high=1.5),
        dict(dist_kind="lognormal", mu=0.0, sigma=0.4),
        dict(dist_kind="gamma", shape=0.5, rate=1.0),
        dict(dist_kind="gamma", shape=3.0, rate=1.5),
        dict(dist_kind="laplace", mu=0.0, sigma=0.5),
    ):
        snip = svg_distribution_pdf(**kw, show_bounds=True)
        assert snip is not None
        assert '<svg class="tvb-dist-svg"' in snip.html

    assert svg_distribution_pdf("normal", mu=0.0, sigma=-1.0) is None
    assert svg_sample_histogram(np.array([])) is None

    # Constant samples and NaN-mixed samples
    h_const = svg_sample_histogram(np.ones(10), map_val=1.0, q05=1.0, q95=1.0)
    assert h_const is not None
    assert "tvb-dist-marker" in h_const.html
    h_nan = svg_sample_histogram(np.array([0.1, np.nan, 0.5, 0.9]), uniform_ref=True)
    assert h_nan is not None
    assert "tvb-dist-ref" in h_nan.html

    # End-to-end integration in ProductPrior (>8), PosteriorResult, and PosteriorCalibrationReport
    big_prior = ProductPrior([Normal(0.0, 1.0, name=f"p{i}") for i in range(9)])
    bp_html = big_prior._repr_html_()
    assert_valid_tvb_html(bp_html)
    assert '<svg class="tvb-dist-svg"' in bp_html

    rng = np.random.default_rng(7)
    samps = rng.normal(size=(80, 2))
    post = PosteriorResult(
        param_names=["a", "b"],
        samples=samps,
        map_estimate=np.array([0.0, 0.1]),
        posterior_mean=samps.mean(axis=0),
        posterior_std=samps.std(axis=0),
        posterior_q05=np.quantile(samps, 0.05, axis=0),
        posterior_q95=np.quantile(samps, 0.95, axis=0),
    )
    post_html = post._repr_html_()
    assert_valid_tvb_html(post_html)
    assert '<svg class="tvb-dist-svg"' in post_html
    assert "tvb-dist-marker" in post_html
    assert "tvb-dist-ci" in post_html

    cal = PosteriorCalibrationReport(
        param_names=["a", "b"],
        n_calibration=30,
        n_posterior_samples=100,
        sbc_ranks=rng.integers(0, 100, size=(30, 2)),
        ks_pvalues=np.array([0.5, 0.7]),
        shrinkage=np.full((30, 2), 0.8),
        zscore=np.zeros((30, 2)),
    )
    cal_html = cal._repr_html_()
    assert_valid_tvb_html(cal_html)
    assert "SBC ranks" in cal_html
    assert "tvb-dist-ref" in cal_html


def test_svg_loss_curves_on_fit_result_and_inference():
    from tvb.basic.repr_html import svg_loss_curve
    from tvb.datatypes.inference import AmortizedPosterior
    from tvb.simulator.fit.result import FitResult

    assert svg_loss_curve([]) is None
    assert svg_loss_curve([1.0]) is None
    assert svg_loss_curve([np.nan, np.inf]) is None

    # Auto log scale (> 30x positive range)
    log_snip = svg_loss_curve(np.geomspace(10.0, 0.01, 40), title="loss")
    assert log_snip is not None
    assert "log" in log_snip.html
    assert '<svg class="tvb-curve-svg"' in log_snip.html

    # Negative NLL values + secondary validation curve (linear scale)
    lin_snip = svg_loss_curve(
        [2.5, 1.0, -0.5, -1.2],
        secondary=[2.6, 1.2, -0.2, -0.8],
        title="train NLL",
    )
    assert lin_snip is not None
    assert "tvb-curve-secondary" in lin_snip.html
    assert "dashed=val" in lin_snip.html

    # FitResult integration (both loss & grad norm curves, auto-expanded at root)
    fr = FitResult(
        params={"cortex.a": np.array([-1.8])},
        theta=np.array([-1.8]),
        z=np.array([-0.5]),
        loss=0.004,
        data_loss=0.0035,
        prior_loss=0.0005,
        success=True,
        n_iter=30,
        history_loss=list(np.geomspace(5.0, 0.004, 30)),
        history_grad_norm=list(np.geomspace(2.0, 0.001, 30)),
        elapsed_seconds=0.5,
    )
    fr_html = fr._repr_html_()
    assert_valid_tvb_html(fr_html)
    assert fr_html.count('<svg class="tvb-curve-svg"') == 2
    assert " checked>" in fr_html

    # AmortizedPosterior with train + val NLL curve
    ap = AmortizedPosterior(
        estimator_kind="MDN",
        backend_kind="numpy",
        tvbn_blob=np.frombuffer(b"demo", dtype=np.uint8),
        loss_history=np.array([3.0, 2.1, 1.4, 0.9]),
        val_loss_history=np.array([3.1, 2.3, 1.6, 1.1]),
    )
    ap_html = ap._repr_html_()
    assert_valid_tvb_html(ap_html)
    assert '<svg class="tvb-curve-svg"' in ap_html
    assert "tvb-curve-secondary" in ap_html


def test_networkset_combined_block_sparsity_spy_plot():
    import base64
    from tvb.simulator import integrators, models
    from tvb.simulator.mosaic import (
        InterProjection,
        IntraProjection,
        Linear,
        LocalConnectivityProjection,
        NetworkSet,
        Subnetwork,
    )

    # Empty NetworkSet produces no spy plot and still renders cleanly
    empty_nets = NetworkSet()
    empty_html = empty_nets._repr_html_()
    assert_valid_tvb_html(empty_html)
    assert "tvb-spy-svg" not in empty_html.split("</style>", 1)[1]

    # 3-subnetwork example with huge node-count disparity (log-scale block sizing)
    w_ctx = sp.diags([np.ones(64)], [1], shape=(64, 64), format="csr")
    w_thal = sp.csr_matrix(np.eye(6))
    w_ctx_stn = sp.csr_matrix(np.array([[1.0] * 64, [0.0] * 64]))
    w_stn_ctx = sp.csr_matrix(np.vstack([np.ones((4, 2)), np.zeros((60, 2))]))

    ctx = Subnetwork(
        name="ctx",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=64,
        projections=[IntraProjection(weights=w_ctx, source_cvar=np.array([0]), target_cvar=np.array([0]))],
        local_connectivity=LocalConnectivityProjection(matrix=sp.eye(64, format="csr"), n_vertices=64),
    )
    thal = Subnetwork(
        name="thalamus",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=6,
        projections=[IntraProjection(weights=w_thal, source_cvar=np.array([0]), target_cvar=np.array([0]))],
    )
    stn = Subnetwork(
        name="STN",
        model=models.Generic2dOscillator(),
        scheme=integrators.HeunDeterministic(dt=0.5),
        nnodes=2,
    )
    p1 = InterProjection(source=ctx, target=stn, weights=w_ctx_stn, source_cvar=np.array([0]), target_cvar=np.array([0]), cfun=Linear(a=0.3))
    p2 = InterProjection(source=stn, target=ctx, weights=w_stn_ctx, source_cvar=np.array([0]), target_cvar=np.array([0]))

    nets = NetworkSet(subnets=[ctx, thal, stn], projections=[p1, p2])
    out = nets._repr_html_()
    assert_valid_tvb_html(out)
    assert 'class="tvb-spy-svg"' in out
    assert "log-size" in out
    assert " checked>" in out  # auto-expanded at root
    assert "no projections" in out
    assert "ctx \u2192 STN" in out

    # Verify embedded RGBA PNG is valid
    m = re.search(r'href="data:image/png;base64,([A-Za-z0-9+/=]+)"', out)
    assert m is not None
    raw = base64.b64decode(m.group(1))
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"IHDR" in raw
    assert b"IDAT" in raw
    assert b"IEND" in raw

    # Direct XSS escaping test on network_sparsity_spy_html
    from types import SimpleNamespace
    from tvb.basic.repr_html import network_sparsity_spy_html

    fake_sn = SimpleNamespace(
        name='STN<"&>',
        nnodes=4,
        local_connectivity=None,
        projections=[SimpleNamespace(weights=sp.eye(4, format="csr"), scale=1.0, cfun=None)],
    )
    xss_snip = network_sparsity_spy_html([fake_sn], [], title='<script>"spy"</script>')
    assert xss_snip is not None
    assert "<script>" not in xss_snip.html
    assert "STN&lt;&quot;&amp;&gt;" in xss_snip.html




