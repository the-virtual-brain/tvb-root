# -*- coding: utf-8 -*-
"""Code generation, runtime fallback caching, backend independence, and packaging tests.

Covers build-time and runtime ``dfungen`` C++ emission, ``generic_model_table()``
metadata/fingerprint verification, runtime library caching and thread-safety,
pure-Python fallback and legacy-backend independence, and CMake/sdist/wheel/CI
distribution hygiene.

Top-level imports are intentionally minimal (stdlib, ``numpy``, ``pytest``,
``dfungen``, and lazy helper builders) so collection succeeds cleanly inside a
minimal wheel environment without optional test dependencies.
"""

from __future__ import annotations

import ast
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tvb.simulator.backend import cpp as cpp_pkg
from tvb.simulator.backend.cpp import dfungen
from ._cpp_helpers import (
    DELAY_STEPS_3,
    SURF_LOCAL_DENSE_6,
    SURF_VERTEX_RM_3,
    make_connectivity,
    make_synthetic_cortex,
    run_python_network,
)


# ---------------------------------------------------------------------------
# Constants, lazy dependency guards, fixtures & helpers
# ---------------------------------------------------------------------------


def _require_cpp():
    return pytest.importorskip("tvb.simulator.backend.cpp._cpp")


def _require_backend_pkg():
    pytest.importorskip("scipy")
    _require_cpp()
    from tvb.simulator.backend.cpp import backend as cppb
    return cppb


def _find_tvb_library_checkout() -> Path | None:
    """Locate the ``tvb_library`` checkout root, or return ``None`` in a wheel."""
    for base in (Path(__file__).resolve(), Path(dfungen.__file__).resolve()):
        for parent in base.parents:
            if (parent / "CMakeLists.txt").is_file() and (parent / "pyproject.toml").is_file():
                return parent
    return None


DT = 0.01
NSTEP = 20
NNODES = 3
GENERIC_FIRST = dfungen._FIRST_MODEL_ID
PROBE_NAME = "AaaProbe"
RUNTIME_MODEL_NAMES = (PROBE_NAME, "CoombesByrne", "DumontGutkin")
_PROBE_SOURCE = '''
"""A user-defined model, for tests of the runtime dfun fallback."""

import numpy
from tvb.basic.neotraits.api import NArray, List, Range, Final
from tvb.simulator.models.base import Model


class AaaProbe(Model):
    """Two state variables, one coupling term, three global parameters.

    Expression-driven like the stock generic models: ``state_variable_dfuns``
    is what makes it a dfungen candidate.  ``dfun`` exists only because
    ``Model.dfun`` is abstract; the mosaic/C++ backends never call it.
    """

    tau = NArray(label="tau", default=numpy.array([1.0]),
                 domain=Range(lo=0.01, hi=10.0, step=0.01))
    a = NArray(label="a", default=numpy.array([2.0]),
               domain=Range(lo=-10.0, hi=10.0, step=0.01))
    b = NArray(label="b", default=numpy.array([3.0]),
               domain=Range(lo=-10.0, hi=10.0, step=0.01))

    state_variables = ["x", "y"]
    _nvar = 2
    cvar = numpy.array([0], dtype="int32")
    state_variable_range = Final(
        label="State Variable ranges [lo, hi]",
        default={"x": numpy.array([-2.0, 2.0]), "y": numpy.array([-2.0, 2.0])},
    )
    state_variable_boundaries = Final(
        label="State Variable boundaries [lo, hi]",
        default={"x": numpy.array([-numpy.inf, numpy.inf]),
                 "y": numpy.array([-numpy.inf, numpy.inf])},
    )
    coupling_terms = Final(label="Coupling terms", default=["cx"])
    state_variable_dfuns = Final(
        label="Drift functions",
        default={"x": "(-x + a * y + cx) / tau + 0.0 * (x % 2.0)", "y": "b * x - y * y * y"},
    )
    variables_of_interest = List(
        of=str, label="VOI", choices=("x", "y"), default=("x", "y"))
    parameter_names = List(of=str, label="params", default="tau a b".split())

    def dfun(self, state_variables, coupling, local_coupling=0.0):
        x, y = state_variables
        return numpy.array([(-x + y * self.a[0] + coupling[0]) / self.tau[0],
                            self.b[0] * x - y ** 3])
'''
_SIG_RE = re.compile(r"[0-9a-f]{64}")
_SHADOW_SOURCE = '''
"""A class shadowing the stock CoombesByrne name with altered equations."""

from tvb.basic.neotraits.api import Final
from tvb.simulator.models.infinite_theta import CoombesByrne as _Real


class CoombesByrne(_Real):
    """Same parameter shape as the stock model, different dynamics."""

    state_variable_dfuns = Final(
        label="Drift functions (shadowed)",
        default={
            "r": "Delta / math.pi + 2 * V * r - g * r + 0.5 * eta",
            "V": "V**2 - math.pi**2 * r**2 + eta + (v_syn - V) * g "
                  "+ Coupling_Term_r",
            "g": "alpha * q",
            "q": "alpha * (k * math.pi * r - g - 2 * q)",
        },
    )
'''
_IDENTICAL_SOURCE = '''
"""A class shadowing the stock CoombesByrne name with identical equations."""

from tvb.basic.neotraits.api import Final
from tvb.simulator.models.infinite_theta import CoombesByrne as _Real


class CoombesByrne(_Real):
    """Bit-for-bit the stock expressions, re-declared under the same name."""

    state_variable_dfuns = Final(
        label="Drift functions (redeclared)",
        default={
            "r": "Delta / math.pi + 2 * V * r - g * r",
            "V": "V**2 - math.pi**2 * r**2 + eta + (v_syn - V) * g "
                  "+ Coupling_Term_r",
            "g": "alpha * q",
            "q": "alpha * (k * math.pi * r - g - 2 * q)",
        },
    )
'''
_REG_WEIGHTS_3 = np.array(
    [
        [0.0, 0.45, 0.20],
        [0.50, 0.0, 0.30],
        [0.15, 0.55, 0.0],
    ],
    dtype=np.float64,
)
_SURF_WEIGHTS_5 = np.array(
    [
        [0.0, 0.40, 0.20, 0.15, 0.05],
        [0.30, 0.0, 0.35, 0.0, 0.25],
        [0.10, 0.25, 0.0, 0.45, 0.15],
        [0.20, 0.0, 0.30, 0.0, 0.35],
        [0.15, 0.35, 0.10, 0.20, 0.0],
    ],
    dtype=np.float64,
)
_SURF_DELAY_STEPS_5 = np.array(
    [
        [0.0, 1.0, 3.0, 2.0, 4.0],
        [2.0, 0.0, 1.0, 3.0, 2.0],
        [3.0, 2.0, 0.0, 1.0, 4.0],
        [1.0, 4.0, 2.0, 0.0, 3.0],
        [4.0, 2.0, 3.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)
_SURF_FULL_RM_5 = np.array([0, 0, 1, 1, 2, 2, 3, 4], dtype=np.int32)


@pytest.fixture(scope="module")
def emitted_stock():
    """``emit_sources()`` for the stock model set: (source_text, meta).

    Taken once, before any test installs the probe model on the discovery
    path, so it is the stock model set the build emitted.  Scoped to the
    supported model set (``emit_sources(only_supported=True)``), exactly like
    the CMake build invokes ``--only-supported``.  The assertion below is what
    keeps a leaked probe from silently corrupting every test that compares
    against it.
    """
    pytest.importorskip("scipy")
    src, meta = dfungen.emit_sources(only_supported=True)
    assert PROBE_NAME not in meta, "probe model leaked into stock model discovery"
    return src, meta


@pytest.fixture(scope="module")
def probe_class(tmp_path_factory):
    """The user-defined model class, discoverable like a stock model.

    Its module lives in a temporary directory appended to
    ``tvb.simulator.models.__path__``, so ``dfungen``'s own
    ``pkgutil.iter_modules`` scan finds it — no discovery hook is faked.
    """
    pytest.importorskip("scipy")
    import tvb.simulator.models as _models_pkg

    pkg_dir = tmp_path_factory.mktemp("tvb_user_models")
    (pkg_dir / "aaa_probe.py").write_text(_PROBE_SOURCE, encoding="utf-8")
    _models_pkg.__path__.append(str(pkg_dir))
    try:
        module = importlib.import_module("tvb.simulator.models.aaa_probe")
        yield module.AaaProbe
    finally:
        _models_pkg.__path__.remove(str(pkg_dir))
        sys.modules.pop("tvb.simulator.models.aaa_probe", None)


@pytest.fixture
def isolated_backend(monkeypatch):
    """Per-test backend state: fresh ExprVm custom registry, tables, and cache dir."""
    import tempfile
    from pathlib import Path

    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    from tvb.simulator.backend.cpp import (
        _backend_models,
        expr_compiler,
        ir_adapters as _ir_adapters,
    )

    cache_dir = Path(tempfile.mkdtemp(prefix="tvb_buildgen_cache_"))
    saved = (
        cppb._BUILTIN_TABLE,
        _backend_models._BUILTIN_TABLE,
        CppBackend._CACHE_DIR,
        dict(_ir_adapters._CUSTOM_DFUN_CACHE),
    )
    monkeypatch.setenv("TVB_CPP_CACHE_DIR", str(cache_dir))
    CppBackend._CACHE_DIR = None
    _ir_adapters._CUSTOM_DFUN_CACHE.clear()
    expr_compiler.clear_custom_expr_cache()
    try:
        yield cache_dir
    finally:
        cppb._BUILTIN_TABLE = saved[0]
        _backend_models._BUILTIN_TABLE = saved[1]
        CppBackend._CACHE_DIR = saved[2]
        _ir_adapters._CUSTOM_DFUN_CACHE.clear()
        _ir_adapters._CUSTOM_DFUN_CACHE.update(saved[3])
        expr_compiler.clear_custom_expr_cache()


@pytest.fixture
def small_runtime_model_set(monkeypatch, probe_class):
    """Limit which models the runtime fallback compiles (speed, not coverage).

    Discovery stays real: the probe class comes from the module installed by
    :func:`probe_class`, and the stock models are ordinary configured
    instances.  Only the *number* of kernels handed to g++ is reduced.
    """
    def _small(strict=False):
        out = {}
        for name in RUNTIME_MODEL_NAMES:
            inst = (probe_class() if name == PROBE_NAME else _stock_class(name)())
            inst.configure()
            out[name] = inst
        return out

    monkeypatch.setattr(dfungen, "collect_models", _small)
    return _small


_STOCK_CLASSES = None

_REAL_COLLECT_MODELS = dfungen.collect_models

def _stock_classes():
    """Every stock model class, from dfungen's own discovery pass (cached).

    Cached as *classes* so each test gets a freshly configured instance and
    one test's parameter mutations cannot leak into another's run.
    """
    global _STOCK_CLASSES
    if _STOCK_CLASSES is None:
        _STOCK_CLASSES = {name: type(model)
                          for name, model in _REAL_COLLECT_MODELS().items()}
    return _STOCK_CLASSES

def _stock_class(name):
    return _stock_classes()[name]

def _stock_model(name):
    model = _stock_class(name)()
    model.configure()
    return model


def _network(models):
    from tvb.simulator.mosaic.network import NetworkSet
    from tvb.simulator.mosaic.subnetwork import Subnetwork
    from tvb.simulator.integrators import HeunDeterministic

    subnets = []
    for i, model in enumerate(models):
        sn = Subnetwork(name=f"S{i}", model=model,
                        scheme=HeunDeterministic(dt=DT), nnodes=NNODES)
        sn.configure()
        subnets.append(sn)
    ns = NetworkSet(subnets=subnets, projections=[])
    ns.configure()
    return ns


def _run_cpp(model):
    """cpp trajectory (nstep, n_svar, n_node, 1) for one subnet."""
    cppb = _require_backend_pkg()
    return np.asarray(cppb.CppBackend().run_network(_network([model]),
                                                     NSTEP)[0][1])


def _coombesbyrne_with_params(names):
    from tvb.simulator.models.infinite_theta import CoombesByrne
    model = CoombesByrne()
    model.configure()
    extra = np.array([1.5], dtype=np.float64)
    for name in names:
        if not hasattr(model, name):
            setattr(model, name, extra)
    model.parameter_names = list(names)
    return model


@pytest.fixture(scope="module")
def shadow_pkg(tmp_path_factory):
    """Modules whose ``CoombesByrne`` shadows the stock name.

    Two variants: ``shadow_coombes`` (altered equations) and
    ``identical_coombes`` (the stock equations re-declared).  Discovery never
    picks either up for emission - ``_collect_models`` keeps the first class
    it saw for a name, and the stock ``infinite_theta`` module is scanned
    before this temp dir - so the stock table stays authoritative; only
    ``_model_key`` resolves them, by name, through the built-in table.
    """
    pytest.importorskip("scipy")
    import tvb.simulator.models as _models_pkg

    pkg_dir = tmp_path_factory.mktemp("tvb_shadow_models")
    (pkg_dir / "shadow_coombes.py").write_text(_SHADOW_SOURCE, encoding="utf-8")
    (pkg_dir / "identical_coombes.py").write_text(
        _IDENTICAL_SOURCE, encoding="utf-8")
    _models_pkg.__path__.append(str(pkg_dir))
    try:
        module = importlib.import_module("tvb.simulator.models.shadow_coombes")
        identical = importlib.import_module(
            "tvb.simulator.models.identical_coombes")
        yield type("ShadowPkg", (), {
            "altered": module.CoombesByrne,
            "identical": identical.CoombesByrne,
        })()
    finally:
        _models_pkg.__path__.remove(str(pkg_dir))
        sys.modules.pop("tvb.simulator.models.shadow_coombes", None)
        sys.modules.pop("tvb.simulator.models.identical_coombes", None)


def _make_g2d_ic(horizon: int, n_nodes: int = 3) -> np.ndarray:
    base_v = np.linspace(-0.85, -0.35, n_nodes, dtype=np.float64)
    base_w = np.linspace(0.35, 0.75, n_nodes, dtype=np.float64)
    ic = np.zeros((horizon, 2, n_nodes, 1), dtype=np.float64)
    for t in range(horizon):
        ic[t, 0, :, 0] = base_v + 0.03 * t
        ic[t, 1, :, 0] = base_w - 0.02 * t
    return ic.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------------------
# Build-time and runtime dfungen codegen, fingerprints, and cache
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_name", ["CoombesByrne", "DumontGutkin", "GastSollaKennedy"])
def test_stock_generic_model_needs_no_compiler(model_name, isolated_backend,
                                               monkeypatch):
    """A generic-route model runs cleanly with subprocess & ExprVm compiler untouched."""
    import subprocess
    from tvb.simulator.backend.cpp import expr_compiler

    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    calls = []

    def no_custom_compile(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError(
            "expr_compiler must not run for a built-in generic model")

    def no_subprocess(*args, **kwargs):
        raise AssertionError(
            "subprocess compiler must never be invoked for a built-in model")

    monkeypatch.setattr(expr_compiler, "ensure_custom_expr_model", no_custom_compile)
    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)

    builtin = cppb._builtin_model_table()
    assert model_name not in cppb._MODEL_IDS, "not a generic-route model"
    assert model_name in builtin, "extension carries no built-in kernel for it"

    out = CppBackend().run_network(_network([_stock_model(model_name)]),
                                         NSTEP)
    data = np.asarray(out[0][1])
    n_voi = len(_stock_model(model_name).variables_of_interest)
    assert data.shape == (NSTEP, n_voi, NNODES, 1)
    assert int(builtin[model_name]["n_svar"]) >= n_voi
    assert np.all(np.isfinite(data))
    assert np.any(data != 0.0), "model did not simulate"

    assert calls == [], f"runtime custom compilation was requested: {calls}"
    assert not expr_compiler.has_custom_expr_model(model_name)
    generated = sorted(p.name for p in isolated_backend.rglob("models_gen.*"))
    assert generated == [], f"unexpected legacy runtime artifacts in cache dir: {generated}"


def test_builtin_table_matches_emitted_metadata(emitted_stock):
    """``generic_model_table()`` == ``emit_sources()[1]``, ids 100.. contiguous.

    The table the extension exposes is read out of the compiled metadata
    table, which ``emit_sources`` builds from the same dict it returns to
    Python.  If either side drifts — an id reassigned, a parameter renamed, a
    count off by one — the backend would pack parameters for one kernel and
    dispatch another.
    """
    cppb = _require_backend_pkg()
    _cpp = _require_cpp()
    src, meta = emitted_stock
    table = _cpp.generic_model_table()

    expected_generic = dfungen._SUPPORTED_MODEL_CLASSES - set(cppb._MODEL_IDS)
    expected_n = len(expected_generic)
    assert table, "extension carries no built-in generic model table"
    assert len(table) == expected_n >= 27, (
        f"built-in coverage shrank: {len(table)} models "
        f"(the supported stock set has {expected_n})"
    )
    assert set(table) == set(meta)
    assert len(table) == len(meta), (sorted(table), sorted(meta))

    ids = sorted(int(m["mid"]) for m in table.values())
    assert ids == list(range(GENERIC_FIRST, GENERIC_FIRST + len(ids))), ids

    for name, expected in sorted(meta.items()):
        got = table[name]
        for key in ("mid", "n_parm", "n_cvar", "n_svar"):
            assert int(got[key]) == int(expected[key]), (name, key, got[key],
                                                         expected[key])
        assert [str(p) for p in got["parm_names"]] == [
            str(p) for p in expected["parm_names"]], (name, got["parm_names"],
                                                      expected["parm_names"])
        # the dfun fingerprint travels through the same table
        assert str(got["signature"]) == str(expected["signature"]), name
        # the kernel the id names is the kernel the metadata describes
        assert f"dfun_gen_{expected['mid']}" in src


def test_emitted_entry_symbol_matches_the_core_declaration():
    """The name the build emits under is the name ``tvb_abi.hpp`` / ``nb_ir.cpp`` declares.

    CMake runs ``dfungen --entry-name tvb_builtin_dfun``, and ``tvb_abi.hpp``
    (included by ``nb_ir.cpp``) redeclares that symbol under ``TVB_HAVE_BUILTIN_GEN``.
    The two are kept in step by convention, so a rename on either side would
    link an extension whose generated kernels are never dispatched — a silent
    fallback to runtime ``ExprVm`` compilation.  This checks both sides of the seam.
    """
    build_src, _ = dfungen.emit_sources(models={},
                                        entry_name="tvb_builtin_dfun")
    assert "int tvb_builtin_dfun(int model_id," in build_src

    pkg_dir = Path(cpp_pkg.__file__).parent
    core_src = (pkg_dir / "src" / "nb_ir.cpp").read_text()
    abi_src = (pkg_dir / "tvb_abi.hpp").read_text()
    assert '#include "../tvb_abi.hpp"' in core_src
    assert "#ifdef TVB_HAVE_BUILTIN_GEN" in abi_src
    assert "int tvb_builtin_dfun(int model_id," in abi_src
    assert "int tvb_builtin_count(void);" in abi_src
    assert "const tvb_gen_entry *tvb_builtin_entry(int idx);" in abi_src

    # the struct the build emits and the one tvb_abi.hpp declares must carry
    # the same fields (they are the same struct across the TU boundary); the
    # signature field is where the dfun fingerprint rides through to
    # generic_model_table()
    assert "const char *signature;" in build_src
    assert "const char *signature;" in abi_src

    with pytest.raises(ValueError, match="entry symbol"):
        dfungen.emit_sources(models={}, entry_name="not an identifier")


def test_backend_uses_the_builtin_table_as_authority(emitted_stock):
    """``_model_key`` returns the built-in id/shape for a stock generic model.

    Without this the backend would go through the runtime library for models
    the extension already carries — i.e. it would need a compiler again.
    """
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    _cpp = _require_cpp()
    _, meta = emitted_stock
    table = _cpp.generic_model_table()
    backend = CppBackend()
    # only models without a hand-written kernel: those take precedence over
    # the built-in generic table (see _model_key's resolution order)
    generic_only = sorted(name for name in meta if name not in cppb._MODEL_IDS)
    assert len(generic_only) >= 4, generic_only
    for name in generic_only:
        model_id, n_parm, n_cvar, n_svar, parm = backend._model_key(
            _stock_model(name))
        assert model_id == int(table[name]["mid"])
        assert model_id == int(meta[name]["mid"])
        assert n_parm == len(meta[name]["parm_names"])
        assert n_cvar == int(meta[name]["n_cvar"])
        assert n_svar == int(meta[name]["n_svar"])
        assert list(parm) == list(meta[name]["parm_names"])
        assert model_id >= GENERIC_FIRST


def test_hand_written_kernels_take_precedence_over_the_builtin_table():
    """Only the 3 custom kernels stay hand-written.

    The 10 former duplicate hand-written models (JansenRit, WilsonCowan,
    Epileptor, MontbrioPazoRoxin, ...) are retired and resolve directly to
    their built-in generated kernels (id >= GENERIC_FIRST), while the 3 custom
    C++ kernels (ZerlautAdaptationFirstOrder, ZerlautAdaptationSecondOrder,
    CerebellarMF) keep their hand-written ids 10..12 with zero overlap.
    """
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    _cpp = _require_cpp()
    table = _cpp.generic_model_table()
    backend = CppBackend()
    assert set(cppb._MODEL_IDS) == {
        "ZerlautAdaptationFirstOrder",
        "ZerlautAdaptationSecondOrder",
        "CerebellarMF",
    }
    assert sorted(set(cppb._MODEL_IDS) & set(table)) == []
    from tvb.simulator import models as tvb_models
    for name, expected_id in cppb._MODEL_IDS.items():
        m = getattr(tvb_models, name)()
        m.configure()
        model_id = backend._model_key(m)[0]
        assert model_id == expected_id < GENERIC_FIRST
    for name in ("MontbrioPazoRoxin", "JansenRit", "WilsonCowan", "Epileptor"):
        model_id = backend._model_key(_stock_model(name))[0]
        assert model_id == int(table[name]["mid"]) >= GENERIC_FIRST


def test_user_model_ids_are_disjoint_from_builtin_range(probe_class,
                                                        isolated_backend):
    """``AaaProbe`` registers dynamically at `id >= FIRST_DYNAMIC_CUSTOM_MODEL_ID`."""
    from tvb.simulator.backend.cpp import expr_compiler

    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    ir = _require_cpp().ir
    builtin = cppb._builtin_model_table()
    max_builtin = max(int(m["mid"]) for m in builtin.values())
    assert max_builtin == GENERIC_FIRST + len(builtin) - 1

    # stock trajectory with no custom ExprVm models registered
    before = _run_cpp(_stock_model("CoombesByrne"))
    assert not expr_compiler.has_custom_expr_model(PROBE_NAME)

    # running the user model registers it via in-process ExprVm at >= 10000
    probe_out = np.asarray(
        CppBackend().run_network(_network([probe_class()]), NSTEP)[0][1])
    assert probe_out.shape == (NSTEP, 2, NNODES, 1)
    assert np.all(np.isfinite(probe_out))

    assert expr_compiler.has_custom_expr_model(PROBE_NAME)
    mi = ir.find_model_by_name(PROBE_NAME)
    assert mi is not None
    assert mi.id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID > max_builtin

    # stock models still resolve to the built-in table
    model_id, n_parm, _cvar, _svar, parm = CppBackend()._model_key(
        _stock_model("CoombesByrne"))
    assert model_id == int(builtin["CoombesByrne"]["mid"])
    assert list(parm) == list(builtin["CoombesByrne"]["parm_names"])
    assert n_parm == len(parm)

    after = _run_cpp(_stock_model("CoombesByrne"))
    np.testing.assert_array_equal(after, before)


def test_emit_sources_rejects_ids_below_the_generic_range():
    """``start_id < 100`` is refused, not silently emitted into dead code.

    Ids below 100 are the hand-written kernels' range in _core.cpp: a
    generated kernel there would never be dispatched, so the emission fails
    instead of producing a table nobody reads.
    """
    pytest.importorskip("scipy")
    for bad in (0, 99, GENERIC_FIRST - 1):
        with pytest.raises(ValueError, match="start_id"):
            dfungen.emit_sources(models={}, start_id=bad)
    # the boundary itself is fine
    _src, meta = dfungen.emit_sources(models={}, start_id=GENERIC_FIRST)
    assert meta == {}


@pytest.mark.parametrize("start_id", [GENERIC_FIRST, 127, 130])
def test_emit_sources_gap_pads_the_dispatch_table(start_id,
                                                  small_runtime_model_set):
    """Gap slots pad the dispatch table; the metadata table stays compact.

    Asserted on the emitted text only — no compiler needed.  ``_dfuns`` is
    indexed by ``id - 100`` so it must cover the ids this TU does *not* own
    with ``nullptr`` (the entry returns 0 for them, letting the built-in
    table serve those ids).  ``_tvb_gen`` holds one row per emitted model, so
    ``N_GEN_MODELS`` (metadata rows) and ``N_GEN_DFUNS`` (slots) differ
    exactly by the gap.
    """
    pytest.importorskip("scipy")
    models = small_runtime_model_set()
    src, meta = dfungen.emit_sources(models, start_id=start_id)

    n_models = int(re.search(r"#define N_GEN_MODELS (\d+)", src).group(1))
    n_slots = int(re.search(r"#define N_GEN_DFUNS (\d+)", src).group(1))
    assert n_models == len(meta) == len(models)
    gap = start_id - GENERIC_FIRST
    assert n_slots == gap + n_models
    if gap:
        assert n_slots != n_models
    else:
        assert n_slots == n_models

    block = re.search(r"static dfun_fn_t _dfuns\[\] = \{\n(.*?)\n\};", src,
                      re.S).group(1)
    rows = [ln.strip().rstrip(",") for ln in block.splitlines() if ln.strip()]
    assert len(rows) == n_slots
    assert rows[:gap] == ["nullptr"] * gap
    assert rows[gap:] == [f"dfun_gen_{m['mid']}" for m in meta.values()]
    assert rows.count("nullptr") == gap

    # ids in the gap fall through instead of calling a null pointer
    assert "if (idx < 0 || idx >= N_GEN_DFUNS) return 0;" in src
    assert "if (fn == nullptr) return 0;" in src

    # metadata rows carry the ids the kernels were emitted under
    for name, m in meta.items():
        assert m["mid"] == start_id + sorted(models).index(name)
        assert re.fullmatch(r"[0-9a-f]{64}", str(m["signature"]))
        row = ('{"%s", %d, %d, %d, %d, _tvb_parm_names_%d, "%s"},' % (
            name, m["mid"], m["n_parm"], m["n_cvar"], m["n_svar"],
            m["mid"], m["signature"]))
        assert row in src

    # the runtime entry symbol is the one the core injects a pointer for
    assert "int tvb_generic_dfun(int model_id," in src


def test_custom_expr_falls_back_cleanly_without_builtin_or_subprocess(
        isolated_backend, probe_class, monkeypatch):
    """Emptied built-in metadata routes custom models to ExprVm without subprocesses."""
    import subprocess
    from tvb.simulator.backend.cpp import _backend_models, expr_compiler

    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    ir = _require_cpp().ir

    def no_subprocess(*args, **kwargs):
        raise AssertionError("No subprocess compiler may be spawned")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)
    monkeypatch.setattr(cppb, "_BUILTIN_TABLE", {})
    monkeypatch.setattr(_backend_models, "_BUILTIN_TABLE", {})
    assert cppb._builtin_model_table() == {}

    model = probe_class()
    model.configure()
    out = CppBackend().run_network(_network([model]), NSTEP)
    data = np.asarray(out[0][1])
    assert data.shape == (NSTEP, 2, NNODES, 1)
    assert np.all(np.isfinite(data))
    assert expr_compiler.has_custom_expr_model(PROBE_NAME)
    mi = ir.find_model_by_name(PROBE_NAME)
    assert mi is not None and mi.id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID
    assert not list(isolated_backend.rglob("models_gen.*"))


@pytest.mark.parametrize("mutate, reason", [
    pytest.param(lambda p: list(p) + ["bogus"], "parameter(s)",
                 id="extra-parameter"),
    pytest.param(lambda p: ["etax" if n == "eta" else n for n in p],
                 "packs", id="renamed-parameter"),
])
def test_parameter_packing_mismatch_names_the_model(mutate, reason):
    """A model whose parameters disagree with its kernel fails, naming both.

    ``parr`` is indexed positionally, so a count mismatch reads past the end
    of the packed array and a name mismatch lands values in the wrong slots —
    both produce wrong dynamics rather than an error, unless the table is
    consulted.  The failure must name the model and show both lists.
    """
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    table = cppb._builtin_model_table()["CoombesByrne"]
    expected = [str(p) for p in table["parm_names"]]
    model = _coombesbyrne_with_params(mutate(expected))

    with pytest.raises(ValueError) as excinfo:
        CppBackend()._model_key(model)

    message = str(excinfo.value)
    assert "CoombesByrne" in message
    assert reason in message
    assert "bogus" in message or "etax" in message
    for name in expected:
        assert name in message


def test_matching_parameters_are_accepted():
    """The same check passes for an unmodified stock model."""
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    table = cppb._builtin_model_table()["CoombesByrne"]
    model = _coombesbyrne_with_params([str(p) for p in table["parm_names"]])
    model_id, n_parm, _cvar, _svar, parm = CppBackend()._model_key(model)
    assert model_id == int(table["mid"])
    assert list(parm) == [str(p) for p in table["parm_names"]]
    assert n_parm == len(parm)


def test_runtime_fallback_model_matches_python(probe_class, isolated_backend,
                                               monkeypatch):
    """An ExprVm custom model matches pure-Python NetworkSet without subprocesses."""
    import subprocess
    from tvb.simulator.backend.cpp import expr_compiler

    def no_subprocess(*args, **kwargs):
        raise AssertionError("No subprocess compiler may be spawned for ExprVm")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)

    model = probe_class()
    model.configure()
    cpp_data = _run_cpp(model)
    py_data = np.asarray(
        run_python_network(_network([model]), NSTEP)[0][1]
    )

    assert cpp_data.shape == py_data.shape
    assert expr_compiler.has_custom_expr_model(PROBE_NAME)
    np.testing.assert_allclose(cpp_data, py_data, rtol=1e-3, atol=1e-4,
                               err_msg="ExprVm custom dfun diverged from "
                                       "the pure-Python reference")


def test_builtin_table_signatures_are_64_hex(emitted_stock):
    """Every ``generic_model_table()`` entry carries a 64-hex signature.

    The signature is stored in meta at emission, emitted into the table row
    (the struct field ``_core.cpp`` redeclares) and read back out of the
    extension.  A missing field would mean the emitted TU and the extension
    disagree about the struct layout.
    """
    _cpp = _require_cpp()
    src, meta = emitted_stock
    table = _cpp.generic_model_table()
    assert table, "extension carries no built-in generic model table"
    for name, rec in table.items():
        sig = str(rec.get("signature") or "")
        assert _SIG_RE.fullmatch(sig), (name, sig)
        assert sig == str(meta[name]["signature"]), name
    # the emitted TU really carries the field in its metadata rows
    assert "const char *signature;" in src


def test_builtin_table_signatures_match_model_dfun_signature(emitted_stock):
    """Emission- and validation-side fingerprints agree for every built-in.

    ``kernel_def_fingerprint`` is the canonical kernel-definition fingerprint;
    the meta dict and the extension table were both produced by it at emission
    time, so recomputing it on a fresh instance of the same class must
    reproduce the stored value for all supported stock generic models
    (27 models, ids 100..126) - otherwise the guard would reject stock models.
    """
    _cpp = _require_cpp()
    _, meta = emitted_stock
    table = _cpp.generic_model_table()
    ids = sorted(int(m["mid"]) for m in meta.values())
    assert ids == list(range(GENERIC_FIRST, GENERIC_FIRST + len(ids))), ids
    for name, m in sorted(meta.items()):
        got = dfungen.kernel_def_fingerprint(_stock_model(name))
        assert _SIG_RE.fullmatch(got), name
        assert got == str(m["signature"]) == str(table[name]["signature"]), name


def test_model_dfun_signature_is_stable_and_sensitive(shadow_pkg):
    """Recomputation is stable; one changed expression flips the fingerprint.

    Same class instantiated twice -> same signature; a class re-declaring the
    stock equations under the stock name -> same as the real model; the
    altered variant -> different, even though its parameters, state variables
    and coupling terms are identical.
    """
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    real = _stock_model("CoombesByrne")
    s_real = dfungen.kernel_def_fingerprint(real)
    assert dfungen.kernel_def_fingerprint(real) == s_real

    altered = shadow_pkg.altered()
    altered.configure()
    identical = shadow_pkg.identical()
    identical.configure()

    assert type(altered).__name__ == "CoombesByrne"
    assert type(identical).__name__ == "CoombesByrne"
    # same parameter shape as the stock kernel table
    table = cppb._builtin_model_table()["CoombesByrne"]
    parm = CppBackend()._packing_parm_names(altered, table)
    assert CppBackend()._packing_parm_names(
        identical, table) == parm == [str(p) for p in table["parm_names"]]

    s_altered = dfungen.kernel_def_fingerprint(altered)
    s_identical = dfungen.kernel_def_fingerprint(identical)
    assert len(s_real) == len(s_altered) == 64
    assert s_identical == s_real
    assert s_altered != s_real


def test_shadowing_class_with_different_equations_raises(shadow_pkg):
    """A same-named class with different equations fails, naming the model.

    This is the hole the fingerprint guard closes: before it, the altered
    class resolved to the stock built-in id because its parameter shape
    matched and it silently ran the stock kernel.
    """
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    model = shadow_pkg.altered()
    model.configure()

    with pytest.raises(ValueError) as excinfo:
        CppBackend()._model_key(model)

    message = str(excinfo.value)
    assert "CoombesByrne" in message
    assert "different equations" in message
    assert re.search(r"[0-9a-f]{64} != [0-9a-f]{64}", message)


def test_identical_class_is_accepted(shadow_pkg):
    """The same class name with the stock equations still resolves normally.

    A faithful re-declaration (a subclass overriding ``state_variable_dfuns``
    with byte-identical values) has the same fingerprint as the kernel it
    resolves to, so the guard must let it through to the built-in id and
    packing order.
    """
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    model = shadow_pkg.identical()
    model.configure()

    table = cppb._builtin_model_table()["CoombesByrne"]
    model_id, n_parm, n_cvar, n_svar, parm = CppBackend()._model_key(
        model)
    assert model_id == int(table["mid"]) >= GENERIC_FIRST
    assert n_parm == len(table["parm_names"])
    assert n_cvar == int(table["n_cvar"])
    assert n_svar == int(table["n_svar"])
    assert list(parm) == [str(p) for p in table["parm_names"]]


def test_model_dfun_signature_invariant_to_spatial_parameters():
    """Converting parameters between scalar and spatial arrays keeps signature and slot order.

    ``Model.global_parameter_names`` and ``Model.spatial_parameter_names``
    partition ``model.parameter_names`` by array size, so setting a parameter
    to a per-node vector moves it from global to spatial.  Neither
    ``kernel_def_fingerprint`` nor emitted ``parm_names`` slot ordering may
    change when a leading, middle, or trailing parameter becomes spatial.
    """
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    from tvb.simulator.models.gast_solla_kennedy import GastSollaKennedy
    from tvb.simulator.models.infinite_theta import CoombesByrne

    cb_scalar = CoombesByrne()
    cb_scalar.configure()
    cb_sig = dfungen.kernel_def_fingerprint(cb_scalar)
    _, cb_meta_scalar = dfungen.emit_sources(models={"CoombesByrne": cb_scalar})

    for kwargs in (
        {"eta": np.array([-5.0, -4.0, -3.0])},
        {"Delta": np.array([0.4, 0.5, 0.6])},
        {"Delta": np.array([0.4, 0.5, 0.6]), "eta": np.array([-5.0, -4.0, -3.0])},
    ):
        cb_spat = CoombesByrne(**kwargs)
        cb_spat.configure()
        assert cb_spat.spatial_parameter_names
        assert dfungen.kernel_def_fingerprint(cb_spat) == cb_sig
        _, cb_meta_spat = dfungen.emit_sources(models={"CoombesByrne": cb_spat})
        assert cb_meta_spat["CoombesByrne"]["parm_names"] == cb_meta_scalar["CoombesByrne"]["parm_names"]
        assert cb_meta_spat["CoombesByrne"]["signature"] == cb_sig
        model_id, n_parm, _cvar, _svar, parm = CppBackend()._model_key(cb_spat)
        assert model_id == int(cppb._builtin_model_table()["CoombesByrne"]["mid"])
        assert n_parm == len(parm)
        assert list(parm) == cb_meta_scalar["CoombesByrne"]["parm_names"]

    gsk_scalar = GastSollaKennedy()
    gsk_scalar.configure()
    gsk_sig = dfungen.kernel_def_fingerprint(gsk_scalar)
    _, gsk_meta_scalar = dfungen.emit_sources(models={"GastSollaKennedy": gsk_scalar})

    for kwargs in (
        {"I": np.array([1.0, 2.0, 3.0])},
        {"C": np.array([10.0, 12.0, 14.0]), "I_i": np.array([0.0, 1.0, 2.0])},
    ):
        gsk_spat = GastSollaKennedy(**kwargs)
        gsk_spat.configure()
        assert gsk_spat.spatial_parameter_names
        assert dfungen.kernel_def_fingerprint(gsk_spat) == gsk_sig
        _, gsk_meta_spat = dfungen.emit_sources(models={"GastSollaKennedy": gsk_spat})
        assert gsk_meta_spat["GastSollaKennedy"]["parm_names"] == gsk_meta_scalar["GastSollaKennedy"]["parm_names"]
        assert gsk_meta_spat["GastSollaKennedy"]["signature"] == gsk_sig
        model_id, n_parm, _cvar, _svar, parm = CppBackend()._model_key(gsk_spat)
        assert model_id == int(cppb._builtin_model_table()["GastSollaKennedy"]["mid"])
        assert n_parm == len(parm)
        assert list(parm) == gsk_meta_scalar["GastSollaKennedy"]["parm_names"]


def test_model_dfun_signature_sensitive_to_constants_mode_and_derived_matrices():
    """Genuine changes to constants, dfun_mode, or parm set flip kernel_def_fingerprint;
    runtime derived-matrix mutations keep kernel_def_fingerprint invariant while flipping
    configured_instance_fingerprint (and legacy model_dfun_signature)."""
    pytest.importorskip("scipy")
    from tvb.basic.neotraits.api import Final
    from tvb.simulator.models.k_ion_exchange import KIonEx
    from tvb.simulator.models.stefanescu_jirsa import ReducedSetFitzHughNagumo

    class MutConstKIonEx(KIonEx):
        dfun_constants = Final(
            label="Physical constants (mutated)",
            default={**KIonEx.dfun_constants.default, "g_Cl": 9.9},
        )

    kion_base = KIonEx()
    kion_base.configure()
    kion_mut = MutConstKIonEx()
    kion_mut.configure()
    assert dfungen.kernel_def_fingerprint(kion_mut) != dfungen.kernel_def_fingerprint(kion_base)

    rsfn_base = ReducedSetFitzHughNagumo()
    rsfn_base.configure()
    kdf_rsfn = dfungen.kernel_def_fingerprint(rsfn_base)
    inst_rsfn = dfungen.configured_instance_fingerprint(rsfn_base)

    rsfn_dm = ReducedSetFitzHughNagumo()
    rsfn_dm.configure()
    rsfn_dm.e_i = rsfn_dm.e_i + 0.1
    assert dfungen.kernel_def_fingerprint(rsfn_dm) == kdf_rsfn
    assert dfungen.configured_instance_fingerprint(rsfn_dm) != inst_rsfn

    rsfn_mode = ReducedSetFitzHughNagumo()
    rsfn_mode.configure()
    rsfn_mode.dfun_mode = None
    assert dfungen.kernel_def_fingerprint(rsfn_mode) != kdf_rsfn

    cb_base = _stock_model("CoombesByrne")
    cb_extra = _coombesbyrne_with_params(list(cb_base.parameter_names) + ["bogus"])
    assert dfungen.kernel_def_fingerprint(cb_extra) != dfungen.kernel_def_fingerprint(cb_base)
    cb_renamed = _coombesbyrne_with_params(
        ["etax" if n == "eta" else n for n in cb_base.parameter_names]
    )
    assert dfungen.kernel_def_fingerprint(cb_renamed) != dfungen.kernel_def_fingerprint(cb_base)


def test_build_emit_sources_exclude_filters_discovered_models(
        small_runtime_model_set):
    """``dfungen.emit_sources(filtered_models)`` omits dropped models cleanly."""
    models = small_runtime_model_set()
    assert set(models) == set(RUNTIME_MODEL_NAMES)

    start_id = GENERIC_FIRST + 10
    excluded = set(RUNTIME_MODEL_NAMES[1:])
    filtered = {k: v for k, v in models.items() if k not in excluded}
    src, meta = dfungen.emit_sources(filtered, start_id=start_id)

    assert set(meta) == {PROBE_NAME}, meta
    assert meta[PROBE_NAME]["mid"] == start_id
    for name in RUNTIME_MODEL_NAMES[1:]:
        assert f'"{name}"' not in src, f"excluded model {name} still emitted"
        assert dfungen.kernel_def_fingerprint(models[name]) not in src
    assert f"dfun_gen_{start_id}" in src

    n_models = int(re.search(r"#define N_GEN_MODELS (\d+)", src).group(1))
    n_slots = int(re.search(r"#define N_GEN_DFUNS (\d+)", src).group(1))
    assert n_models == 1
    assert n_slots == (start_id - GENERIC_FIRST) + n_models
    block = re.search(r"static dfun_fn_t _dfuns\[\] = \{\n(.*?)\n\};", src,
                      re.S).group(1)
    rows = [ln.strip().rstrip(",") for ln in block.splitlines() if ln.strip()]
    assert len(rows) == n_slots
    assert rows[:start_id - GENERIC_FIRST] == ["nullptr"] * (
        start_id - GENERIC_FIRST)
    assert rows[start_id - GENERIC_FIRST:] == [f"dfun_gen_{start_id}"]


def test_supported_only_scopes_emission_to_the_supported_set(tmp_path):
    """``only_supported=True`` emits exactly the supported dfun models.

    Full discovery (the runtime path) finds every discoverable dfun model,
    including out-of-set / user models; scoped discovery (the build path)
    emits only the supported expression-driven classes (27 generic kernels).
    The custom hand-written models (CerebellarMF, ZerlautAdaptationFirstOrder,
    ZerlautAdaptationSecondOrder) declare no ``state_variable_dfuns`` and are
    not generic candidates, so they are absent from both.
    """
    cppb = _require_backend_pkg()
    import tvb.simulator.models as _models_pkg
    out_of_set_src = _PROBE_SOURCE.replace("class AaaProbe(Model):", "class OutOfSetProbe(Model):")
    (tmp_path / "out_of_set_probe.py").write_text(out_of_set_src, encoding="utf-8")
    _models_pkg.__path__.append(str(tmp_path))
    try:
        _full_src, full = dfungen.emit_sources()
        _scoped_src, scoped = dfungen.emit_sources(only_supported=True)
    finally:
        _models_pkg.__path__.remove(str(tmp_path))
        sys.modules.pop("tvb.simulator.models.out_of_set_probe", None)

    assert "DecoBalancedExcInh" in full, full.keys()
    assert "DecoBalancedExcInh" in scoped, scoped.keys()
    assert "OutOfSetProbe" in full, full.keys()
    assert "OutOfSetProbe" not in scoped
    # everything scoped emission keeps is part of the supported set
    assert set(scoped) <= dfungen._SUPPORTED_MODEL_CLASSES
    # everything full discovery finds beyond the scoped set is unsupported
    assert (set(full) - set(scoped)).isdisjoint(
        dfungen._SUPPORTED_MODEL_CLASSES)

    expected = dfungen._SUPPORTED_MODEL_CLASSES - set(cppb._MODEL_IDS)
    assert set(scoped) == expected


def test_supported_set_matches_builtin_table_and_custom_models():
    """dfungen's scoping constants align with generic_model_table() + 3 custom models.

    The build-time constants must not drift from the compiled extension and
    ModelsEnum: generic_model_table() holds all 27 expression-driven stock
    models, and adding the 3 custom C++ models covers all 30 concrete
    ModelsEnum classes.
    """
    cppb = _require_backend_pkg()
    _cpp = _require_cpp()
    from tvb.simulator.models import ModelsEnum
    table = _cpp.generic_model_table()
    custom = set(cppb._MODEL_IDS)
    assert custom == {
        "ZerlautAdaptationFirstOrder",
        "ZerlautAdaptationSecondOrder",
        "CerebellarMF",
    }
    assert set(table) == dfungen._SUPPORTED_MODEL_CLASSES - custom
    all_30 = {e.value for e in ModelsEnum if e != ModelsEnum.BASE_MODEL}
    assert set(table) | custom == all_30
    assert dfungen._SUPPORTED_MODEL_CLASSES | custom == all_30
    assert dfungen._SUPPORTED_MODEL_MODULES == {
        ModelsEnum(name).get_class().__module__.split(".")[-1]
        for name in dfungen._SUPPORTED_MODEL_CLASSES
    }


def test_supported_only_strict_mode_stays_loud_but_scoped(monkeypatch):
    """Strictness is scoped to the supported set, and stays loud within it.

    A module outside the supported set must be irrelevant to a strict
    supported-only emission: exclude it from the scoped module set, break its
    import, and the build still succeeds (that model is simply not emitted).
    The same breakage in a supported module must fail the build loudly,
    naming the module -- the guard rail of the handoff item.
    """
    pytest.importorskip("scipy")
    import sys

    scoped_modules = frozenset(dfungen._SUPPORTED_MODEL_MODULES)
    poison = "tvb.simulator.models.linear"
    monkeypatch.setitem(sys.modules, poison, None)  # import now raises

    # 'linear' declared out of scope: the poison is invisible to the build
    monkeypatch.setattr(dfungen, "_SUPPORTED_MODEL_MODULES",
                        scoped_modules - {"linear"})
    _src, meta = dfungen.emit_sources(only_supported=True, strict=True)
    assert "Linear" not in meta

    # 'linear' back in scope: the same poison is a loud build failure
    monkeypatch.setattr(dfungen, "_SUPPORTED_MODEL_MODULES", scoped_modules)
    with pytest.raises(dfungen.DfunGenerationError) as excinfo:
        dfungen.emit_sources(only_supported=True, strict=True)
    assert poison in str(excinfo.value)


def test_unsupported_stock_model_still_runs_via_runtime_fallback(
        isolated_backend, tmp_path, monkeypatch):
    """A custom dfun model outside the built-in table simulates via in-process ExprVm."""
    import subprocess
    from tvb.simulator.backend.cpp import expr_compiler

    def no_subprocess(*args, **kwargs):
        raise AssertionError("No subprocess compiler may be spawned for ExprVm")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)

    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    ir = _require_cpp().ir
    import tvb.simulator.models as _models_pkg
    custom_src = _PROBE_SOURCE.replace(
        "class AaaProbe(Model):", "class OutOfTableFallbackModel(Model):"
    ).replace(
        '"y": "b * x - y * y * y"',
        '"y": "b * x - y * y * y + 0.5"',
    )
    (tmp_path / "out_of_table_fallback.py").write_text(custom_src, encoding="utf-8")
    _models_pkg.__path__.append(str(tmp_path))
    try:
        mod = importlib.import_module("tvb.simulator.models.out_of_table_fallback")
        table = cppb._builtin_model_table()
        assert "OutOfTableFallbackModel" not in table
        assert "OutOfTableFallbackModel" not in cppb._MODEL_IDS

        model = mod.OutOfTableFallbackModel()
        model.configure()
        n_voi = len(model.variables_of_interest)
        out = CppBackend().run_network(_network([model]), NSTEP)
        data = np.asarray(out[0][1])
        assert data.shape == (NSTEP, n_voi, NNODES, 1)
        assert np.all(np.isfinite(data))
        assert np.any(data != 0.0), "model did not simulate"
        assert expr_compiler.has_custom_expr_model("OutOfTableFallbackModel")
        mi = ir.find_model_by_name("OutOfTableFallbackModel")
        assert mi is not None and mi.id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID
        assert not list(isolated_backend.rglob("*.so"))
    finally:
        _models_pkg.__path__.remove(str(tmp_path))
        sys.modules.pop("tvb.simulator.models.out_of_table_fallback", None)


def test_modulo_translates_to_a_call_not_infix_fmod():
    """``x % 2`` must emit a tvb_py_mod call, not the infix identifier fmod.

    Translating modulo to the infix symbol ``fmod`` produced ``(x fmod 2.0)``,
    which is not valid C++: a custom model using % reached compilation with
    malformed generated source.  The helper also preserves Python's
    signed-remainder semantics (fmod truncates toward zero).
    """
    ctx = {}
    code = dfungen.translate("x % 2", {"x"}, ctx, set(), allow_mode=False)
    assert "tvb_py_mod(" in code
    assert " fmod " not in code
    assert ctx.get("uses_py_mod") is True


def test_modulo_rejected_for_complex_valued_models():
    """Python's complex type has no % operator; codegen must not fake one."""
    with pytest.raises(ValueError, match="complex"):
        dfungen.translate("x % 2", {"x"}, {"complex": True}, set(),
                          allow_mode=False)


def test_generated_kernels_read_node_offset_parameters(emitted_stock):
    """Generated kernels must load parameters through the node-offset pointer.

    ``Sim.set_subnet_params`` packs parameters node-major
    (node, parameter, lane) and the integration stages pass the whole buffer,
    so indexing ``parr[k * Wn + i]`` silently gives every node node 0's
    parameters.  The hand-written kernels in _core.cpp compute
    ``pk = p + node * n_parm * W``; the generated kernels must do the same.
    """
    src, _meta = emitted_stock
    assert not re.search(r"= (?:\(double\))?parr\[", src), \
        "generated kernel reads parameters without the node offset"
    assert re.search(r"= (?:\(double\))?pk\[", src), \
        "generated kernel does not load parameters through pk"
    assert "(void)pk;" not in src


def test_expr_compiler_available_without_generate_lib(isolated_backend, probe_class):
    """Runtime C++ shared-library emission is removed; ExprVm registers in-process."""
    from tvb.simulator.backend.cpp import expr_compiler

    assert not hasattr(dfungen, "generate_lib")
    m = probe_class()
    m.configure()
    mi = expr_compiler.ensure_custom_expr_model(m)
    assert mi.name == PROBE_NAME
    assert expr_compiler.has_custom_expr_model(PROBE_NAME)


@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "out_of_tree"])
def test_dfungen_cli_trusted_output_paths(tmp_path, monkeypatch, absolute):
    """CMake emits outside its source cwd; ordinary CLI paths are relative."""
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    monkeypatch.chdir(source_dir)
    output_dir = (tmp_path / "build" if absolute else Path("build")) / "generated"
    emit_path = output_dir / "models_gen.cpp"
    meta_path = output_dir / "models_gen.json"
    expected_src, expected_meta = "// generated test source\n", {"Model": {"mid": 100}}
    calls = []

    def emit_sources(**kwargs):
        calls.append(kwargs)
        return expected_src, expected_meta

    monkeypatch.setattr(dfungen, "emit_sources", emit_sources)
    args = ["--emit", str(emit_path), "--meta", str(meta_path),
            "--entry-name", "tvb_builtin_dfun", "--strict", "--only-supported"]
    assert dfungen._main(args) == 0
    assert emit_path.read_text() == expected_src
    assert json.loads(meta_path.read_text()) == expected_meta
    # Rebuilds intentionally replace both artifacts, not append to them.
    emit_path.write_text("old source")
    meta_path.write_text("old metadata")
    assert dfungen._main(args) == 0
    assert emit_path.read_text() == expected_src
    assert json.loads(meta_path.read_text()) == expected_meta
    assert calls == [dict(strict=True, entry_name="tvb_builtin_dfun",
                          only_supported=True)] * 2
    if absolute:
        assert not (source_dir / "build").exists()


def test_dfungen_cli_optional_metadata(tmp_path, monkeypatch):
    monkeypatch.setattr(dfungen, "emit_sources", lambda **kwargs: ("// source\n", {}))
    emit_path = tmp_path / "models_gen.cpp"
    assert dfungen._main(["--emit", str(emit_path)]) == 0
    assert emit_path.read_text() == "// source\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [emit_path.name]


@pytest.mark.parametrize("failed_output", ["emit", "meta"])
def test_dfungen_cli_output_error(tmp_path, monkeypatch, capsys, failed_output):
    """A benign directory/file collision reports failure for either output."""
    monkeypatch.setattr(dfungen, "emit_sources", lambda **kwargs: ("// source\n", {}))
    emit_path = tmp_path / "models_gen.cpp"
    meta_path = tmp_path / "models_gen.json"
    failed_path = emit_path if failed_output == "emit" else meta_path
    failed_path.mkdir()
    assert dfungen._main(["--emit", str(emit_path), "--meta", str(meta_path)]) == 1
    captured = capsys.readouterr()
    assert "dfungen:" in captured.err
    assert "emitted" not in captured.out
    assert failed_path.is_dir()


@pytest.mark.parametrize("width", [1, 4, 8, 16])
def test_runtime_library_cache_a_b_a_interleaved(isolated_backend, monkeypatch,
                                                probe_class, width):
    """Clearing ExprVm cache and re-registering A/B leaves compiled simulations intact."""
    import subprocess
    from tvb.basic.neotraits.api import Final, List
    from tvb.simulator.backend.cpp import expr_compiler
    from tvb.simulator.integrators import EulerDeterministic

    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    ir = _require_cpp().ir

    def no_subprocess(*args, **kwargs):
        raise AssertionError("No subprocess compiler may be spawned")

    monkeypatch.setattr(subprocess, "run", no_subprocess)
    monkeypatch.setattr(subprocess, "Popen", no_subprocess)

    a_class = type(PROBE_NAME, (probe_class,), {
        "state_variable_dfuns": Final(default={"x": "a / tau", "y": "0.0"}),
    })
    b_class = type(PROBE_NAME, (probe_class,), {
        "state_variable_dfuns": Final(default={"x": "-b / tau", "y": "0.0"}),
        "parameter_names": List(of=str, default=["b", "a", "tau"]),
    })
    models = [a_class(), b_class()]
    for model in models:
        model.configure()
    backend = CppBackend()

    def compile_model(index):
        network = _network([models[index]])
        if width in (4, 16):
            network.subnets[0].scheme = EulerDeterministic(dt=DT)
        return backend.compile(network, width=width)

    a = compile_model(0)
    a_sn = a._net_spec.subnets[0]
    mi_a = ir.find_model_by_name(PROBE_NAME)
    assert mi_a is not None and mi_a.id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID

    # Direct low-level CompiledNetwork / IrRunner on A
    low_sn_a = ir.SubnetSpec(
        name="low_a",
        model_name=PROBE_NAME,
        model_id=mi_a.id,
        n_nodes=NNODES,
        n_modes=1,
        dt=DT,
        integrator=ir.IntegratorKind.Euler,
        params=a_sn.params,
        voi_specs=[ir.VoiTerm(ir.VoiOp.Select, 0, 0), ir.VoiTerm(ir.VoiOp.Select, 1, 0)],
    )
    low_cnet_a = ir.compile_network(ir.NetworkSpec(subnets=[low_sn_a]))
    low_runner_a = ir.IrRunner(low_cnet_a, ir.plan_monitors(low_cnet_a, []))

    # Equation conflict under same name is rejected loudly before cache clear.
    with pytest.raises(ValueError, match="different equations"):
        compile_model(1)

    backend.clear_cache()
    b = compile_model(1)
    mi_b = ir.find_model_by_name(PROBE_NAME)
    assert mi_b is not None and mi_b.parm_names != mi_a.parm_names

    backend.clear_cache()
    again = compile_model(0)
    assert again._net_spec.subnets[0].model_id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID

    # Live A runner still runs accurately despite cache clears & B re-registrations.
    low_runner_a.run(1)
    np.testing.assert_allclose(np.asarray(low_runner_a.state(0))[0],
                               2.0 * DT, rtol=1e-6)

    for compiled, slope in ((a, 2.0), (b, -3.0), (again, 2.0),
                            (b, -3.0), (a, 2.0)):
        output = np.asarray(compiled.run(NSTEP)[0][1])
        expected = np.arange(1, NSTEP + 1) * DT * slope
        np.testing.assert_allclose(output[:, 0, :, :],
                                   np.broadcast_to(expected[:, None, None],
                                                   output[:, 0, :, :].shape),
                                   rtol=2e-6, atol=1e-7)
        np.testing.assert_array_equal(output[:, 1], 0.0)


def test_expr_compiler_redefine_after_clear_and_cache_identity(isolated_backend,
                                                               probe_class):
    """ExprVm cache deduplicates identical specs and survives clear_cache cleanly."""
    from tvb.simulator.backend.cpp import expr_compiler

    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    ir = _require_cpp().ir
    model = probe_class()
    model.configure()

    mi1 = expr_compiler.ensure_custom_expr_model(model)
    mi2 = expr_compiler.ensure_custom_expr_model(model)
    assert mi1.id == mi2.id

    backend = CppBackend()
    before = backend.compile(_network([model]))
    backend.clear_cache()
    assert not expr_compiler.has_custom_expr_model(PROBE_NAME)
    assert ir.find_model_by_name(PROBE_NAME) is None

    after = backend.compile(_network([model]))
    assert expr_compiler.has_custom_expr_model(PROBE_NAME)
    mi3 = ir.find_model_by_name(PROBE_NAME)
    assert mi3 is not None and mi3.id > mi1.id
    np.testing.assert_array_equal(before.run(NSTEP)[0][1], after.run(NSTEP)[0][1])


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux thread CPU accounting")
def test_runtime_library_overlapping_ids_execute_in_native_threads(
        isolated_backend, probe_class):
    """Independent compiled custom ExprVm simulations advance concurrently inside native run."""
    cppb = _require_backend_pkg()
    CppBackend = cppb.CppBackend
    _cpp = _require_cpp()
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from tvb.basic.neotraits.api import Final, List

    ir = _cpp.ir
    a_class = type(PROBE_NAME, (probe_class,), {
        "state_variable_dfuns": Final(default={"x": "a / tau", "y": "0.0"}),
    })
    b_class = type(PROBE_NAME, (probe_class,), {
        "state_variable_dfuns": Final(default={"x": "-b / tau", "y": "0.0"}),
        "parameter_names": List(of=str, default=["b", "a", "tau"]),
    })
    models = [a_class(), b_class()]
    for model in models:
        model.configure()
    backend = CppBackend()

    def compile_model(index):
        backend.clear_cache()
        return backend.compile(_network([models[index]]))

    a = compile_model(0)
    b = compile_model(1)
    assert a._net_spec.subnets[0].model_id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID
    assert b._net_spec.subnets[0].model_id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID

    steps = 2000000
    refs = [
        ir.IrRunner(c._compiled_net, ir.plan_monitors(c._compiled_net, []))
        for c in (a, b)
    ]
    for runner in refs:
        runner.run(steps)
    expected = [np.array(runner.state(0), copy=True) for runner in refs]
    assert not np.array_equal(expected[0], expected[1])

    runners = [
        ir.IrRunner(c._compiled_net, ir.plan_monitors(c._compiled_net, []))
        for c in (a, b)
    ]
    barrier = threading.Barrier(3)
    tids = [None, None]
    finished = [threading.Event(), threading.Event()]

    def run(index, runner):
        tids[index] = threading.get_native_id()
        barrier.wait(timeout=30)
        try:
            runner.run(steps)
        finally:
            finished[index].set()
        return np.array(runner.state(0), copy=True)

    def ticks(tid):
        stat = Path(f"/proc/self/task/{tid}/stat").read_text().rsplit(")", 1)[1].split()
        return int(stat[11]) + int(stat[12])

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, i, r) for i, r in enumerate(runners)]
        barrier.wait(timeout=30)
        observed = False
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not any(e.is_set() for e in finished):
            try:
                first = [ticks(tid) for tid in tids]
                time.sleep(0.05)
                second = [ticks(tid) for tid in tids]
            except FileNotFoundError:
                break
            if not any(e.is_set() for e in finished) and all(
                    end > start for start, end in zip(first, second)):
                observed = True
                break
        results = [future.result(timeout=60) for future in futures]
    assert observed, "did not observe both native threads consuming CPU concurrently"
    for actual, reference in zip(results, expected):
        np.testing.assert_array_equal(actual, reference)


def test_dfungen_parses_under_python_310():
    """dfungen.py must remain syntactically valid under Python 3.10."""
    import ast
    from pathlib import Path
    from tvb.simulator.backend.cpp import dfungen

    src = Path(dfungen.__file__).read_text(encoding="utf-8")
    ast.parse(src, filename=dfungen.__file__, feature_version=(3, 10))


def test_dfungen_pure_numpy_isolated_and_no_std_complex(tmp_path):
    """Run dfungen.py in an isolated subprocess blocking optional deps; assert 27 models & no std::complex."""
    dfungen_path = Path(dfungen.__file__).resolve()
    tvb_lib_root = dfungen_path.parents[4]
    out_dir = tmp_path / "gen_out"

    driver = (
        "import runpy, sys\n"
        "BLOCKED = {'scipy', 'numba', 'six', 'mako', 'networkx', 'h5py'}\n"
        "for mod_name in list(sys.modules):\n"
        "    if mod_name.split('.')[0] in BLOCKED:\n"
        "        del sys.modules[mod_name]\n"
        "class _Blocker:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'Blocked optional dependency: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _Blocker())\n"
        "dfungen_path, out_dir, lib_root = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "if lib_root not in sys.path:\n"
        "    sys.path.insert(0, lib_root)\n"
        "sys.argv = [dfungen_path, '--strict', '--only-supported', '--out-dir', out_dir]\n"
        "runpy.run_path(dfungen_path, run_name='__main__')\n"
    )

    proc = subprocess.run(
        [sys.executable, "-c", driver, str(dfungen_path), str(out_dir), str(tvb_lib_root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Isolated dfungen failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    expected_files = (
        "models_gen.cpp",
        "models_kernels_gen.hpp",
        "models_meta_gen.cpp",
        "models_gen.json",
    )
    for fname in expected_files:
        fpath = out_dir / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing or empty {fname}"

    meta = json.loads((out_dir / "models_gen.json").read_text(encoding="utf-8"))
    assert len(meta) == 27, f"Expected 27 generated models, got {len(meta)}"

    for cpp_name in ("models_kernels_gen.hpp", "models_gen.cpp"):
        text = (out_dir / cpp_name).read_text(encoding="utf-8")
        assert "#include <complex>" not in text, f"{cpp_name} must not #include <complex>"
        assert "std::complex" not in text, f"{cpp_name} must not reference std::complex"


def test_dfungen_expr2cpp_hardening_and_hermetic_pregen(tmp_path):
    # 1. Expr2Cpp hardening: rejects unsupported AST nodes, kwargs, bad arity, unknown receivers
    known = {"x", "y"}
    with pytest.raises(ValueError, match="unsupported AST node"):
        dfungen.translate("{x: y}", known, {})
    with pytest.raises(ValueError, match="lists unsupported"):
        dfungen.translate("[x, y]", known, {})
    with pytest.raises(ValueError, match="keyword arguments"):
        dfungen.translate("sin(x, out=y)", known, {})
    with pytest.raises(ValueError, match="argument"):
        dfungen.translate("sin(x, y)", known, {})
    with pytest.raises(ValueError, match="receiver"):
        dfungen.translate("foo.sin(x)", known, {})

    # Supports erf/erfc/atan2/arctan2 and floor division //
    assert "erf(" in dfungen.translate("erf(x)", known, {})
    assert "erfc(" in dfungen.translate("erfc(x)", known, {})
    assert "atan2(" in dfungen.translate("atan2(y, x)", known, {})
    assert "tvb_py_floordiv(" in dfungen.translate("x // y", known, {})

    # 2. Hermetic pregen emits byte-for-byte identical files with real scipy vs blocked scipy
    tvb_lib_dir = Path(dfungen.__file__).resolve().parents[4]
    out_with_scipy = tmp_path / "with_scipy"
    out_no_scipy = tmp_path / "no_scipy"
    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = str(tvb_lib_dir)

    cmd_with = [
        sys.executable, str(dfungen.__file__),
        "--strict", "--only-supported", "--hermetic",
        "--entry-name", "tvb_builtin_dfun",
        "--out-dir", str(out_with_scipy),
    ]
    subprocess.check_call(cmd_with, env=env_base)

    # Block real scipy/numba/six via a sitecustomize-style wrapper
    blocker_script = (
        "import sys, runpy\n"
        "class _Block:\n"
        "  def find_spec(self, name, *a, **kw):\n"
        "    if name.split('.')[0] in ('scipy', 'numba', 'six'): raise ModuleNotFoundError(name)\n"
        "sys.meta_path.insert(0, _Block())\n"
        "script_path, out_dir = sys.argv[1], sys.argv[2]\n"
        "sys.argv = [script_path, '--strict', '--only-supported', '--hermetic', "
        "'--entry-name', 'tvb_builtin_dfun', '--out-dir', out_dir]\n"
        "runpy.run_path(script_path, run_name='__main__')\n"
    )
    subprocess.check_call(
        [sys.executable, "-c", blocker_script, str(dfungen.__file__), str(out_no_scipy)],
        env=env_base,
    )

    for fname in (
        "models_gen.cpp",
        "models_kernels_gen.hpp",
        "models_meta_gen.cpp",
        "models_gen.json",
        "models_manifest.json",
    ):
        b1 = (out_with_scipy / fname).read_bytes()
        b2 = (out_no_scipy / fname).read_bytes()
        assert b1 == b2, f"Hermetic pregen mismatch on {fname}"

    manifest = json.loads((out_with_scipy / "models_manifest.json").read_text(encoding="utf-8"))
    assert manifest["hermetic"] is True
    assert set(manifest["artifacts_sha256"]) == {
        "models_gen.cpp",
        "models_kernels_gen.hpp",
        "models_meta_gen.cpp",
        "models_gen.json",
    }


def test_dfungen_hermetic_cold_process_isolation(tmp_path):
    """Hermetic cold-process dfungen execution leaves tvb.simulator/neotraits clean on success and failure."""
    tvb_lib_dir = Path(dfungen.__file__).resolve().parents[4]
    cold_script = (
        "import importlib.util, sys\n"
        "df_path, out_ok = sys.argv[1], sys.argv[2]\n"
        "spec = importlib.util.spec_from_file_location('_df_cold', df_path)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "import tvb.simulator\n"
        "assert not hasattr(tvb.simulator, 'models')\n"
        "rc = mod._main(['--hermetic', '--strict', '--only-supported', '--out-dir', out_ok])\n"
        "assert rc == 0\n"
        "assert not hasattr(tvb.simulator, 'models'), 'models attr leaked on tvb.simulator'\n"
        "assert 'tvb.basic.neotraits._core' not in sys.modules, 'shim-loaded neotraits leaked'\n"
        "rc_fail = mod._main(['--hermetic', '--strict', '--only-supported', '--emit', '/nonexistent_dir_r4/x/y.cpp'])\n"
        "assert rc_fail == 1\n"
        "assert not hasattr(tvb.simulator, 'models'), 'models attr leaked after failure'\n"
        "assert 'tvb.basic.neotraits._core' not in sys.modules, 'neotraits leaked after failure'\n"
    )
    env_c = os.environ.copy()
    env_c["PYTHONPATH"] = str(tvb_lib_dir)
    res_c = subprocess.run(
        [sys.executable, "-c", cold_script, str(dfungen.__file__), str(tmp_path / "cold_out")],
        env=env_c, capture_output=True, text=True, check=False,
    )
    assert res_c.returncode == 0, f"stdout:\n{res_c.stdout}\nstderr:\n{res_c.stderr}"


def test_dfungen_hermetic_detaches_all_parent_package_bindings(tmp_path):
    """Hermetic mode must detach ALL shim-loaded child attributes from surviving parent packages."""
    pytest.importorskip("scipy")
    tvb_lib_dir = Path(dfungen.__file__).resolve().parents[4]
    blocker_file = tmp_path / "not_a_dir"
    blocker_file.write_text("x", encoding="utf-8")

    cold_script = (
        "import importlib.util, sys\n"
        "df_path, out_ok, out_bad = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "import tvb.basic\n"
        "import tvb.simulator\n"
        "assert not hasattr(tvb.basic, 'neotraits')\n"
        "assert not hasattr(tvb.simulator, 'models')\n"
        "spec = importlib.util.spec_from_file_location('_df_cold_r5', df_path)\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "rc = mod._main(['--hermetic', '--strict', '--only-supported', '--out-dir', out_ok])\n"
        "assert rc == 0, f'expected rc=0, got {rc}'\n"
        "assert not hasattr(tvb.simulator, 'models'), 'tvb.simulator.models leaked'\n"
        "assert not hasattr(tvb.basic, 'neotraits'), 'tvb.basic.neotraits leaked'\n"
        "assert 'tvb.basic.neotraits._core' not in sys.modules\n"
        "rc_fail = mod._main(['--hermetic', '--strict', '--only-supported', '--out-dir', out_bad])\n"
        "assert rc_fail == 1, f'expected rc_fail=1, got {rc_fail}'\n"
        "assert not hasattr(tvb.simulator, 'models'), 'tvb.simulator.models leaked after fail'\n"
        "assert not hasattr(tvb.basic, 'neotraits'), 'tvb.basic.neotraits leaked after fail'\n"
        "from tvb.basic.neotraits import _core as _nc\n"
        "import scipy.sparse\n"
        "assert _nc.csc_matrix is scipy.sparse.csc_matrix, 'stale shim csc_matrix survived!'\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tvb_lib_dir)
    res = subprocess.run(
        [
            sys.executable, "-c", cold_script,
            str(dfungen.__file__), str(tmp_path / "ok_out"), str(blocker_file),
        ],
        env=env, capture_output=True, text=True, check=False,
    )
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


def test_dfungen_pregeneration_emits_all_four_artifacts(tmp_path):
    pytest.importorskip("scipy")
    _cpp = _require_cpp()

    gen_cpp = tmp_path / "models_gen.cpp"
    gen_hpp = tmp_path / "models_kernels_gen.hpp"
    gen_meta_cpp = tmp_path / "models_meta_gen.cpp"
    gen_json = tmp_path / "models_gen.json"

    rc = dfungen._main(
        [
            "--emit", str(gen_cpp),
            "--emit-kernels", str(gen_hpp),
            "--emit-meta-cpp", str(gen_meta_cpp),
            "--meta", str(gen_json),
            "--entry-name", "tvb_builtin_dfun",
            "--strict",
            "--only-supported",
        ]
    )
    assert rc == 0

    for artifact in (gen_cpp, gen_hpp, gen_meta_cpp, gen_json):
        assert artifact.is_file() and artifact.stat().st_size > 0, (
            f"Missing or empty pregenerated artifact: {artifact.name}"
        )

    meta = json.loads(gen_json.read_text(encoding="utf-8"))
    assert isinstance(meta, dict)
    assert len(meta) == 27, f"Expected 27 generated models, got {len(meta)}"
    ids = sorted(int(entry["mid"]) for entry in meta.values())
    assert ids == list(range(100, 127)), ids

    builtin_table = _cpp.generic_model_table()
    assert set(meta.keys()) == set(builtin_table.keys())

    cpp_txt = gen_cpp.read_text(encoding="utf-8")
    hpp_txt = gen_hpp.read_text(encoding="utf-8")
    meta_cpp_txt = gen_meta_cpp.read_text(encoding="utf-8")
    assert "tvb_builtin_dfun" in cpp_txt
    assert "namespace tvb::gen" in hpp_txt
    assert "MontbrioPazoRoxin" in meta_cpp_txt
    assert "Generic2dOscillator" in meta_cpp_txt


# ---------------------------------------------------------------------------
# Backend independence and pure-Python fallback
# ---------------------------------------------------------------------------


@pytest.mark.skipif(sys.platform == "emscripten", reason="requires a fresh subprocess")
def test_public_delayed_monitored_run_without_legacy_backends():
    cpp_pkg = pytest.importorskip("tvb.simulator.backend.cpp")
    pytest.importorskip("scipy")
    tvb_root = str(Path(cpp_pkg.__file__).resolve().parents[4])
    numpy_site_parent = str(Path(np.__file__).resolve().parents[1])
    script = textwrap.dedent(r'''
        import importlib.abc
        import json
        import sys

        sys.path.insert(0, sys.argv[2])
        sys.path.insert(0, sys.argv[1])

        blocked = []
        forbidden_prefixes = (
            "mako",
            "tvb.simulator.backend.nb_sim",
            "tvb.simulator.backend.nb_mpr",
            "cuda",
        )

        class BlockLegacyBackends(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                for prefix in forbidden_prefixes:
                    if fullname == prefix or fullname.startswith(prefix + "."):
                        blocked.append(fullname)
                        raise ImportError(f"{fullname} deliberately blocked")

        sys.meta_path.insert(0, BlockLegacyBackends())

        import numpy as np
        import scipy.sparse as sp
        from tvb.simulator.backend.cpp import CppBackend
        from tvb.simulator.backend.cpp import backend, notebook
        from tvb.simulator.mosaic.coupling import Linear as LinearCoupling
        from tvb.simulator.mosaic.inter_projection import InterProjection
        from tvb.simulator.mosaic.network import NetworkSet
        from tvb.simulator.mosaic.simulator import Simulator
        from tvb.simulator.mosaic.subnetwork import Subnetwork
        from tvb.simulator.integrators import HeunDeterministic
        from tvb.simulator.models.linear import Linear
        from tvb.simulator.monitors import GlobalAverage, Raw, TemporalAverage

        def network(delayed=True):
            subnets = []
            for name, indices in [("source", [1]), ("target", [0])]:
                model = Linear(gamma=np.array([-0.1]))
                model.configure()
                sn = Subnetwork(name=name, model=model, nnodes=1,
                                node_indices=np.array(indices),
                                scheme=HeunDeterministic(dt=0.1))
                sn.configure()
                subnets.append(sn)
            projection = InterProjection(
                source=subnets[0], target=subnets[1],
                source_cvar=np.array([0]), target_cvar=np.array([0]),
                weights=sp.csr_matrix([[0.5]]),
                lengths=sp.csr_matrix([[0.2 if delayed else 0.0]]),
                cfun=LinearCoupling(), cv=1.0, dt=0.1,
            )
            ns = NetworkSet(subnets=subnets, projections=[projection])
            ns.configure()
            if delayed:
                assert np.any(projection.idelays > 0)
            return ns

        def run(kind, delayed=True):
            sim = Simulator(
                nets=network(delayed), simulation_length=1.2, backend=kind,
                # Period dt gives the same GlobalAverage values, but native
                # complete windows are stamped half a tick before release.
                monitors=[Raw(), TemporalAverage(period=0.2),
                          GlobalAverage(period=0.1)],
            )
            sim.configure()
            return sim.run(initial_conditions=[
                np.array([[[1.0]]]), np.array([[[0.0]]]),
            ])

        expected = run("python")
        actual = run("cpp")
        for i, ((t, d), (reference_t, reference_d)) in enumerate(zip(actual, expected)):
            np.testing.assert_allclose(t, reference_t - (0.05 if i == 2 else 0), atol=1e-7)
            np.testing.assert_allclose(d, reference_d, rtol=1e-5, atol=1e-6)
            assert np.isfinite(d).all()
        assert [d.shape for _, d in actual] == [
            (12, 1, 2, 1), (6, 1, 2, 1), (12, 1, 1, 1),
        ]
        # Ensure this fixture observes a real delayed trajectory, not a
        # zero-weight or constant-state projection that masks delay bugs.
        assert not np.allclose(actual[0][1], run("cpp", delayed=False)[0][1])
        ns = network()
        descriptor, values = CppBackend()._resolve_named_params(
            ns, {"coupling_scale": [0.5, 1.0]})
        assert descriptor[0]["projection"] == "source_to_target"
        assert values.shape == (2, 1)
        assert "coupling_scale" in notebook.available_sweep_params(ns)["coupling"]
        CppBackend.clear_cache()
        assert not blocked, blocked  # includes best-effort imports that got caught
        for prefix in forbidden_prefixes:
            assert prefix not in sys.modules
        print(json.dumps({"backend_file": backend.__file__,
                          "shapes": [list(d.shape) for _, d in actual],
                          "blocked_attempts": blocked}))
    ''')
    completed = subprocess.run(
        [sys.executable, "-I", "-c", script, tvb_root, numpy_site_parent],
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    evidence = json.loads(completed.stdout.splitlines()[-1])
    assert evidence["blocked_attempts"] == []
    print(json.dumps(evidence))


def test_mosaic_package_zero_compiled_backend_imports():
    """Verify ``tvb.simulator.mosaic`` has zero top-level compiled-backend imports
    and core surface oracle modules never import ``_cpp``, ``numba``, or ``cuda``."""
    pytest.importorskip("scipy")
    sp = pytest.importorskip("scipy.sparse")
    import tvb.simulator.mosaic as mosaic_pkg
    from tvb.simulator.mosaic import (
        LocalConnectivityProjection,
        broadcast_rois_to_surface,
        pool_surface_to_rois,
    )

    pkg_dir = Path(mosaic_pkg.__file__).resolve().parent
    forbidden = ("_cpp", "numba", "cuda")
    core_pure_files = {
        "__init__.py",
        "local_projection.py",
        "subnetwork.py",
        "network.py",
        "intra_projection.py",
        "inter_projection.py",
        "base_projection.py",
        "coupling.py",
        "cvar_utils.py",
        "projection_utils.py",
        "recorder.py",
        "stimulus.py",
        "stimulus_utils.py",
    }

    def _imported_names(node):
        if isinstance(node, ast.Import):
            return [alias.name for alias in node.names]
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            return [mod] + [f"{mod}.{alias.name}" for alias in node.names]
        return []

    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files, "Expected Python modules in tvb.simulator.mosaic"

    for py_path in py_files:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        # No module in tvb/simulator/mosaic may have top-level compiled-backend imports.
        for stmt in tree.body:
            for name in _imported_names(stmt):
                for bad in forbidden:
                    assert bad not in name, (
                        f"Forbidden top-level import {name!r} in {py_path.name}"
                    )
        # Core surface oracle modules must never import compiled backends at any scope.
        if py_path.name in core_pure_files:
            for node in ast.walk(tree):
                for name in _imported_names(node):
                    for bad in forbidden:
                        assert bad not in name, (
                            f"Forbidden import {name!r} in pure-Python {py_path.name}"
                        )

    # Smoke-check pool/broadcast and LocalConnectivityProjection pure-Python helpers.
    conn = make_connectivity(_SURF_WEIGHTS_5, _SURF_DELAY_STEPS_5, dt=0.1)
    ctx = make_synthetic_cortex(conn, coupling_strength=0.75)
    lcp = LocalConnectivityProjection.from_cortex(ctx)
    eff = lcp.effective_matrix
    assert sp.isspmatrix_csr(eff)
    assert eff.shape == (8, 8)
    np.testing.assert_allclose(eff.toarray()[:6, :6], 0.75 * SURF_LOCAL_DENSE_6)
    np.testing.assert_array_equal(eff.toarray()[6:, :], 0.0)
    np.testing.assert_array_equal(eff.toarray()[:, 6:], 0.0)

    state = np.arange(16, dtype=np.float64).reshape((2, 8, 1))
    pooled = pool_surface_to_rois(state, _SURF_FULL_RM_5, n_rois=5)
    assert pooled.shape == (2, 5, 1)
    bcast = broadcast_rois_to_surface(pooled, _SURF_FULL_RM_5)
    assert bcast.shape == (2, 8, 1)
    np.testing.assert_allclose(bcast[:, 0, :], 0.5 * (state[:, 0, :] + state[:, 1, :]))
    np.testing.assert_allclose(bcast[:, 6, :], state[:, 6, :])


def test_pure_python_fallback_when_extension_missing(monkeypatch):
    """Simulate a pure-Python install without _cpp via sys.modules monkeypatch."""
    pytest.importorskip("scipy")
    from tvb.simulator import coupling, integrators, models, monitors
    from tvb.simulator.simulator import Simulator as ClassicSimulator

    dt = 0.05
    n_steps = 8
    conn_probe = make_connectivity(weights=_REG_WEIGHTS_3, delay_steps=DELAY_STEPS_3, dt=dt, cortical=False)
    conn_probe.set_idelays(dt)
    ic = _make_g2d_ic(int(conn_probe.horizon))

    def _build(backend: str):
        return ClassicSimulator(
            connectivity=make_connectivity(weights=_REG_WEIGHTS_3, delay_steps=DELAY_STEPS_3, dt=dt, cortical=False),
            model=models.Generic2dOscillator(variables_of_interest=("V", "W")),
            coupling=coupling.Linear(a=np.array([0.08])),
            integrator=integrators.HeunDeterministic(dt=dt),
            monitors=[monitors.Raw()],
            initial_conditions=ic.copy(),
            simulation_length=n_steps * dt,
            backend=backend,
        ).configure()

    sim_py = _build("python")
    (t_py, y_py), = sim_py.run(n_steps=n_steps)

    # Force ImportError for _cpp / ir_adapters / cpp package imports
    for mod_name in (
        "tvb.simulator.backend.cpp._cpp",
        "tvb.simulator.backend.cpp.ir_adapters",
        "tvb.simulator.backend.cpp",
    ):
        monkeypatch.setitem(sys.modules, mod_name, None)

    sim_auto = _build("auto")
    (t_auto, y_auto), = sim_auto.run(n_steps=n_steps)
    np.testing.assert_allclose(t_auto, t_py, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(y_auto, y_py, rtol=1e-12, atol=1e-12)

    diag = sim_auto.last_run_diagnostics
    assert diag["requested_backend"] == "auto"
    assert diag["executor"] == "python"
    assert diag["state_precision"] == "float64"
    assert isinstance(diag["fallback_reason"], str) and len(diag["fallback_reason"]) > 0
    assert isinstance(diag["unsupported_reasons"], list) and len(diag["unsupported_reasons"]) >= 1

    sim_cpp = _build("cpp")
    with pytest.raises(NotImplementedError):
        sim_cpp.run(n_steps=n_steps)


def test_classic_python_backend_does_not_import_cpp():
    pytest.importorskip("scipy")
    code = """
import sys
import numpy as np
from tvb.datatypes.connectivity import Connectivity
from tvb.simulator import coupling, integrators, models, monitors
from tvb.simulator.simulator import Simulator

conn = Connectivity(
    weights=np.array([[0.0, 0.2], [0.2, 0.0]]),
    tract_lengths=np.array([[0.0, 0.1], [0.1, 0.0]]),
    speed=np.array([1.0]),
    centres=np.zeros((2, 3)),
    region_labels=np.array(["a", "b"]),
)
conn.configure()
sim = Simulator(
    connectivity=conn,
    model=models.Linear(gamma=np.array([-0.5])),
    coupling=coupling.Linear(a=np.array([0.1])),
    integrator=integrators.HeunDeterministic(dt=0.05),
    monitors=[monitors.Raw()],
    simulation_length=0.25,
    backend="python",
).configure()
sim.run(n_steps=5)
assert "tvb.simulator.backend.cpp._cpp" not in sys.modules
assert sim.last_run_diagnostics["executor"] == "python"
assert sim.last_run_diagnostics["cpp_executor_supported"] is None
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"


# ---------------------------------------------------------------------------
# CMake, wheel/sdist, CI, and documentation packaging hygiene
# ---------------------------------------------------------------------------


def test_cmake_and_ci_distribution_hygiene():
    # Resolve tvb_library/CMakeLists.txt and repo-root .github/workflows/cpp-backend.yml.
    # Gracefully skip if running from an installed wheel outside a source checkout.
    here = Path(__file__).resolve()
    tvb_lib_dir = None
    for parent in here.parents:
        if (parent / "CMakeLists.txt").is_file() and (parent / "pyproject.toml").is_file():
            tvb_lib_dir = parent
            break
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    cmake_txt = (tvb_lib_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "TVB_CPP_PREGENERATED_DIR" in cmake_txt
    assert "models_gen.cpp" in cmake_txt
    assert "models_kernels_gen.hpp" in cmake_txt
    assert "models_meta_gen.cpp" in cmake_txt
    assert "TVB_CPP_BUILD_EXTENSION" in cmake_txt
    assert 'SKBUILD_STATE STREQUAL "editable"' in cmake_txt
    assert "TVB_CPP_NATIVE_ARCH" in cmake_txt
    assert "tvb_unit_tests" in cmake_txt
    assert "tvb_ir_unit_tests" in cmake_txt

    workflow_path = tvb_lib_dir.parent / ".github" / "workflows" / "cpp-backend.yml"
    if not workflow_path.is_file():
        pytest.skip("CI workflow .github/workflows/cpp-backend.yml not present outside git repo")

    wf_txt = workflow_path.read_text(encoding="utf-8")
    required_jobs = (
        "build-test",
        "wasm32-smoke",
        "sdist-pregen-wheel",
        "pure-python-no-ext",
        "build_sdist",
        "build_wheels",
    )

    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        yaml = None

    if yaml is not None:
        doc = yaml.safe_load(wf_txt)
        assert isinstance(doc, dict) and "jobs" in doc
        for job in required_jobs:
            assert job in doc["jobs"], f"Missing required CI job {job!r} in cpp-backend.yml"
    else:
        for job in required_jobs:
            assert re.search(rf"(?m)^  {re.escape(job)}:\s*$", wf_txt), (
                f"Missing required CI job header {job!r} in cpp-backend.yml"
            )

    assert "test_cpp_classic_simulator.py" in wf_txt
    assert "test_cpp_codegen_and_packaging.py" in wf_txt
    assert "tvb_ir_unit_tests.js" in wf_txt
    assert "TVB_CPP_PREGENERATED_DIR" in wf_txt
    assert "TVB_CPP_BUILD_EXTENSION=OFF" in wf_txt


def test_cmake_pkg_info_sdist_pregen_guard():
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")
    cmake_path = tvb_lib_dir / "CMakeLists.txt"
    txt = cmake_path.read_text(encoding="utf-8")
    assert 'NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/PKG-INFO"' in txt
    assert 'NOT EXISTS "${dir}/models_manifest.json"' in txt
    assert "-mno-avx" in txt and "-mno-avx512f" in txt
    assert "Threads::Threads" in txt


def test_cmake_manifest_typed_schema_validation(tmp_path):
    """CMake _tvb_validate_pregenerated_dir must reject wrong types/values (e.g. schema_version=10, empty inputs_sha256)."""
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")

    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")
    pregen = tmp_path / "pregen"
    res_gen = subprocess.run(
        [
            sys.executable, str(dfungen.__file__),
            "--hermetic", "--strict", "--only-supported",
            "--entry-name", "tvb_builtin_dfun",
            "--out-dir", str(pregen),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_gen.returncode == 0, res_gen.stderr

    def _run_cmake(tag: str) -> subprocess.CompletedProcess:
        bdir = tmp_path / f"build_{tag}"
        return subprocess.run(
            [
                "cmake", "-S", str(tvb_lib_dir), "-B", str(bdir),
                "-DTVB_CPP_BUILD_EXTENSION=OFF",
                "-DTVB_CPP_BUILD_TESTS=ON",
                f"-DTVB_CPP_PREGENERATED_DIR={pregen}",
                f"-DPython_EXECUTABLE={sys.executable}",
            ],
            capture_output=True, text=True, check=False,
        )

    # Valid manifest succeeds
    ok = _run_cmake("valid")
    assert ok.returncode == 0, f"Valid manifest failed:\n{ok.stdout}\n{ok.stderr}"

    orig_manifest = json.loads((pregen / "models_manifest.json").read_text(encoding="utf-8"))

    # Malformed values (leaving all 4 artifact digests completely intact!) MUST all fail!
    bad_mutations = [
        ("schema_version_10", lambda m: {**m, "schema_version": 10}),
        ("schema_version_str", lambda m: {**m, "schema_version": "1"}),
        ("inputs_sha256_empty", lambda m: {**m, "inputs_sha256": ""}),
        ("inputs_sha256_short", lambda m: {**m, "inputs_sha256": "deadbeef"}),
        ("only_supported_false", lambda m: {**m, "only_supported": False}),
        ("entry_name_wrong", lambda m: {**m, "entry_name": "wrong_entry"}),
        ("artifacts_not_obj", lambda m: {**m, "artifacts_sha256": []}),
    ]
    for tag, mutator in bad_mutations:
        bad_obj = mutator(orig_manifest)
        (pregen / "models_manifest.json").write_text(
            json.dumps(bad_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        r = _run_cmake(tag)
        assert r.returncode != 0, f"Expected CMake to reject manifest mutation {tag!r}, but it succeeded!"

    # Completely invalid JSON MUST also fail!
    (pregen / "models_manifest.json").write_text("{not valid json\n", encoding="utf-8")
    r_bad_json = _run_cmake("bad_json")
    assert r_bad_json.returncode != 0, "Expected CMake to reject malformed JSON manifest!"


def test_cmake_pregen_rejects_weak_legacy_digest_fallback(tmp_path):
    """Explicit TVB_CPP_PREGENERATED_DIR must never accept a short 8-char inputs_sha256 even on legacy branch."""
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")

    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")
    cmake_txt = (tvb_lib_dir / "CMakeLists.txt").read_text(encoding="utf-8")

    # Extract _tvb_validate_pregenerated_dir function and simulate CMake 3.18 by
    # replacing CMAKE_VERSION VERSION_GREATER_EQUAL 3.19 with FALSE.
    start_idx = cmake_txt.index("function(_tvb_validate_pregenerated_dir")
    end_idx = cmake_txt.index("endfunction()", start_idx) + len("endfunction()")
    fn_block = cmake_txt[start_idx:end_idx]

    pregen = tmp_path / "pregen"
    res_gen = subprocess.run(
        [
            sys.executable, str(dfungen.__file__),
            "--hermetic", "--strict", "--only-supported",
            "--entry-name", "tvb_builtin_dfun",
            "--out-dir", str(pregen),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_gen.returncode == 0, res_gen.stderr

    # Corrupt inputs_sha256 to 8 hex chars ("deadbeef")
    mpath = pregen / "models_manifest.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["inputs_sha256"] = "deadbeef"
    mpath.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Simulate pre-3.19 branch execution via cmake -P script
    sim_fn = fn_block.replace("CMAKE_VERSION VERSION_GREATER_EQUAL 3.19", "FALSE")
    script = tmp_path / "check_legacy.cmake"
    script.write_text(
        sim_fn
        + f'\n_tvb_validate_pregenerated_dir("{pregen}" _ok _err)\n'
        + 'if(_ok)\n  message(FATAL_ERROR "Legacy branch accepted deadbeef inputs_sha256!")\nendif()\n'
        + 'message(STATUS "REJECTED_OK: ${_err}")\n',
        encoding="utf-8",
    )
    r = subprocess.run(["cmake", "-P", str(script)], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"stdout:\n{r.stdout}\nstderr:\n{r.stderr}"
    assert "REJECTED_OK:" in r.stdout + r.stderr


def test_cmake_hermetic_manifest_and_wheel_excludes(tmp_path):
    """CMake must enforce hermetic=true and version >=3.19; pyproject wheel excludes binaries; MonitorSpec takes use_master_clock."""
    _cpp = _require_cpp()
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")
    cmake_txt = (tvb_lib_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    assert cmake_txt.lstrip().startswith("cmake_minimum_required(VERSION 3.19")

    tomllib = pytest.importorskip("tomllib")

    pyproject = tomllib.loads((tvb_lib_dir / "pyproject.toml").read_text(encoding="utf-8"))
    sdist_excl = pyproject["tool"]["scikit-build"]["sdist"]["exclude"]
    wheel_excl = pyproject["tool"]["scikit-build"]["wheel"]["exclude"]
    for ext in (".so", ".pyd", ".dylib", ".bak"):
        pat = f"**/backend/cpp/*{ext}"
        assert pat in sdist_excl, f"Missing {pat} from [tool.scikit-build.sdist] exclude"
        assert not any(ext in wpat for wpat in wheel_excl), (
            f"Unexpected binary/backup pattern {ext!r} in [tool.scikit-build.wheel] exclude"
        )

    ms = _cpp.ir.MonitorSpec(use_master_clock=True)
    assert ms.use_master_clock is True

    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")

    pregen = tmp_path / "pregen"
    res_gen = subprocess.run(
        [
            sys.executable, str(dfungen.__file__),
            "--hermetic", "--strict", "--only-supported",
            "--entry-name", "tvb_builtin_dfun",
            "--out-dir", str(pregen),
        ],
        capture_output=True, text=True, check=False,
    )
    assert res_gen.returncode == 0, res_gen.stderr
    mpath = pregen / "models_manifest.json"
    mdata = json.loads(mpath.read_text(encoding="utf-8"))
    mdata["hermetic"] = False
    mpath.write_text(json.dumps(mdata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    r = subprocess.run(
        [
            "cmake", "-S", str(tvb_lib_dir), "-B", str(tmp_path / "b_nonhermetic"),
            "-DTVB_CPP_BUILD_EXTENSION=OFF",
            "-DTVB_CPP_BUILD_TESTS=ON",
            f"-DTVB_CPP_PREGENERATED_DIR={pregen}",
            f"-DPython_EXECUTABLE={sys.executable}",
        ],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode != 0, "Expected CMake to reject manifest with hermetic=false!"


def test_wheel_retains_cmake_extension_and_filters_dirty_source_binaries(tmp_path):
    """[tool.scikit-build] must filter dirty source binaries in sdist.exclude without stripping CMake installs."""
    tomllib = pytest.importorskip("tomllib")
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")
    pyproject = tomllib.loads((tvb_lib_dir / "pyproject.toml").read_text(encoding="utf-8"))
    sk_sdist_ex = pyproject["tool"]["scikit-build"]["sdist"]["exclude"]
    sk_wheel_ex = pyproject["tool"]["scikit-build"]["wheel"]["exclude"]

    for ext in (".so", ".pyd", ".dylib", ".bak"):
        assert f"**/backend/cpp/*{ext}" in sk_sdist_ex, f"Missing **/backend/cpp/*{ext} in sdist.exclude"
        assert not any(ext in pat for pat in sk_wheel_ex), (
            f"Unexpected binary/backup glob {ext!r} in wheel.exclude would strip CMake installs: {sk_wheel_ex}"
        )

    pytest.importorskip("scikit_build_core")
    if shutil.which("cmake") is None:
        pytest.skip("cmake not installed")

    def _seed_dirty_pkg(pkg_dir: Path, cmake_text: str) -> None:
        (pkg_dir / "pyproject.toml").write_text(
            (tvb_lib_dir / "pyproject.toml").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (pkg_dir / "CMakeLists.txt").write_text(cmake_text, encoding="utf-8")
        (pkg_dir / "README.rst").write_text(
            (tvb_lib_dir / "README.rst").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (pkg_dir / "LICENSE").write_text("GPL-3.0\n", encoding="utf-8")
        cpp_dst = pkg_dir / "tvb" / "simulator" / "backend" / "cpp"
        cpp_dst.mkdir(parents=True, exist_ok=True)
        for rel in (
            Path("tvb/__init__.py"),
            Path("tvb/inference/__init__.py"),
            Path("tvb/simulator/__init__.py"),
            Path("tvb/simulator/backend/__init__.py"),
            Path("tvb/simulator/backend/cpp/__init__.py"),
            Path("tvb/simulator/backend/cpp/backend.py"),
        ):
            dst_file = pkg_dir / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            dst_file.write_text("# stub\n", encoding="utf-8")
        for dirty_name in (
            "stale_leak.so",
            "stale_leak.pyd",
            "stale_leak.dylib",
            "stale_leak.bak",
            "parity_audit.md",
        ):
            (cpp_dst / dirty_name).write_bytes(b"stale-artifact")

    # 1. Dirty-source wheel with TVB_CPP_BUILD_EXTENSION=OFF (real CMakeLists.txt)
    pure_src = tmp_path / "pure_src"
    pure_src.mkdir()
    _seed_dirty_pkg(pure_src, (tvb_lib_dir / "CMakeLists.txt").read_text(encoding="utf-8"))
    pure_whl_dir = tmp_path / "pure_wheels"
    pure_whl_dir.mkdir()
    r_pure = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from scikit_build_core.build import build_wheel; "
                "build_wheel(sys.argv[1], {'cmake.define.TVB_CPP_BUILD_EXTENSION': 'OFF'})"
            ),
            str(pure_whl_dir),
        ],
        cwd=str(pure_src),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_pure.returncode == 0, f"stdout:\n{r_pure.stdout}\nstderr:\n{r_pure.stderr}"
    pure_whls = list(pure_whl_dir.glob("*.whl"))
    assert len(pure_whls) == 1, pure_whls
    with zipfile.ZipFile(pure_whls[0]) as zf:
        names = zf.namelist()
    assert "tvb/simulator/backend/cpp/backend.py" in names
    assert "tvb/inference/__init__.py" in names
    for forbidden_ext in (".so", ".pyd", ".dylib", ".bak", "parity_audit.md"):
        leaked = [n for n in names if forbidden_ext in n]
        assert not leaked, f"Dirty source files leaked into pure wheel: {leaked}"

    # 2. Dirty-source wheel with CMake install(...) of real _cpp binary & out-of-tree python -I import
    _cpp = _require_cpp()

    real_ext_path = Path(_cpp.__file__).resolve()
    ext_src = tmp_path / "ext_src"
    ext_src.mkdir()
    synth_cmake = (
        "cmake_minimum_required(VERSION 3.19...3.26)\n"
        "project(tvb_library LANGUAGES NONE)\n"
        f"configure_file(\"{real_ext_path.as_posix()}\" \"${{CMAKE_CURRENT_BINARY_DIR}}/{real_ext_path.name}\" COPYONLY)\n"
        f"install(FILES \"${{CMAKE_CURRENT_BINARY_DIR}}/{real_ext_path.name}\"\n"
        "  DESTINATION tvb/simulator/backend/cpp)\n"
    )
    _seed_dirty_pkg(ext_src, synth_cmake)
    ext_whl_dir = tmp_path / "ext_wheels"
    ext_whl_dir.mkdir()
    r_ext = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from scikit_build_core.build import build_wheel; build_wheel(sys.argv[1])",
            str(ext_whl_dir),
        ],
        cwd=str(ext_src),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_ext.returncode == 0, f"stdout:\n{r_ext.stdout}\nstderr:\n{r_ext.stderr}"
    ext_whls = list(ext_whl_dir.glob("*.whl"))
    assert len(ext_whls) == 1, ext_whls
    expected_member = f"tvb/simulator/backend/cpp/{real_ext_path.name}"
    site_dir = tmp_path / "installed_wheel"
    with zipfile.ZipFile(ext_whls[0]) as zf:
        ext_names = zf.namelist()
        assert expected_member in ext_names, (
            f"CMake-installed {real_ext_path.name} was stripped from the wheel!"
        )
        assert "tvb/inference/__init__.py" in ext_names
        for dirty_name in (
            "stale_leak.so",
            "stale_leak.pyd",
            "stale_leak.dylib",
            "stale_leak.bak",
            "parity_audit.md",
        ):
            assert not any(dirty_name in n for n in ext_names), f"Dirty file {dirty_name} leaked: {ext_names}"
        zf.extractall(site_dir)

    expected_models = len(_cpp.ir.list_models())
    assert expected_models >= 30
    numpy_site_parent = str(Path(np.__file__).resolve().parents[1])
    r_imp = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            (
                "import sys; from pathlib import Path; "
                "sys.path.insert(0, sys.argv[2]); "
                "sys.path.insert(0, sys.argv[1]); "
                "import tvb.simulator.backend.cpp._cpp as m; "
                "import tvb.inference as inf_pkg; "
                "root = Path(sys.argv[1]).resolve(); "
                "assert Path(m.__file__).resolve().is_relative_to(root), m.__file__; "
                "assert Path(inf_pkg.__file__).resolve().is_relative_to(root), inf_pkg.__file__; "
                "assert hasattr(m, 'cde') and hasattr(m, 'infer'); "
                "assert len(m.ir.list_models()) == int(sys.argv[3])"
            ),
            str(site_dir),
            numpy_site_parent,
            str(expected_models),
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_imp.returncode == 0, f"stdout:\n{r_imp.stdout}\nstderr:\n{r_imp.stderr}"


def test_readme_and_workflow_docs_hygiene():
    """Verify cpp README v2 doc accuracy and win-tests.yml trailing whitespace."""
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    readme_path = (
        tvb_lib_dir / "tvb" / "simulator" / "backend" / "cpp" / "README.md"
    )
    if not readme_path.is_file():
        pytest.skip("cpp/README.md not present")
    readme_txt = readme_path.read_text(encoding="utf-8")
    assert "-sSIDE_MODULE=2" in readme_txt
    assert "models_manifest.json" in readme_txt
    assert "_core.cpp" not in readme_txt
    assert "-sSIDE_MODULE=1" not in readme_txt
    assert "Bounded v1 compatibility" not in readme_txt
    assert "v1 `Sim`" not in readme_txt
    assert "Unified v2 IR (`IrRunner` / `SweepRunner`)" in readme_txt

    win_yml_path = tvb_lib_dir.parent / ".github" / "workflows" / "win-tests.yml"
    if not win_yml_path.is_file():
        pytest.skip("CI workflow .github/workflows/win-tests.yml not present outside git repo")
    win_yml = win_yml_path.read_text(encoding="utf-8")
    trailing = [
        idx + 1
        for idx, line in enumerate(win_yml.splitlines())
        if line != line.rstrip(" \t")
    ]
    assert not trailing, f"Trailing whitespace in .github/workflows/win-tests.yml lines: {trailing}"


def test_wgsl_model_codegen_determinism_and_manifest(tmp_path):
    """Verify dfungen --hermetic --emit-wgsl-dir matches checked-in WGSL shaders."""
    pytest.importorskip("scipy")
    assert dfungen.emit_glsl_shaders is dfungen.emit_wgsl_shaders

    out_dir = tmp_path / "wgsl_gen"
    assert (
        dfungen._main(
            ["--strict", "--only-supported", "--hermetic", "--emit-wgsl-dir", str(out_dir)]
        )
        == 0
    )
    gen_files = sorted(out_dir.glob("model_*.wgsl"))
    assert len(gen_files) == 27
    by_name = {p.name: p.read_text(encoding="utf-8") for p in gen_files}
    for fname, txt in by_name.items():
        assert fname.endswith(".wgsl")
        assert '// @include "common/tvb_dfun_common.wgsl"' in txt
        assert "@compute @workgroup_size(64, 1, 1)" in txt
        for forbidden in ("#include", "#version", "uintBitsToFloat", "floatBitsToUint", "roundEven", "FP64_CONST"):
            assert forbidden not in txt, f"Forbidden GLSL token {forbidden!r} in {fname}"

    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is not None:
        checked_in_dir = (
            tvb_lib_dir / "tvb" / "simulator" / "backend" / "cpp" / "src" / "shaders_sweep" / "models_gen"
        )
        if checked_in_dir.is_dir():
            checked_files = sorted(checked_in_dir.glob("model_*.wgsl"))
            assert len(checked_files) == 27
            lit_re = re.compile(
                r"^(var<private>\s+[A-Za-z0-9_]+_lit:\s+array<f32,\s*\d+>\s*=\s*array<f32,\s*\d+>\()([^)]*)(\);)$"
            )
            for ref_p in checked_files:
                assert ref_p.name in by_name, f"Missing {ref_p.name} from dfungen.emit_wgsl_shaders"
                gen_txt = by_name[ref_p.name]
                ref_txt = ref_p.read_text(encoding="utf-8")
                if gen_txt == ref_txt:
                    continue
                # Derived quadrature literals (e.g. ReducedSetFitzHughNagumo IE_i/II_i)
                # can differ at ~1e-17 (float64 cancellation noise) across libm/SIMD
                # implementations under --hermetic; all non-literal lines must match exactly.
                gen_lines = gen_txt.splitlines()
                ref_lines = ref_txt.splitlines()
                assert len(gen_lines) == len(ref_lines), (
                    f"Checked-in {ref_p.name} line count drifted from dfungen.emit_wgsl_shaders"
                )
                for lno, (gl, rl) in enumerate(zip(gen_lines, ref_lines), start=1):
                    if gl == rl:
                        continue
                    gm = lit_re.match(gl)
                    rm = lit_re.match(rl)
                    assert gm and rm and gm.group(1) == rm.group(1) and gm.group(3) == rm.group(3), (
                        f"Checked-in {ref_p.name}:{lno} drifted from dfungen.emit_wgsl_shaders:\n"
                        f"  gen: {gl}\n  ref: {rl}"
                    )
                    gvals = np.array([float(x.strip()) for x in gm.group(2).split(",")], dtype=np.float64)
                    rvals = np.array([float(x.strip()) for x in rm.group(2).split(",")], dtype=np.float64)
                    np.testing.assert_allclose(
                        gvals,
                        rvals,
                        rtol=1e-6,
                        atol=1e-12,
                        err_msg=f"Checked-in {ref_p.name}:{lno} literal array drifted",
                    )
        bundle_dir = tvb_lib_dir / "tvb" / "simulator" / "backend" / "cpp" / "shaders_wgsl"
        if bundle_dir.is_dir():
            manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
            assert len(manifest) == 72
            for pid in range(52):
                fname = manifest[str(pid)]
                assert (bundle_dir / fname).is_file()
            for dl_pid in range(20):
                fname = manifest[f"dl_{dl_pid}"]
                assert (bundle_dir / fname).is_file()


def test_wgsl_validate63_dfungen_double_math_and_webgpu_guards():
    """Verify Naga --validate 63 coverage, double dfungen algebraic rewrites, and WebGPU safety guards."""
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    cpp_dir = tvb_lib_dir / "tvb" / "simulator" / "backend" / "cpp"
    compile_py_path = tvb_lib_dir / "cpp" / "src" / "shaders_sweep" / "compile_sweep_shaders.py"
    if not compile_py_path.is_file():
        compile_py_path = cpp_dir / "src" / "shaders_sweep" / "compile_sweep_shaders.py"
    compiler_py = compile_py_path.read_text(encoding="utf-8")
    assert '"--validate", "63"' in compiler_py

    # Double-precision dfungen rewrites + split fp64 literals + int() cast separation
    lo_pair = dfungen._fmt_wgsl_fp64(1.0e-6)
    m = re.match(r"vec2<f32>\(([^,]+),\s*([^)]+)\)", lo_pair)
    assert m is not None and float(m.group(2)) != 0.0, lo_pair

    w_logistic = dfungen._translate_wgsl("1.0 / (1.0 + exp(v))", {"v": ("x", "d")}, precision="double")
    assert "tvb_logistic_neg_d" in w_logistic[0]
    w_logratio = dfungen._translate_wgsl("log(a) - log(b)", {"a": ("va", "d"), "b": ("vb", "d")}, precision="double")
    assert "tvb_log_ratio_d" in w_logratio[0]
    w_int = dfungen._translate_wgsl("int(a)", {"a": ("va", "d")}, precision="double")
    assert "fp64_trunc" in w_int[0]

    # WebGPU runner timeout, staging unmap, and error scope guards
    runner_txt = (cpp_dir / "webgpu_runner.py").read_text(encoding="utf-8")
    for token in ("unmapAllStaging", "popErrorScope", "reqId"):
        assert token in runner_txt, f"Missing {token!r} in webgpu_runner.py"

    # Optional live Naga --validate 63 check across all 72 bundled WGSL shaders
    naga_bin = shutil.which("naga") or (
        "/tmp/tvb-wgsl-tools/bin/naga" if Path("/tmp/tvb-wgsl-tools/bin/naga").is_file() else None
    )
    bundle_dir = cpp_dir / "shaders_wgsl"
    if naga_bin and bundle_dir.is_dir():
        from tvb.simulator.backend.cpp import webgpu_runner
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            for pid in range(52):
                src = webgpu_runner.resolve_wgsl_source(pid, shader_dir=bundle_dir)
                p = td_p / f"s_{pid:02d}.wgsl"
                p.write_text(src, encoding="utf-8")
                r = subprocess.run([naga_bin, "--validate", "63", str(p)], capture_output=True, text=True, check=False)
                assert r.returncode == 0, f"naga --validate 63 failed on sweep {pid}: {r.stderr}"
            for dl_pid in range(20):
                src = webgpu_runner.resolve_dl_wgsl_source(dl_pid, shader_dir=bundle_dir)
                p = td_p / f"d_{dl_pid:02d}.wgsl"
                p.write_text(src, encoding="utf-8")
                r = subprocess.run([naga_bin, "--validate", "63", str(p)], capture_output=True, text=True, check=False)
                assert r.returncode == 0, f"naga --validate 63 failed on dl {dl_pid}: {r.stderr}"


def test_dfungen_shadowed_constants_and_pi_compile_cleanly(tmp_path):
    """C++ and AD kernel emitters must skip const pi/dfun_constants shadowed by args/params/intermediates."""
    from tvb.basic.neotraits.api import NArray, Range
    from tvb.simulator.models.base import Model

    class ShadowConstModel(Model):
        pi = NArray(default=np.array([2.0]), domain=Range(lo=-10.0, hi=10.0))
        parameter_names = ("pi",)
        state_variables = ("x",)
        _nvar = 1
        cvar = np.array([0], dtype=np.int32)
        coupling_terms = ("c0",)
        dfun_constants = {"k": 3.0, "tmp": 5.0}
        dfun_helpers = [("scale", "k", "2.0 * k")]
        dfun_intermediates = [("tmp", "x + 1.0")]
        state_variable_dfuns = {"x": "scale(tmp) + k + pi * c0"}

        def dfun(self, sv, c, local_coupling=0.0):
            return 2.0 * (sv + 1.0) + 3.0 + self.pi * c

    m = ShadowConstModel()
    m.configure()

    hdr, _ = dfungen.emit_kernels_header(models={"ShadowConstModel": m})
    ad_section = hdr.split("namespace tvb::gen::ad")[1]
    helper_block = ad_section.split("dfun_ShadowConstModel_ad")[0]
    body_block = ad_section.split("dfun_ShadowConstModel_ad")[1]
    assert "const HScalar k =" not in helper_block
    assert "const Inner pi = tvb::ad::tvb_cast_scalar<Inner>(tvb::ad::kPiD);" not in body_block
    assert "const Inner tmp = tvb::ad::tvb_cast_scalar<Inner>" not in body_block

    from tvb.simulator.backend.cpp import expr_compiler

    expr_compiler.clear_custom_expr_cache()
    try:
        mi = expr_compiler.ensure_custom_expr_model(m)
        assert mi.name == "ShadowConstModel"
        assert expr_compiler.has_custom_expr_model("ShadowConstModel")
    finally:
        expr_compiler.clear_custom_expr_cache()


def _header_layer_violations(
    hp: Path, inc_root: Path, allowed_deps: dict, inc_re: re.Pattern
) -> list:
    rel = hp.relative_to(inc_root)
    src_layer = rel.parts[0]
    if src_layer not in allowed_deps:
        return []
    violations = []
    text = hp.read_text(encoding="utf-8", errors="ignore")
    for match in inc_re.finditer(text):
        target = (hp.parent / match.group(1)).resolve()
        if not str(target).startswith(str(inc_root)):
            continue
        trel = target.relative_to(inc_root)
        dst_layer = trel.parts[0]
        if dst_layer in allowed_deps and dst_layer != src_layer:
            if dst_layer not in allowed_deps[src_layer]:
                violations.append(f"{rel} -> {trel} ({src_layer} -> {dst_layer})")
    return violations


def _find_include_cycles(graph: dict) -> list:
    state = {}
    stack = []
    cycles = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in graph.get(node, ()):
            st = state.get(nxt, 0)
            if st == 1:
                idx = stack.index(nxt)
                cycles.append(" -> ".join(stack[idx:] + [nxt]))
            elif st == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            dfs(node)
    return cycles


def test_cpp_sdk_headers_strict_acyclic_layer_dag():
    """Verify public C++ SDK headers form a strict acyclic layer and file DAG."""
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    inc_root = (tvb_lib_dir / "cpp" / "include" / "tvb").resolve()
    allowed_deps = {
        "core": set(),
        "gdist": {"core"},
        "models": {"core"},
        "bifurcation": {"core", "models"},
        "gpu": {"core", "models"},
        "ml": {"core", "gpu"},
        "sim": {"core", "gdist", "models", "bifurcation", "gpu"},
        "fit": {"core", "gdist", "models", "bifurcation", "gpu", "sim"},
        "sbi": {"core", "gdist", "models", "bifurcation", "gpu", "ml", "sim", "fit"},
    }
    inc_re = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)
    violations = []
    graph = {}
    all_headers = sorted(inc_root.rglob("*.hpp")) + sorted(inc_root.rglob("*.inc"))
    for hp in all_headers:
        violations.extend(_header_layer_violations(hp, inc_root, allowed_deps, inc_re))
        rel_str = hp.relative_to(inc_root).as_posix()
        text = hp.read_text(encoding="utf-8", errors="ignore")
        deps = []
        for match in inc_re.finditer(text):
            target = (hp.parent / match.group(1)).resolve()
            if str(target).startswith(str(inc_root)) and target.is_file():
                deps.append(target.relative_to(inc_root).as_posix())
        graph[rel_str] = deps

    assert violations == [], f"Upward or forbidden cross-layer includes found: {violations}"
    cycles = _find_include_cycles(graph)
    assert cycles == [], f"Circular header includes found: {cycles}"


def test_cpp_engine_headers_stay_lean_declarations():
    """Verify out-of-line C++ engine headers stay compact declaration files."""
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    inc_root = tvb_lib_dir / "cpp" / "include" / "tvb"
    lean_headers = (
        "sim/tvb_runner.hpp",
        "sim/tvb_sweep.hpp",
        "fit/tvb_adjoint.hpp",
        "fit/tvb_stan_nuts.hpp",
        "fit/tvb_fit_posterior.hpp",
        "fit/tvb_shooting_posterior.hpp",
    )
    for rel in lean_headers:
        path = inc_root / rel
        assert path.is_file(), f"Missing SDK header: {path}"
        n_lines = len(path.read_text(encoding="utf-8").splitlines())
        assert n_lines < 600, f"{rel} grew to {n_lines} lines (expected < 600 declaration-only)"


def test_cpp_single_thread_pool_spawner_and_umbrella_headers():
    """Verify std::thread is centralized in ThreadPool and umbrella headers exist."""
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    inc_root = tvb_lib_dir / "cpp" / "include" / "tvb"
    for name in (
        "core.hpp",
        "models.hpp",
        "ml.hpp",
        "sim.hpp",
        "fit.hpp",
        "bifurcation.hpp",
        "sbi.hpp",
        "tvb.hpp",
    ):
        assert (inc_root / name).is_file(), f"Missing umbrella header: {name}"

    core_umbrella = (inc_root / "core.hpp").read_text(encoding="utf-8")
    for ch in sorted((inc_root / "core").glob("*.hpp")):
        assert f'"core/{ch.name}"' in core_umbrella, f"core.hpp missing {ch.name}"

    ml_umbrella = (inc_root / "ml.hpp").read_text(encoding="utf-8")
    assert '"ml/tvb_cde.hpp"' in ml_umbrella
    sim_umbrella = (inc_root / "sim.hpp").read_text(encoding="utf-8")
    assert '"sim/tvb_cde.hpp"' not in sim_umbrella
    assert '"ml.hpp"' in (inc_root / "tvb.hpp").read_text(encoding="utf-8")
    assert sim_umbrella.index('"sim/tvb_sweep_types.hpp"') < sim_umbrella.index('"sim/tvb_gpu_device.hpp"')

    spawn_re = re.compile(
        r"\bstd::(?:vector<\s*std::thread\s*>|make_(?:unique|shared)<\s*std::thread\s*>|thread(?:\s+\w+\s*[(\{]|\s*\{))"
    )
    bad_spawners = []
    for base_dir in (tvb_lib_dir / "cpp" / "include", tvb_lib_dir / "cpp" / "src"):
        for src_p in sorted(base_dir.rglob("*.hpp")) + sorted(base_dir.rglob("*.cpp")):
            rel_s = src_p.relative_to(tvb_lib_dir / "cpp").as_posix()
            if rel_s in ("include/tvb/core/thread_pool.hpp", "src/thread_pool.cpp"):
                continue
            txt = src_p.read_text(encoding="utf-8", errors="ignore")
            if spawn_re.search(txt):
                bad_spawners.append(rel_s)

    assert bad_spawners == [], f"Unexpected std::thread spawners outside ThreadPool: {bad_spawners}"


def test_cpp_exception_hierarchy_mro_and_translation():
    """Verify typed C++ errors bind cleanly into Python's TvbError hierarchy."""
    from tvb.simulator.backend.cpp import _cpp

    assert issubclass(_cpp.TvbError, RuntimeError)
    assert issubclass(_cpp.CancelledError, _cpp.TvbError)
    assert issubclass(_cpp.InvalidGraphError, _cpp.TvbError)
    assert issubclass(_cpp.DivergenceError, _cpp.TvbError)


def test_cpp_nanobind_bindings_split_below_2000_loc():
    """Verify all nanobind C++ binding TUs and helpers stay strictly < 2,000 LOC."""
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    nb_dir = tvb_lib_dir / "tvb" / "simulator" / "backend" / "cpp" / "src"
    for deleted in ("nb_models_sim.cpp", "nb_sweep_features.cpp", "nb_fit.cpp"):
        assert not (nb_dir / deleted).exists(), f"Removed monolith still exists: {deleted}"

    nb_files = sorted(nb_dir.glob("nb_*.cpp")) + sorted(nb_dir.glob("nb_*.hpp"))
    assert nb_files, "No nanobind nb_* files found"
    oversized = [
        (p.name, len(p.read_text(encoding="utf-8").splitlines()))
        for p in nb_files
        if len(p.read_text(encoding="utf-8").splitlines()) >= 2000
    ]
    assert oversized == [], f"Nanobind files >= 2000 LOC: {oversized}"


def test_cpp_mrdocs_config_and_public_header_docstrings():
    """Verify MrDocs config, CMake doc toggle, and `///` doc comments across public SDK headers."""
    tvb_lib_dir = _find_tvb_library_checkout()
    if tvb_lib_dir is None:
        pytest.skip("Not running inside a tvb_library source checkout")

    mrdocs_yml = tvb_lib_dir / "cpp" / "mrdocs.yml"
    assert mrdocs_yml.is_file(), f"Missing MrDocs config: {mrdocs_yml}"
    cfg_txt = mrdocs_yml.read_text(encoding="utf-8")
    assert "source-root:" in cfg_txt
    assert "input:" in cfg_txt
    assert "include/tvb" in cfg_txt

    doxyfile = tvb_lib_dir / "cpp" / "Doxyfile"
    assert doxyfile.is_file(), f"Missing Doxygen config: {doxyfile}"
    doxy_txt = doxyfile.read_text(encoding="utf-8")
    assert "include/tvb" in doxy_txt
    assert "README.md" in doxy_txt
    assert (tvb_lib_dir / "cpp" / "README.md").is_file()

    cmake_txt = (tvb_lib_dir / "cpp" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "TVB_CPP_BUILD_DOCS" in cmake_txt

    inc_root = tvb_lib_dir / "cpp" / "include" / "tvb"
    missing_docs = [
        hp.relative_to(inc_root).as_posix()
        for hp in sorted(inc_root.rglob("*.hpp"))
        if "///" not in hp.read_text(encoding="utf-8", errors="ignore")
    ]
    assert missing_docs == [], f"Public headers missing /// MrDocs docstrings: {missing_docs}"


def test_expr_compiler_depth_dag_caps_and_lookup_enforcement():
    """Verify AST depth/DAG caps in expr_compiler and allow_custom=False gating."""
    from tvb.simulator.backend.cpp import _cpp
    from tvb.simulator.backend.cpp import _ir_lowering_network as ir_low
    ir = _cpp.ir
    from tvb.simulator.backend.cpp import expr_compiler
    from tvb.simulator.models.base import Model
    from tvb.basic.neotraits.api import Final, List, NArray, Range
    import numpy as np

    class CustomGuardOsc(Model):
        alpha = NArray(default=np.array([0.5]), domain=Range(lo=0.0, hi=2.0, step=0.01))
        coupling_terms = Final(default=["cx"])
        parameter_names = List(of=str, default=["alpha"])
        state_variables = ("x",)
        _nvar = 1
        cvar = np.array([0], dtype=np.int32)
        state_variable_range = Final(default={"x": np.array([-1.0, 1.0])})
        variables_of_interest = List(of=str, choices=("x",), default=("x",))
        state_variable_dfuns = Final(default={"x": "-alpha * x + cx"})

        def dfun(self, sv, coupling, local_coupling=0.0):
            return -self.alpha * sv + coupling[0]

    m = CustomGuardOsc()
    m.configure()
    expr_compiler.clear_custom_expr_cache()
    try:
        info = ir_low._lookup_model_info(m, allow_custom=True)
        assert info.id >= ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID
        with pytest.raises(NotImplementedError):
            ir_low._lookup_model_info(m, allow_custom=False)

        # Deep AST recursion guard (> MAX_AST_DEPTH = 128)
        deep_expr = "x"
        for _ in range(expr_compiler.MAX_AST_DEPTH + 10):
            deep_expr = f"({deep_expr} + 0.0)"
        norm = expr_compiler._ExprNormalizer({"x", "alpha", "cx"}, {}, [], [0])
        with pytest.raises(ValueError, match="maximum AST nesting depth"):
            norm.normalize(deep_expr)

        # Exponential helper DAG expansion guard (> MAX_HELPER_CALLS)
        class BlowupHelperOsc(CustomGuardOsc):
            dfun_helpers = Final(
                default=tuple(
                    (f"h{i}", "u", f"h{i + 1}(u) + h{i + 1}(u)")
                    for i in range(12)
                ) + (("h12", "u", "u * 1.0"),)
            )
            state_variable_dfuns = Final(default={"x": "h0(x)"})

        mb = BlowupHelperOsc()
        mb.configure()
        with pytest.raises(ValueError, match="maximum helper call expansion"):
            expr_compiler._normalize_model_expressions(mb, ["x"], ["alpha"], ["cx"])
    finally:
        expr_compiler.clear_custom_expr_cache()


def test_expr_compiler_subclasses_mpr_and_kionex_match_builtin():
    """Verify custom subclasses of both MontbrioPazoRoxin and KIonEx compile via ExprVm."""
    from tvb.simulator import models as tvb_models
    from tvb.simulator.backend.cpp import _cpp
    from tvb.simulator.backend.cpp import expr_compiler
    from tvb.simulator.backend.cpp import _ir_lowering_network as ir_low

    expr_compiler.clear_custom_expr_cache()
    try:
        for base_cls in (tvb_models.MontbrioPazoRoxin, tvb_models.KIonEx):
            sub_cls = type(f"{base_cls.__name__}ExprSubRegression", (base_cls,), {})
            base_m = base_cls()
            sub_m = sub_cls()
            base_m.configure()
            sub_m.configure()

            info_sub = expr_compiler.ensure_custom_expr_model(sub_m)
            assert info_sub.id >= _cpp.ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID

            info_base = ir_low._lookup_model_info(base_m, allow_custom=False)
            assert info_base.id < _cpp.ir.FIRST_DYNAMIC_CUSTOM_MODEL_ID
            assert tuple(info_sub.svar_names) == tuple(info_base.svar_names)
            assert tuple(info_sub.parm_names) == tuple(info_base.parm_names)
            assert tuple(info_sub.cvar_indices) == tuple(info_base.cvar_indices)
            assert tuple(info_sub.stvar_indices) == tuple(info_base.stvar_indices)
    finally:
        expr_compiler.clear_custom_expr_cache()



