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
Standalone roundtrip, trait, and summary tests for ``tvb.datatypes.inference``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import types
import numpy as np
import pytest

from tvb.basic import readers
from tvb.basic.neotraits.api import NArray
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
    _InferenceDataType,
)


def _sample_bank() -> SimulationBank:
    rng = np.random.default_rng(12)
    theta = rng.normal(size=(10, 2)).astype(np.float32)
    features = rng.normal(size=(10, 5)).astype(np.float32)
    mask = np.array([True, True, False] + [True] * 8, dtype=bool)
    return SimulationBank(
        theta=theta,
        features=features,
        valid_mask=mask,
        param_names=["a", "b"],
        feature_names=["mean", "std", "f2", "f3", "f4"],
        prior_spec={"kind": "BoxUniform", "low": [-1.0, -1.0], "high": [1.0, 1.0]},
        feature_config={"features": ["mean", "std"], "token_shape": [2, 3]},
        n_sims=11,
        n_valid=10,
        seed=42,
        simulator_gid="sim-gid-123",
    )


def _sample_posterior() -> AmortizedPosterior:
    blob = np.arange(64, dtype=np.uint8)
    return AmortizedPosterior(
        estimator_kind="NSF",
        ensemble_size=2,
        param_names=["a", "b"],
        feature_names=["f0", "f1", "f2"],
        prior_spec={"kind": "BoxUniform"},
        feature_config={"features": ["mean"]},
        tvbn_blob=blob,
        backend_kind="numpy",
        loss_history=np.array([2.5, 1.8, 1.1], dtype=np.float64),
        val_loss_history=np.array([2.6, 1.9, 1.2], dtype=np.float64),
        training_metadata={"n_train": 100, "nested": {"x": [1, 2]}},
    )


def _sample_report() -> PosteriorCalibrationReport:
    rng = np.random.default_rng(7)
    return PosteriorCalibrationReport(
        param_names=["a", "b"],
        sbc_ranks=rng.integers(0, 100, size=(20, 2), dtype=np.int64),
        coverage_levels=np.array([0.5, 0.9], dtype=np.float64),
        central_coverage=np.array([[0.48, 0.52], [0.89, 0.91]], dtype=np.float64),
        hpd_coverage=np.array([0.51, 0.88], dtype=np.float64),
        shrinkage=rng.uniform(0.5, 0.95, size=(20, 2)).astype(np.float64),
        zscore=rng.normal(size=(20, 2)).astype(np.float64),
        ks_pvalues=np.array([0.34, 0.67], dtype=np.float64),
        n_calibration=20,
        n_posterior_samples=100,
    )


def _sample_result() -> PosteriorResult:
    rng = np.random.default_rng(9)
    samples = rng.normal(size=(50, 2)).astype(np.float64)
    return PosteriorResult(
        param_names=["a", "b"],
        samples=samples,
        log_prob=rng.normal(size=50).astype(np.float64),
        map_estimate=np.array([0.1, -0.2], dtype=np.float64),
        posterior_mean=np.mean(samples, axis=0),
        posterior_std=np.std(samples, axis=0),
        posterior_q05=np.quantile(samples, 0.05, axis=0),
        posterior_q50=np.quantile(samples, 0.50, axis=0),
        posterior_q95=np.quantile(samples, 0.95, axis=0),
        active_eigenvalues=np.array([3.2, 0.4], dtype=np.float64),
        active_eigenvectors=np.eye(2, dtype=np.float64),
        x_obs=np.array([0.5, -0.1, 0.2], dtype=np.float64),
        simulator_gid="sim-gid-456",
    )


@pytest.mark.parametrize(
    "factory,cls",
    [
        (_sample_bank, SimulationBank),
        (_sample_posterior, AmortizedPosterior),
        (_sample_report, PosteriorCalibrationReport),
        (_sample_result, PosteriorResult),
    ],
)
@pytest.mark.parametrize("ext", [".npz", ".h5"])
def test_datatype_save_load_roundtrip(tmp_path, factory, cls, ext):
    if ext == ".h5" and not readers.H5PY_SUPPORT:
        pytest.skip("h5py is unavailable")

    obj = factory()
    out_path = tmp_path / f"artifact{ext}"
    saved = Path(obj.save(out_path))
    assert saved.exists()

    loaded = cls.from_file(saved)
    assert isinstance(loaded, cls)
    assert loaded.param_names == obj.param_names
    assert loaded.summary_info()["DataType"] == cls.__name__

    for name in type(obj).declarative_attrs:
        val_orig = getattr(obj, name)
        val_load = getattr(loaded, name)
        if isinstance(val_orig, np.ndarray):
            assert val_load.dtype == val_orig.dtype
            np.testing.assert_array_equal(val_load, val_orig)
        else:
            assert val_load == val_orig


def test_trait_dtypes_and_neotraits_compatibility():
    bank = _sample_bank()
    assert bank.theta.dtype == np.float32
    assert bank.features.dtype == np.float32
    assert bank.valid_mask.dtype == np.bool_

    post = _sample_posterior()
    assert post.tvbn_blob.dtype == np.uint8
    assert post.blob_bytes == post.tvbn_blob.tobytes()

    # Custom array trait subclasses must remain NArray subclasses for neocom H5 integration.
    assert isinstance(SimulationBank.theta, NArray)
    assert isinstance(AmortizedPosterior.tvbn_blob, NArray)
    assert isinstance(PosteriorCalibrationReport.sbc_ranks, NArray)


def test_token_features_and_large_h5_attribute_roundtrip(tmp_path):
    if not readers.H5PY_SUPPORT:
        pytest.skip("h5py is unavailable")

    rng = np.random.default_rng(3)
    # Build > 64KB JSON inside feature_config to verify dataset overflow fallback in HDF5.
    big_sc = rng.normal(size=5000).tolist()
    bank = SimulationBank(
        theta=rng.normal(size=(4, 2)).astype(np.float32),
        features=rng.normal(size=(4, 6, 3)).astype(np.float32),
        valid_mask=np.ones(4, dtype=bool),
        param_names=["a", "b"],
        feature_names=[f"tok_{i}" for i in range(18)],
        feature_config={"token_shape": [6, 3], "sc_tril": big_sc},
        n_sims=4,
        n_valid=4,
    )
    h5_path = tmp_path / "large_meta.h5"
    bank.save(h5_path)
    loaded = SimulationBank.from_file(h5_path)
    np.testing.assert_array_equal(loaded.features, bank.features)
    assert len(loaded.feature_config["sc_tril"]) == 5000


def test_mismatch_and_error_guards(tmp_path, monkeypatch):
    bank = _sample_bank()
    npz_path = tmp_path / "bank.npz"
    bank.save(npz_path)

    with pytest.raises(ValueError, match="AmortizedPosterior"):
        AmortizedPosterior.from_file(npz_path)

    bad_path = tmp_path / "bank.json"
    with pytest.raises(ValueError, match="Unsupported inference datatype file extension"):
        bank.save(bad_path)

    monkeypatch.setattr(readers, "H5PY_SUPPORT", False)
    with pytest.raises(ImportError, match="h5py"):
        bank.save(tmp_path / "blocked.h5")


def test_deepcopy_deep_copies_dicts_and_arrays():
    bank = _sample_bank()
    bank.feature_config["nested"] = {"rates": [5.0, 100.0]}
    copied = copy.deepcopy(bank)

    assert copied is not bank
    assert copied.prior_spec == bank.prior_spec
    assert copied.feature_config == bank.feature_config
    assert copied.prior_spec is not bank.prior_spec
    assert copied.feature_config is not bank.feature_config
    assert copied.feature_config["nested"] is not bank.feature_config["nested"]

    copied.prior_spec["injected_key"] = 999
    copied.feature_config["nested"]["rates"].append(250.0)
    copied.theta[0, 0] += 100.0
    assert "injected_key" not in bank.prior_spec
    assert bank.feature_config["nested"]["rates"] == [5.0, 100.0]
    assert not np.allclose(copied.theta[0, 0], bank.theta[0, 0])


def test_polymorphic_h5_and_tvb_neocom_fallback(tmp_path, monkeypatch):
    if not readers.H5PY_SUPPORT:
        pytest.skip("h5py is unavailable")
    import h5py

    bank = _sample_bank()
    neocom_path = tmp_path / "neocom_written.h5"
    with h5py.File(str(neocom_path), "w") as h5f:
        h5f.attrs["TVB_written_by"] = "tvb.datatypes.inference_h5.SimulationBankH5"
        h5f.attrs["TVB_gid"] = str(bank.gid)
        h5f.attrs["TVB_param_names"] = json.dumps(list(bank.param_names))
        h5f.attrs["TVB_feature_names"] = json.dumps(list(bank.feature_names))
        h5f.attrs["TVB_prior_spec"] = json.dumps(bank.prior_spec)
        h5f.attrs["TVB_feature_config"] = json.dumps(bank.feature_config)
        h5f.attrs["TVB_n_sims"] = int(bank.n_sims)
        h5f.attrs["TVB_n_valid"] = int(bank.n_valid)
        h5f.attrs["TVB_seed"] = int(bank.seed)
        h5f.attrs["TVB_simulator_gid"] = bank.simulator_gid
        h5f.create_dataset("theta", data=bank.theta)
        h5f.create_dataset("features", data=bank.features)
        h5f.create_dataset("valid_mask", data=bank.valid_mask)

    loaded_poly = _InferenceDataType.from_file(neocom_path)
    loaded_exact = SimulationBank.from_file(neocom_path)
    for loaded in (loaded_poly, loaded_exact):
        assert isinstance(loaded, SimulationBank)
        assert loaded.param_names == bank.param_names
        assert loaded.prior_spec == bank.prior_spec
        assert loaded.feature_config == bank.feature_config
        np.testing.assert_array_equal(loaded.theta, bank.theta)

    # Also verify polymorphic dispatch via tvb.core.neocom.h5 even when
    # REGISTRY.get_h5file_for_datatype(_InferenceDataType) returns None.
    fake_core = types.ModuleType("tvb.core")
    fake_neocom = types.ModuleType("tvb.core.neocom")
    fake_h5 = types.ModuleType("tvb.core.neocom.h5")

    class _FakeRegistry:
        @staticmethod
        def get_h5file_for_datatype(cls):
            return None if cls is _InferenceDataType else object()

    class _FakeH5File:
        @staticmethod
        def get_metadata_param(path, key):
            return "SimulationBankH5" if key == "written_by" else None

    calls = []

    def _fake_load(path):
        calls.append(path)
        return bank

    fake_h5.REGISTRY = _FakeRegistry
    fake_h5.H5File = _FakeH5File
    fake_h5.load = _fake_load
    fake_neocom.h5 = fake_h5
    fake_core.neocom = fake_neocom
    monkeypatch.setitem(sys.modules, "tvb.core", fake_core)
    monkeypatch.setitem(sys.modules, "tvb.core.neocom", fake_neocom)
    monkeypatch.setitem(sys.modules, "tvb.core.neocom.h5", fake_h5)

    dispatched = _InferenceDataType.from_file(neocom_path)
    assert dispatched is bank
    assert calls == [str(neocom_path)]
    with pytest.raises(ValueError, match="AmortizedPosterior"):
        AmortizedPosterior.from_file(neocom_path)
