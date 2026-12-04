# -*- coding: utf-8 -*-
#
#
# TheVirtualBrain-Framework Package. This package holds all Data Management, and
# Web-UI helpful to run brain-simulations. To use it, you also need to download
# TheVirtualBrain-Scientific Package (for simulators). See content of the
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
Integration tests for inference datatype H5 / DB Index triads and ``neocom.h5`` delegation.
"""

import json
import os
import uuid
import h5py
import numpy as np
import pytest

from tvb.adapters.datatypes.db.inference import (
    AmortizedPosteriorIndex,
    PosteriorCalibrationReportIndex,
    PosteriorResultIndex,
    SimulationBankIndex,
)
from tvb.adapters.datatypes.h5.inference_h5 import (
    AmortizedPosteriorH5,
    PosteriorCalibrationReportH5,
    PosteriorResultH5,
    SimulationBankH5,
)
from tvb.core.entities.storage import dao
from tvb.core.neocom import h5
from tvb.datatypes.inference import (
    AmortizedPosterior,
    PosteriorCalibrationReport,
    PosteriorResult,
    SimulationBank,
)
from tvb.tests.framework.core.base_testcase import TransactionalTestCase
from tvb.tests.framework.core.factory import TestFactory


def _make_bank(large_meta=False):
    rng = np.random.default_rng(11)
    fcfg = {"features": ["mean", "std"], "token_shape": [2, 3]}
    if large_meta:
        fcfg["sc_tril"] = rng.normal(size=5000).tolist()
    return SimulationBank(
        theta=rng.normal(size=(8, 2)).astype(np.float32),
        features=rng.normal(size=(8, 4)).astype(np.float32),
        valid_mask=np.array([True, False] + [True] * 7, dtype=bool),
        param_names=["brain.a", "brain.tau"],
        feature_names=["mean_0", "mean_1", "std_0", "std_1"],
        prior_spec={"kind": "BoxUniform", "low": [-3.0, 0.8], "high": [-1.5, 2.0]},
        feature_config=fcfg,
        n_sims=9,
        n_valid=8,
        seed=42,
        simulator_gid="sim-bank-gid",
    )


def _make_posterior(empty_val_loss=False):
    val_hist = np.empty(0, dtype=np.float64) if empty_val_loss else np.array([2.1, 1.4], dtype=np.float64)
    return AmortizedPosterior(
        estimator_kind="NSF",
        ensemble_size=2,
        param_names=["brain.a", "brain.tau"],
        feature_names=["mean_0", "std_0"],
        prior_spec={"kind": "BoxUniform", "low": [-3.0, 0.8], "high": [-1.5, 2.0]},
        feature_config={"features": ["mean", "std"]},
        tvbn_blob=np.arange(32, dtype=np.uint8),
        backend_kind="cpp",
        loss_history=np.array([2.3, 1.5, 1.1], dtype=np.float64),
        val_loss_history=val_hist,
        training_metadata={"param_dim": 2, "feature_dim": 2, "n_train": 8},
    )


def _make_report():
    rng = np.random.default_rng(7)
    return PosteriorCalibrationReport(
        param_names=["brain.a", "brain.tau"],
        sbc_ranks=rng.integers(0, 50, size=(12, 2), dtype=np.int64),
        coverage_levels=np.array([0.5, 0.9], dtype=np.float64),
        central_coverage=np.array([[0.45, 0.55], [0.85, 0.92]], dtype=np.float64),
        hpd_coverage=np.array([0.5, 0.9], dtype=np.float64),
        shrinkage=rng.uniform(0.3, 0.9, size=(12, 2)).astype(np.float64),
        zscore=rng.normal(size=(12, 2)).astype(np.float64),
        ks_pvalues=np.array([0.42, 0.18], dtype=np.float64),
        n_calibration=12,
        n_posterior_samples=50,
    )


def _make_result(empty_optional=False):
    rng = np.random.default_rng(5)
    samples = rng.normal(size=(25, 2)).astype(np.float64)
    evals = np.empty(0, dtype=np.float64) if empty_optional else np.array([2.5, 0.3], dtype=np.float64)
    evecs = np.empty((0, 0), dtype=np.float64) if empty_optional else np.eye(2, dtype=np.float64)
    x_obs = np.empty(0, dtype=np.float64) if empty_optional else np.array([0.1, -0.4], dtype=np.float64)
    return PosteriorResult(
        param_names=["brain.a", "brain.tau"],
        samples=samples,
        log_prob=rng.normal(size=25).astype(np.float64),
        map_estimate=np.array([-2.1, 1.2], dtype=np.float64),
        posterior_mean=np.mean(samples, axis=0),
        posterior_std=np.std(samples, axis=0),
        posterior_q05=np.quantile(samples, 0.05, axis=0),
        posterior_q50=np.quantile(samples, 0.50, axis=0),
        posterior_q95=np.quantile(samples, 0.95, axis=0),
        active_eigenvalues=evals,
        active_eigenvectors=evecs,
        x_obs=x_obs,
        simulator_gid="obs-gid-123",
    )


class TestInferenceNeocomPersistence(TransactionalTestCase):

    def transactional_setup_method(self):
        self.test_user = TestFactory.create_user("Neocom_Infer_User")
        self.test_project = TestFactory.create_project(self.test_user, "Neocom_Infer_Project")
        self.op = TestFactory.create_operation(self.test_user, self.test_project)

    @pytest.mark.parametrize(
        "builder,dt_cls,h5_cls,idx_cls",
        [
            (_make_bank, SimulationBank, SimulationBankH5, SimulationBankIndex),
            (_make_posterior, AmortizedPosterior, AmortizedPosteriorH5, AmortizedPosteriorIndex),
            (
                _make_report,
                PosteriorCalibrationReport,
                PosteriorCalibrationReportH5,
                PosteriorCalibrationReportIndex,
            ),
            (_make_result, PosteriorResult, PosteriorResultH5, PosteriorResultIndex),
        ],
    )
    def test_store_complete_load_from_index_and_fill_from_h5(
        self, builder, dt_cls, h5_cls, idx_cls
    ):
        dt = builder()
        idx = h5.store_complete(dt, self.op.id, self.op.project.name)
        idx.fk_from_operation = self.op.id
        idx = dao.store_entity(idx)

        assert isinstance(idx, idx_cls)
        assert idx.display_name
        extra = idx.get_extra_info()
        assert isinstance(extra, dict) and len(extra) > 0

        reloaded = h5.load_from_index(idx)
        assert isinstance(reloaded, dt_cls)
        for attr_name in dt_cls.declarative_attrs:
            orig_val = getattr(dt, attr_name)
            load_val = getattr(reloaded, attr_name)
            if isinstance(orig_val, np.ndarray):
                assert load_val.dtype == orig_val.dtype
                assert load_val.shape == orig_val.shape
                np.testing.assert_array_equal(load_val, orig_val)
            else:
                assert load_val == orig_val

        h5_path = h5.path_for_stored_index(idx)
        rebuilt_idx = idx_cls()
        with h5_cls(h5_path) as hf:
            rebuilt_idx.fill_from_h5(hf)
        assert rebuilt_idx.gid == idx.gid
        assert rebuilt_idx.param_names == idx.param_names
        assert rebuilt_idx.get_extra_info() == idx.get_extra_info()

    def test_empty_optional_arrays_and_dtype_preservation(self, tmp_path):
        post_empty = _make_posterior(empty_val_loss=True)
        post_path = os.path.join(str(tmp_path), "posterior_empty.h5")
        with AmortizedPosteriorH5(post_path) as hf:
            hf.store(post_empty)
        loaded_post = AmortizedPosterior()
        with AmortizedPosteriorH5(post_path) as hf:
            hf.load_into(loaded_post)
        assert loaded_post.tvbn_blob.dtype == np.uint8
        assert loaded_post.loss_history.dtype == np.float64
        assert loaded_post.val_loss_history.shape == (0,)
        assert loaded_post.val_loss_history.dtype == np.float64

        res_empty = _make_result(empty_optional=True)
        res_idx = h5.store_complete(res_empty, self.op.id, self.op.project.name)
        res_idx.fk_from_operation = self.op.id
        res_idx = dao.store_entity(res_idx)
        assert res_idx.has_active_subspace is False

        loaded_res = h5.load_from_index(res_idx)
        assert loaded_res.active_eigenvalues.shape == (0,)
        assert loaded_res.active_eigenvectors.shape == (0, 0)
        assert loaded_res.x_obs.shape == (0,)
        assert loaded_res.active_eigenvalues.dtype == np.float64

        res_from_h5 = PosteriorResultIndex()
        with PosteriorResultH5(h5.path_for_stored_index(res_idx)) as hf:
            res_from_h5.fill_from_h5(hf)
        assert res_from_h5.has_active_subspace is False
        assert res_from_h5.n_samples == 25

    def test_save_and_from_file_delegate_to_neocom_h5(self, tmp_path):
        bank = _make_bank(large_meta=True)
        out_path = os.path.join(str(tmp_path), "delegated_bank.h5")
        saved = bank.save(out_path)
        assert saved == out_path

        with h5py.File(out_path, "r") as hf:
            written_by = hf.attrs["TVB_written_by"]
            if isinstance(written_by, bytes):
                written_by = written_by.decode("utf-8")
            assert written_by.endswith("SimulationBankH5")
            assert "_attr_json_feature_config" in hf

        loaded = SimulationBank.from_file(out_path)
        assert isinstance(loaded, SimulationBank)
        assert loaded.theta.dtype == np.float32
        assert loaded.features.dtype == np.float32
        assert loaded.valid_mask.dtype == np.bool_
        np.testing.assert_array_equal(loaded.theta, bank.theta)
        np.testing.assert_array_equal(loaded.valid_mask, bank.valid_mask)
        assert json.loads(json.dumps(loaded.feature_config)) == bank.feature_config

    def test_overflow_safe_json_overwrite_cycles_and_missing_optional_index_load(self, tmp_path):
        h5_path = str(tmp_path / "overwrite_cycle.h5")
        big1 = {"payload": "a" * 60000}
        small = {"payload": "ok"}
        big2 = {"payload": "b" * 80000}

        with SimulationBankH5(h5_path) as hf:
            hf.feature_config.store(big1)
        with h5py.File(h5_path, "r") as raw:
            assert "_attr_json_feature_config" in raw

        with SimulationBankH5(h5_path) as hf:
            assert hf.feature_config.load() == big1
            hf.feature_config.store(small)
        with h5py.File(h5_path, "r") as raw:
            assert "_attr_json_feature_config" not in raw

        with SimulationBankH5(h5_path) as hf:
            assert hf.feature_config.load() == small
            hf.feature_config.store(big2)
        with SimulationBankH5(h5_path) as hf:
            assert hf.feature_config.load() == big2

        # fill_from_h5 tolerates missing optional datasets without crashing
        res_path = str(tmp_path / "empty_res_attrs.h5")
        with PosteriorResultH5(res_path) as hf:
            hf.gid.store(uuid.uuid4())
            hf.param_names.store(["g"])
            hf.samples.store(np.ones((5, 1), dtype=np.float64))
        idx = PosteriorResultIndex()
        with PosteriorResultH5(res_path) as hf:
            idx.fill_from_h5(hf)
        assert idx.has_active_subspace is False
        assert idx.n_samples == 5
