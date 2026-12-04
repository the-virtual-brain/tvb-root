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
H5 persistence format for :class:`tvb.simulator.mosaic.network.NetworkSet`.
"""

import enum
import importlib
import inspect

import numpy as np
import scipy.sparse as sp

from tvb.basic.neotraits.api import Attr, EnumAttr, Final, List, NArray, TVBEnum
from tvb.core.neotraits.h5 import H5File, OverflowSafeJson, Reference, Scalar
from tvb.datatypes.connectivity import Connectivity
from tvb.datatypes.equations import Equation
from tvb.datatypes.patterns import StimuliRegion
from tvb.simulator.integrators import IntegratorStochastic
from tvb.simulator.mosaic.inter_projection import InterProjection
from tvb.simulator.mosaic.intra_projection import IntraProjection
from tvb.simulator.mosaic.local_projection import LocalConnectivityProjection
from tvb.simulator.mosaic.network import NetworkSet
from tvb.simulator.mosaic.stimulus import Stim
from tvb.simulator.mosaic.subnetwork import Subnetwork


def _to_json_safe(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return [_to_json_safe(item) for item in value.tolist()]
    if isinstance(value, enum.Enum):
        return _to_json_safe(value.value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]
    return str(value)


def _import_class(module_name, class_name):
    mod = importlib.import_module(module_name)
    return getattr(mod, class_name)


def _serialize_hastraits_params(obj):
    params = {}
    cls = type(obj)
    for attr_name in cls.declarative_attrs:
        attr_def = getattr(cls, attr_name, None)
        if attr_def is None or attr_name in ('gid', 'title') or isinstance(attr_def, Final):
            continue
        val = getattr(obj, attr_name, None)
        if isinstance(val, Equation):
            params[attr_name] = {'__equation__': _serialize_equation(val)}
        else:
            params[attr_name] = _to_json_safe(val)
    return params


def _apply_hastraits_params(inst, params_dict):
    cls = type(inst)
    for key, val in params_dict.items():
        if key not in cls.declarative_attrs:
            continue
        attr_def = getattr(cls, key, None)
        if attr_def is None or isinstance(attr_def, Final):
            continue
        if isinstance(val, dict) and '__equation__' in val:
            setattr(inst, key, _deserialize_equation(val['__equation__']))
            continue
        if val is None:
            if not attr_def.required:
                setattr(inst, key, None)
            continue
        if isinstance(attr_def, NArray):
            target_dtype = getattr(attr_def, 'dtype', np.float64)
            setattr(inst, key, np.asarray(val, dtype=target_dtype))
        elif isinstance(attr_def, EnumAttr) or (
            inspect.isclass(getattr(attr_def, 'field_type', None))
            and issubclass(attr_def.field_type, (TVBEnum, enum.Enum))
        ):
            enum_cls = attr_def.field_type
            try:
                setattr(inst, key, enum_cls(val))
            except ValueError:
                setattr(inst, key, val)
        elif isinstance(attr_def, List) and isinstance(val, (list, tuple)):
            setattr(inst, key, list(val))
        else:
            setattr(inst, key, val)
    return inst


def _serialize_cfun(cfun):
    if cfun is None:
        return None
    return {
        'module': cfun.__class__.__module__,
        'class': cfun.__class__.__name__,
        'params': _serialize_hastraits_params(cfun),
    }


def _deserialize_cfun(cfun_spec):
    if not cfun_spec:
        return None
    cls = _import_class(cfun_spec['module'], cfun_spec['class'])
    inst = cls()
    return _apply_hastraits_params(inst, cfun_spec.get('params', {}))


def _serialize_equation(eq):
    if eq is None:
        return None
    return {
        'module': eq.__class__.__module__,
        'class': eq.__class__.__name__,
        'equation': getattr(eq, 'equation', None),
        'parameters': _to_json_safe(getattr(eq, 'parameters', {}) or {}),
    }


def _deserialize_equation(eq_spec):
    if not eq_spec:
        return None
    cls = _import_class(eq_spec['module'], eq_spec['class'])
    kwargs = {}
    eq_attr = getattr(cls, 'equation', None)
    if eq_spec.get('equation') is not None and not isinstance(eq_attr, Final):
        kwargs['equation'] = eq_spec['equation']
    if eq_spec.get('parameters') is not None:
        kwargs['parameters'] = dict(eq_spec['parameters'])
    return cls(**kwargs)


def _connectivity_attr():
    attr = Attr(Connectivity, required=False)
    attr.field_name = 'connectivity'
    return attr


class MosaicNetworkH5(H5File):
    """
    H5 serializer/deserializer for :class:`tvb.simulator.mosaic.network.NetworkSet`.
    """

    def __init__(self, path):
        super(MosaicNetworkH5, self).__init__(path)
        self.number_of_subnets = Scalar(Attr(int, required=False, default=0), self, name='number_of_subnets')
        self.number_of_nodes = Scalar(Attr(int, required=False, default=0), self, name='number_of_nodes')
        self.number_of_inter_projections = Scalar(
            Attr(int, required=False, default=0), self, name='number_of_inter_projections'
        )
        self.subnet_names = OverflowSafeJson(Attr(list, required=False, default=list), self, name='subnet_names')
        self.has_stochastic = Scalar(Attr(bool, required=False, default=False), self, name='has_stochastic')
        self.connectivity = Reference(_connectivity_attr(), self, name='connectivity')
        self.network_spec = OverflowSafeJson(Attr(dict, required=False, default=dict), self, name='network_spec')

    def get_network_spec(self):
        return self.network_spec.load()

    def _store_csr(self, mtx, where):
        # Preserve explicit CSR structure (including structural zeros needed by BaseProjection)
        csr = mtx if isinstance(mtx, sp.csr_matrix) else sp.csr_matrix(mtx)
        self.storage_manager.store_data(np.asarray(csr.data), 'data', where=where)
        self.storage_manager.store_data(np.asarray(csr.indices), 'indices', where=where)
        self.storage_manager.store_data(np.asarray(csr.indptr), 'indptr', where=where)
        self.storage_manager.store_data(np.asarray(csr.shape, dtype=np.int64), 'shape', where=where)
        return str(csr.dtype)

    def _load_csr(self, where, dtype_str=None):
        data = self.storage_manager.get_data('data', where=where)
        indices = self.storage_manager.get_data('indices', where=where)
        indptr = self.storage_manager.get_data('indptr', where=where)
        shape = tuple(int(x) for x in self.storage_manager.get_data('shape', where=where))
        dtype = np.dtype(dtype_str) if dtype_str else data.dtype
        return sp.csr_matrix((data, indices, indptr), shape=shape, dtype=dtype)

    def _store_projection_arrays(self, proj, proj_where):
        weights_dtype = self._store_csr(proj.weights, proj_where + 'weights/')
        lengths_dtype = None
        if proj.lengths is not None:
            lengths_dtype = self._store_csr(proj.lengths, proj_where + 'lengths/')
        has_idelays = proj.idelays is not None
        if has_idelays:
            self.storage_manager.store_data(np.asarray(proj.idelays, dtype=np.int64), 'idelays', where=proj_where)
        return {
            'source_cvar': [int(x) for x in proj.source_cvar] if proj.source_cvar is not None else None,
            'target_cvar': [int(x) for x in proj.target_cvar] if proj.target_cvar is not None else None,
            'scale': float(proj.scale),
            'target_scales': _to_json_safe(proj.target_scales) if proj.target_scales is not None else None,
            'cv': float(proj.cv) if proj.cv is not None else None,
            'dt': float(proj.dt) if proj.dt is not None else None,
            'max_delay': int(proj.max_delay) if proj.max_delay is not None else 2,
            'cfun': _serialize_cfun(proj.cfun),
            'weights_dtype': weights_dtype,
            'lengths_dtype': lengths_dtype,
            'has_lengths': proj.lengths is not None,
            'has_idelays': has_idelays,
        }

    def _load_projection_fields(self, proj, p_spec, proj_where):
        if p_spec.get('source_cvar') is not None:
            proj.source_cvar = np.asarray(p_spec['source_cvar'], dtype=np.int_)
        if p_spec.get('target_cvar') is not None:
            proj.target_cvar = np.asarray(p_spec['target_cvar'], dtype=np.int_)
        proj.scale = float(p_spec.get('scale', 1.0))
        if p_spec.get('target_scales') is not None:
            proj.target_scales = np.asarray(p_spec['target_scales'], dtype=np.float64)
        if p_spec.get('cv') is not None:
            proj.cv = float(p_spec['cv'])
        if p_spec.get('dt') is not None:
            proj.dt = float(p_spec['dt'])
        if p_spec.get('max_delay') is not None:
            proj.max_delay = int(p_spec['max_delay'])
        if p_spec.get('cfun') is not None:
            proj.cfun = _deserialize_cfun(p_spec['cfun'])
        proj.weights = self._load_csr(proj_where + 'weights/', dtype_str=p_spec.get('weights_dtype'))
        if p_spec.get('has_lengths'):
            proj.lengths = self._load_csr(proj_where + 'lengths/', dtype_str=p_spec.get('lengths_dtype'))
        if p_spec.get('has_idelays'):
            proj.idelays = self.storage_manager.get_data('idelays', where=proj_where).astype(np.int_)
        return proj

    @staticmethod
    def _serialize_scheme(scheme):
        scheme_spec = {
            'module': scheme.__class__.__module__,
            'class': scheme.__class__.__name__,
            'dt': float(scheme.dt),
            'noise': None,
        }
        if isinstance(scheme, IntegratorStochastic) and getattr(scheme, 'noise', None) is not None:
            noise = scheme.noise
            rs = getattr(noise, 'random_stream', None)
            scheme_spec['noise'] = {
                'module': noise.__class__.__module__,
                'class': noise.__class__.__name__,
                'nsig': _to_json_safe(noise.nsig),
                'ntau': float(getattr(noise, 'ntau', 0.0) or 0.0),
                'init_seed': _to_json_safe(getattr(rs, 'init_seed', None)),
            }
        return scheme_spec

    @staticmethod
    def _deserialize_scheme(scheme_spec):
        scheme_cls = _import_class(scheme_spec['module'], scheme_spec['class'])
        kwargs = {'dt': float(scheme_spec['dt'])}
        noise_spec = scheme_spec.get('noise')
        if noise_spec is not None:
            noise_cls = _import_class(noise_spec['module'], noise_spec['class'])
            noise_kwargs = {
                'nsig': np.asarray(noise_spec['nsig'], dtype=np.float64),
                'ntau': float(noise_spec.get('ntau', 0.0) or 0.0),
            }
            if noise_spec.get('init_seed') is not None:
                from tvb.simulator.noise import RandomStream
                noise_kwargs['random_stream'] = RandomStream(init_seed=noise_spec['init_seed'])
            kwargs['noise'] = noise_cls(**noise_kwargs)
        return scheme_cls(**kwargs)

    def store(self, datatype, scalars_only=False, store_references=True):
        # type: (NetworkSet, bool, bool) -> None
        super(MosaicNetworkH5, self).store(datatype, scalars_only=scalars_only, store_references=False)

        subnets = list(datatype.subnets or [])
        inter_projs = list(datatype.projections or [])
        subnet_names = [sn.name for sn in subnets]
        total_nodes = sum(int(sn.nnodes) for sn in subnets)
        stochastic = any(isinstance(sn.scheme, IntegratorStochastic) for sn in subnets)

        self.number_of_subnets.store(len(subnets))
        self.number_of_nodes.store(total_nodes)
        self.number_of_inter_projections.store(len(inter_projs))
        self.subnet_names.store(subnet_names)
        self.has_stochastic.store(bool(stochastic))

        if store_references:
            conn = getattr(datatype, 'connectivity', None)
            if conn is not None:
                self.connectivity.store(conn)

        subnet_index_by_id = {id(sn): idx for idx, sn in enumerate(subnets)}
        subnet_specs = []
        for idx, sn in enumerate(subnets):
            where = '/subnets/s_{}/'.format(idx)
            has_node_indices = sn.node_indices is not None
            has_surface_rm = getattr(sn, 'surface_region_mapping', None) is not None
            local_conn = getattr(sn, 'local_connectivity', None)
            local_conn_spec = None
            if not scalars_only:
                if has_node_indices:
                    self.storage_manager.store_data(
                        np.asarray(sn.node_indices, dtype=np.int64), 'node_indices', where=where
                    )
                if has_surface_rm:
                    self.storage_manager.store_data(
                        np.asarray(sn.surface_region_mapping, dtype=np.int64),
                        'surface_region_mapping',
                        where=where,
                    )
                if local_conn is not None and getattr(local_conn, 'matrix', None) is not None:
                    lc_where = where + 'local_connectivity/'
                    lc_mat_dtype = self._store_csr(local_conn.matrix, lc_where + 'matrix/')
                    lc_has_strength = getattr(local_conn, 'coupling_strength', None) is not None
                    if lc_has_strength:
                        self.storage_manager.store_data(
                            np.asarray(local_conn.coupling_strength, dtype=np.float64),
                            'coupling_strength',
                            where=lc_where,
                        )
                    lc_has_rm = getattr(local_conn, 'region_mapping', None) is not None
                    if lc_has_rm:
                        self.storage_manager.store_data(
                            np.asarray(local_conn.region_mapping, dtype=np.int64),
                            'region_mapping',
                            where=lc_where,
                        )
                    local_conn_spec = {
                        'matrix_dtype': lc_mat_dtype,
                        'has_coupling_strength': lc_has_strength,
                        'has_region_mapping': lc_has_rm,
                        'n_vertices': int(getattr(local_conn, 'n_vertices', 0) or 0),
                        'n_rois': int(getattr(local_conn, 'n_rois', 0) or 0),
                    }

            intra_specs = []
            for k, proj in enumerate(sn.projections or []):
                proj_where = where if k == 0 else where + 'intra_{}/'.format(k)
                if scalars_only:
                    p_spec = {'cfun': _serialize_cfun(proj.cfun), 'scale': float(proj.scale)}
                else:
                    p_spec = self._store_projection_arrays(proj, proj_where)
                p_spec['where_suffix'] = '' if k == 0 else 'intra_{}/'.format(k)
                intra_specs.append(p_spec)

            stim_specs = []
            for m, stim in enumerate(sn.stimuli or []):
                stim_where = where + 'stim_{}/'.format(m)
                has_stim_weights = getattr(stim, 'weights', None) is not None
                stim_weights_dtype = None
                pat = getattr(stim, 'stimulus', None)
                pat_weight = getattr(pat, 'weight', None) if pat is not None else None
                has_pat_weight = pat_weight is not None
                if not scalars_only:
                    if has_stim_weights:
                        stim_weights_dtype = self._store_csr(stim.weights, stim_where + 'weights/')
                    if has_pat_weight:
                        self.storage_manager.store_data(
                            np.asarray(pat_weight, dtype=np.float64), 'weight', where=stim_where
                        )
                stim_specs.append({
                    'target_cvar': [int(x) for x in stim.target_cvar] if stim.target_cvar is not None else None,
                    'projection_scale': float(getattr(stim, 'projection_scale', 1.0)),
                    'dt': float(stim.dt) if getattr(stim, 'dt', None) is not None else None,
                    'has_weights': has_stim_weights,
                    'weights_dtype': stim_weights_dtype,
                    'stimulus': {
                        'module': pat.__class__.__module__,
                        'class': pat.__class__.__name__,
                        'has_weight': has_pat_weight,
                        'spatial': _serialize_equation(getattr(pat, 'spatial', None)),
                        'temporal': _serialize_equation(getattr(pat, 'temporal', None)),
                    } if pat is not None else None,
                })

            mon_specs = []
            for rec in sn.monitors or []:
                mon = rec.monitor
                mon_specs.append({
                    'module': mon.__class__.__module__,
                    'class': mon.__class__.__name__,
                    'params': _serialize_hastraits_params(mon),
                })

            subnet_specs.append({
                'name': sn.name,
                'nnodes': int(sn.nnodes),
                'has_node_indices': has_node_indices,
                'has_surface_region_mapping': has_surface_rm,
                'local_connectivity': local_conn_spec,
                'n_rois': int(getattr(sn, 'n_rois', 0) or 0),
                'n_vertices': int(getattr(sn, 'n_vertices', 0) or 0),
                'model': {
                    'module': sn.model.__class__.__module__,
                    'class': sn.model.__class__.__name__,
                    'params': _serialize_hastraits_params(sn.model),
                },
                'scheme': self._serialize_scheme(sn.scheme),
                'intra_projections': intra_specs,
                'stimuli': stim_specs,
                'monitors': mon_specs,
            })

        proj_specs = []
        for j, proj in enumerate(inter_projs):
            proj_where = '/projections/p_{}/'.format(j)
            has_mode_map = getattr(proj, 'mode_map', None) is not None
            if not scalars_only:
                if has_mode_map:
                    self.storage_manager.store_data(
                        np.asarray(proj.mode_map, dtype=np.int64), 'mode_map', where=proj_where
                    )
                if getattr(proj, 'source_cvar', None) is not None:
                    self.storage_manager.store_data(
                        np.asarray(proj.source_cvar, dtype=np.int64), 'source_cvar', where=proj_where
                    )
                if getattr(proj, 'target_cvar', None) is not None:
                    self.storage_manager.store_data(
                        np.asarray(proj.target_cvar, dtype=np.int64), 'target_cvar', where=proj_where
                    )
                p_spec = self._store_projection_arrays(proj, proj_where)
            else:
                p_spec = {'cfun': _serialize_cfun(proj.cfun), 'scale': float(proj.scale)}
            p_spec['source_idx'] = subnet_index_by_id[id(proj.source)]
            p_spec['target_idx'] = subnet_index_by_id[id(proj.target)]
            p_spec['has_mode_map'] = has_mode_map
            proj_specs.append(p_spec)

        self.network_spec.store({
            'subnets': subnet_specs,
            'projections': proj_specs,
        })

    def load_into(self, datatype):
        # type: (NetworkSet) -> None
        super(MosaicNetworkH5, self).load_into(datatype)
        spec = self.network_spec.load()

        subnets = []
        for idx, sn_spec in enumerate(spec.get('subnets', [])):
            where = '/subnets/s_{}/'.format(idx)
            node_indices = None
            if sn_spec.get('has_node_indices'):
                node_indices = self.storage_manager.get_data('node_indices', where=where).astype(np.int64)
            surface_rm = None
            if sn_spec.get('has_surface_region_mapping'):
                surface_rm = self.storage_manager.get_data('surface_region_mapping', where=where).astype(np.int64)

            model_spec = sn_spec['model']
            model_cls = _import_class(model_spec['module'], model_spec['class'])
            model = _apply_hastraits_params(model_cls(), model_spec.get('params', {}))

            scheme = self._deserialize_scheme(sn_spec['scheme'])

            intra_projs = []
            for k, p_spec in enumerate(sn_spec.get('intra_projections', [])):
                suffix = p_spec.get('where_suffix', '' if k == 0 else 'intra_{}/'.format(k))
                proj = IntraProjection()
                self._load_projection_fields(proj, p_spec, where + suffix)
                intra_projs.append(proj)

            sn_kwargs = {
                'name': sn_spec['name'],
                'model': model,
                'scheme': scheme,
                'nnodes': int(sn_spec['nnodes']),
                'projections': intra_projs,
            }
            if node_indices is not None:
                sn_kwargs['node_indices'] = node_indices
            if surface_rm is not None:
                sn_kwargs['surface_region_mapping'] = surface_rm
            if sn_spec.get('n_rois'):
                sn_kwargs['n_rois'] = int(sn_spec['n_rois'])
            if sn_spec.get('n_vertices'):
                sn_kwargs['n_vertices'] = int(sn_spec['n_vertices'])
            lc_spec = sn_spec.get('local_connectivity')
            if lc_spec is not None:
                lc_where = where + 'local_connectivity/'
                lc_kwargs = {
                    'matrix': self._load_csr(lc_where + 'matrix/', dtype_str=lc_spec.get('matrix_dtype')),
                    'n_vertices': int(lc_spec.get('n_vertices', 0) or 0),
                    'n_rois': int(lc_spec.get('n_rois', 0) or 0),
                }
                if lc_spec.get('has_coupling_strength'):
                    lc_kwargs['coupling_strength'] = self.storage_manager.get_data(
                        'coupling_strength', where=lc_where
                    ).astype(np.float64)
                if lc_spec.get('has_region_mapping'):
                    lc_kwargs['region_mapping'] = self.storage_manager.get_data(
                        'region_mapping', where=lc_where
                    ).astype(np.int64)
                sn_kwargs['local_connectivity'] = LocalConnectivityProjection(**lc_kwargs)

            sn = Subnetwork(**sn_kwargs)

            stims = []
            for m, s_spec in enumerate(sn_spec.get('stimuli', [])):
                stim_where = where + 'stim_{}/'.format(m)
                pat = None
                pat_spec = s_spec.get('stimulus')
                if pat_spec is not None:
                    temporal = _deserialize_equation(pat_spec.get('temporal'))
                    spatial = _deserialize_equation(pat_spec.get('spatial'))
                    if pat_spec['class'] == 'StimuliRegion' and pat_spec.get('has_weight'):
                        weight = self.storage_manager.get_data('weight', where=stim_where)
                        pat = StimuliRegion.from_weights(weight=weight, temporal=temporal)
                        if spatial is not None:
                            pat.spatial = spatial
                    else:
                        pat_cls = _import_class(pat_spec['module'], pat_spec['class'])
                        pat = pat_cls(spatial=spatial, temporal=temporal)
                stim_kwargs = {
                    'target': sn,
                    'stimulus': pat,
                    'projection_scale': float(s_spec.get('projection_scale', 1.0)),
                }
                if s_spec.get('target_cvar') is not None:
                    stim_kwargs['target_cvar'] = np.asarray(s_spec['target_cvar'], dtype=np.int_)
                if s_spec.get('has_weights'):
                    stim_kwargs['weights'] = self._load_csr(
                        stim_where + 'weights/', dtype_str=s_spec.get('weights_dtype')
                    )
                if s_spec.get('dt') is not None:
                    stim_kwargs['dt'] = float(s_spec['dt'])
                stims.append(Stim(**stim_kwargs))
            sn.stimuli = stims

            sn.configure()
            for mon_spec in sn_spec.get('monitors', []):
                mon_cls = _import_class(mon_spec['module'], mon_spec['class'])
                if 'params' in mon_spec:
                    mon = _apply_hastraits_params(mon_cls(), mon_spec['params'])
                else:
                    mon_kwargs = {'period': float(mon_spec['period'])}
                    if mon_spec.get('variables_of_interest') is not None:
                        mon_kwargs['variables_of_interest'] = np.asarray(mon_spec['variables_of_interest'], dtype=np.int_)
                    mon = mon_cls(**mon_kwargs)
                sn.add_monitor(mon)

            subnets.append(sn)

        inter_projs = []
        for j, p_spec in enumerate(spec.get('projections', [])):
            proj_where = '/projections/p_{}/'.format(j)
            proj = InterProjection()
            proj.source = subnets[int(p_spec['source_idx'])]
            proj.target = subnets[int(p_spec['target_idx'])]
            if p_spec.get('has_mode_map'):
                proj.mode_map = self.storage_manager.get_data('mode_map', where=proj_where).astype(np.int_)
            self._load_projection_fields(proj, p_spec, proj_where)
            # Prefer explicit dataset copies when present
            if 'source_cvar' in p_spec and p_spec['source_cvar'] is not None:
                proj.source_cvar = self.storage_manager.get_data('source_cvar', where=proj_where).astype(np.int_)
            if 'target_cvar' in p_spec and p_spec['target_cvar'] is not None:
                proj.target_cvar = self.storage_manager.get_data('target_cvar', where=proj_where).astype(np.int_)
            inter_projs.append(proj)

        datatype.subnets = subnets
        datatype.projections = inter_projs
        datatype.configure()
