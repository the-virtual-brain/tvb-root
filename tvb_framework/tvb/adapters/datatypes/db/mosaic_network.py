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
DB index model for :class:`tvb.simulator.mosaic.network.NetworkSet`.
"""

import json

from sqlalchemy import Boolean, Column, ForeignKey, Integer, String
from sqlalchemy.orm import relationship

from tvb.adapters.datatypes.db.connectivity import ConnectivityIndex
from tvb.core.entities.model.model_datatype import DataType
from tvb.simulator.integrators import IntegratorStochastic
from tvb.simulator.mosaic.network import NetworkSet


class MosaicNetworkIndex(DataType):
    id = Column(Integer, ForeignKey(DataType.id), primary_key=True)

    fk_connectivity_gid = Column(String(32), ForeignKey(ConnectivityIndex.gid), nullable=True)
    connectivity = relationship(
        ConnectivityIndex,
        foreign_keys=fk_connectivity_gid,
        primaryjoin=ConnectivityIndex.gid == fk_connectivity_gid,
        cascade='none',
    )

    number_of_subnets = Column(Integer, nullable=False, default=0)
    number_of_nodes = Column(Integer, nullable=False, default=0)
    number_of_inter_projections = Column(Integer, nullable=False, default=0)
    subnet_names = Column(String)
    has_stochastic = Column(Boolean, default=False)

    def fill_from_has_traits(self, datatype):
        # type: (NetworkSet) -> None
        super(MosaicNetworkIndex, self).fill_from_has_traits(datatype)
        subnets = list(datatype.subnets or [])
        inter_projs = list(datatype.projections or [])
        self.number_of_subnets = len(subnets)
        self.number_of_nodes = sum(int(sn.nnodes) for sn in subnets)
        self.number_of_inter_projections = len(inter_projs)
        self.subnet_names = json.dumps([sn.name for sn in subnets])
        self.has_stochastic = any(isinstance(sn.scheme, IntegratorStochastic) for sn in subnets)
        conn = getattr(datatype, 'connectivity', None)
        self.fk_connectivity_gid = conn.gid.hex if conn is not None else None

    def fill_from_h5(self, h5_file):
        super(MosaicNetworkIndex, self).fill_from_h5(h5_file)
        self.number_of_subnets = int(h5_file.number_of_subnets.load())
        self.number_of_nodes = int(h5_file.number_of_nodes.load())
        self.number_of_inter_projections = int(h5_file.number_of_inter_projections.load())
        self.subnet_names = json.dumps(h5_file.subnet_names.load())
        self.has_stochastic = bool(h5_file.has_stochastic.load())
        conn_gid = h5_file.connectivity.load()
        self.fk_connectivity_gid = conn_gid.hex if conn_gid is not None else None

    def get_extra_info(self):
        return {
            'Subnetworks': str(self.number_of_subnets),
            'Nodes': str(self.number_of_nodes),
            'Inter-projections': str(self.number_of_inter_projections),
            'Subnet names': self.subnet_names or '[]',
            'Stochastic': str(bool(self.has_stochastic)),
        }

    @property
    def display_name(self):
        return "MosaicNetwork [{} subnets, {} nodes]".format(self.number_of_subnets, self.number_of_nodes)
