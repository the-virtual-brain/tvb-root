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
import os

from tvb.adapters.simulator.mosaic_simulator_adapter import MosaicSimulatorAdapter
from tvb.adapters.simulator.simulator_adapter import SimulatorAdapter
from tvb.basic.logger.builder import get_logger
from tvb.basic.neotraits.api import HasTraits
from tvb.core.entities import load
from tvb.core.entities.file.simulator.view_model import MosaicSimulatorAdapterModel, SimulatorAdapterModel
from tvb.core.neocom import h5 as neocom_h5
from tvb.core.neocom.h5 import DirLoader
from tvb.core.neotraits.h5 import H5File
from tvb.core.neotraits.view_model import DataTypeGidAttr
from tvb.core.services.exceptions import ProjectServiceException
from tvb.core.services.algorithm_service import AlgorithmService
from tvb.core.services.project_service import ProjectService
from tvb.core.services.simulator_service import SimulatorService
from tvb.interfaces.rest.commons.exceptions import (
    BaseRestException,
    InvalidIdentifierException,
    InvalidInputException,
    ServiceException,
)
from tvb.simulator.simulator import Simulator


class SimulationFacade:
    def __init__(self):
        self.logger = get_logger(self.__class__.__module__)
        self.simulator_service = SimulatorService()
        self.project_service = ProjectService()

    def _resolve_simulator_archive(self, zip_directory):
        dir_loader = DirLoader(zip_directory, None)
        for vm_cls, adapter_cls in (
            (Simulator, SimulatorAdapter),
            (MosaicSimulatorAdapterModel, MosaicSimulatorAdapter),
        ):
            try:
                simulator_h5_name = dir_loader.find_file_for_has_traits_type(vm_cls)
                return os.path.join(zip_directory, simulator_h5_name), adapter_cls
            except IOError:
                continue

        for fname in sorted(os.listdir(zip_directory)):
            if not fname.endswith('.h5'):
                continue
            fpath = os.path.join(zip_directory, fname)
            try:
                vm_type = H5File.determine_type(fpath)
            except Exception:
                continue
            if issubclass(vm_type, SimulatorAdapterModel):
                return fpath, SimulatorAdapter
            if issubclass(vm_type, MosaicSimulatorAdapterModel):
                return fpath, MosaicSimulatorAdapter

        raise InvalidInputException('No Simulator h5 file found in the archive')

    @classmethod
    def _validate_vm_datatype_references(cls, vm_obj, project_id, project_gid, _seen=None):
        if vm_obj is None:
            return
        if _seen is None:
            _seen = set()
        if isinstance(vm_obj, (list, tuple)):
            for item in vm_obj:
                cls._validate_vm_datatype_references(item, project_id, project_gid, _seen)
            return
        if not isinstance(vm_obj, HasTraits):
            return
        obj_id = id(vm_obj)
        if obj_id in _seen:
            return
        _seen.add(obj_id)

        vm_cls = type(vm_obj)
        for attr_name in vm_cls.declarative_attrs:
            attr_def = getattr(vm_cls, attr_name, None)
            val = getattr(vm_obj, attr_name, None)
            if isinstance(attr_def, DataTypeGidAttr):
                if attr_name in ('gid', 'parent_burst', 'operation_group_gid') or val is None:
                    continue
                if load.load_entity_in_project(val, project_id) is None:
                    raise InvalidInputException(
                        "Referenced datatype '{}' ({}) is not accessible in project '{}'.".format(
                            val, attr_name, project_gid
                        )
                    )
            elif isinstance(val, (HasTraits, list, tuple)):
                cls._validate_vm_datatype_references(val, project_id, project_gid, _seen)

    def launch_simulation(self, current_user_id, zip_directory, project_gid):
        try:
            project = self.project_service.find_project_lazy_by_gid(project_gid)
        except ProjectServiceException:
            raise InvalidIdentifierException()

        simulator_file, adapter_cls = self._resolve_simulator_archive(zip_directory)

        try:
            simulator_vm = neocom_h5.load_view_model_from_file(simulator_file)
        except Exception as excep:
            raise InvalidInputException("Invalid simulator archive ViewModel: {}".format(excep))
        self._validate_vm_datatype_references(simulator_vm, project.id, project_gid)

        simulator_algorithm = AlgorithmService().get_algorithm_by_module_and_class(
            adapter_cls.__module__,
            adapter_cls.__name__,
        )
        if simulator_algorithm is None:
            raise InvalidIdentifierException(
                "Simulation algorithm {}.{} is not registered.".format(
                    adapter_cls.__module__, adapter_cls.__name__
                )
            )

        try:
            simulation = self.simulator_service.prepare_simulation_on_server(
                user_id=current_user_id,
                project=project,
                algorithm=simulator_algorithm,
                zip_folder_path=zip_directory,
                simulator_file=simulator_file,
            )
            return simulation.gid
        except BaseRestException:
            raise
        except Exception as excep:
            self.logger.error(excep, exc_info=True)
            raise ServiceException(str(excep))
