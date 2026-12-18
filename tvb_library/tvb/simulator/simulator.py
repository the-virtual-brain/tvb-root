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
This is the main module of the simulator. It defines the Simulator class which
brings together all the structural and dynamic components necessary to define a
simulation and the method for running the simulation.

.. moduleauthor:: Stuart A. Knock <Stuart@tvb.invalid>
.. moduleauthor:: Marmaduke Woodman <marmaduke.woodman@univ-amu.fr>
.. moduleauthor:: Paula Sanz Leon <Paula@tvb.invalid>

"""

import math
import time
from collections.abc import Sequence

import numpy

from tvb.basic.neotraits.api import HasTraits, Attr, NArray, List, Float
from tvb.basic.profile import TvbProfile
from tvb.datatypes import cortex, connectivity, patterns
from tvb.simulator import models, integrators, monitors, coupling
from tvb.simulator.models.base import Model

from .backend import ReferenceBackend
from .common import psutil
from .history import SparseHistory


if not hasattr(Model, "to_pyrates"):
    def _model_to_pyrates(self, *, n_nodes=1, dt=0.1, initial_conditions=None, name=None, path=None):
        """Export this neural mass model to PyRates YAML/Python templates."""
        from tvb.simulator.backend.numpy_ref.pyrates import to_pyrates as _to_pyrates

        return _to_pyrates(
            self,
            n_nodes=n_nodes,
            dt=dt,
            initial_conditions=initial_conditions,
            name=name,
            path=path,
        )

    Model.to_pyrates = _model_to_pyrates


# TODO with refactor, this becomes more of a builder, since iterator will account for
# most of the runtime associated with a simulation.
class Simulator(HasTraits):
    """A Simulator assembles components required to perform simulations."""

    connectivity = Attr(
        field_type=connectivity.Connectivity,
        label="Long-range connectivity",
        default=None,
        required=True,
        doc="""A tvb.datatypes.Connectivity object which contains the
         structural long-range connectivity data (i.e., white-matter tracts). In
         combination with the ``Long-range coupling function`` it defines the inter-regional
         connections. These couplings undergo a time delay via signal propagation
         with a propagation speed of ``Conduction Speed``""")

    conduction_speed = Float(
        label="Conduction Speed",
        default=3.0,
        required=False,
        doc="""Conduction speed for ``Long-range connectivity`` (mm/ms)""")

    coupling = Attr(
        field_type=coupling.Coupling,
        label="Long-range coupling function",
        default=coupling.Linear,
        required=True,
        doc="""The coupling function is applied to the activity propagated
        between regions by the ``Long-range connectivity`` before it enters the local
        dynamic equations of the Model. Its primary purpose is to 'rescale' the
        incoming activity to a level appropriate to Model.""")

    surface: cortex.Cortex = Attr(
        field_type=cortex.Cortex,
        label="Cortical surface",
        default=None,
        required=False,
        doc="""By default, a Cortex object which represents the
        cortical surface defined by points in the 3D physical space and their
        neighborhood relationship. In the current TVB version, when setting up a
        surface-based simulation, the option to configure the spatial spread of
        the ``Local Connectivity`` is available.""")

    stimulus = Attr(
        field_type=patterns.SpatioTemporalPattern,
        label="Spatiotemporal stimulus",
        default=None,
        required=False,
        doc="""A ``Spatiotemporal stimulus`` can be defined at the region or surface level.
        It's composed of spatial and temporal components. For region defined stimuli
        the spatial component is just the strength with which the temporal
        component is applied to each region. For surface defined stimuli,  a
        (spatial) function, with finite-support, is used to define the strength
        of the stimuli on the surface centred around one or more focal points.
        In the current version of TVB, stimuli are applied to the first state
        variable of the ``Local dynamic model``.""")

    model: Model = Attr(
        field_type=models.Model,
        label="Local dynamic model",
        default=models.Generic2dOscillator,
        required=True,
        doc="""A tvb.simulator.Model object which describe the local dynamic
        equations, their parameters, and, to some extent, where connectivity
        (local and long-range) enters and which state-variables the Monitors
        monitor. By default the 'Generic2dOscillator' model is used. Read the
        Scientific documentation to learn more about this model.""")

    integrator = Attr(
        field_type=integrators.Integrator,
        label="Integration scheme",
        default=integrators.HeunDeterministic,
        required=True,
        doc="""A tvb.simulator.Integrator object which is
            an integration scheme with supporting attributes such as
            integration step size and noise specification for stochastic
            methods. It is used to compute the time courses of the model state
            variables.""")

    initial_conditions = NArray(
        label="Initial Conditions",
        required=False,
        doc="""Initial conditions from which the simulation will begin. By
        default, random initial conditions are provided. Needs to be the same shape
        as simulator 'history', ie, initial history function which defines the 
        minimal initial state of the network with time delays before time t=0. 
        If the number of time points in the provided array is insufficient the 
        array will be padded with random values based on the 'state_variables_range'
        attribute.""")

    monitors = List(
        of=monitors.Monitor,
        label="Monitor(s)",
        default=(monitors.TemporalAverage(),),
        doc="""A tvb.simulator.Monitor or a list of tvb.simulator.Monitor
        objects that 'know' how to record relevant data from the simulation. Two
        main types exist: 1) simple, spatial and temporal, reductions (subsets
        or averages); 2) physiological measurements, such as EEG, MEG and fMRI.
        By default the Model's specified variables_of_interest are returned,
        temporally down-sampled from the raw integration rate to a sample rate of
        1024Hz.""")

    simulation_length = Float(
        label="Simulation Length (ms, s, m, h)",
        default=1000.0,  # ie 1 second
        required=True,
        doc="""The length of a simulation (default in milliseconds).""")

    backend = Attr(
        field_type=str,
        label="Execution backend",
        default="auto",
        required=False,
        doc="""Execution backend for Simulator: ``"auto"`` (default; uses C++ IR
        when supported, otherwise falls back to Python and records diagnostics),
        ``"cpp"`` (strict C++ IR execution; raises NotImplementedError if
        unsupported), or ``"python"`` (NumPy float64 reference opt-out).
        C++ IR execution integrates internal state in ``float32`` with
        ``float64`` precision islands (HRF BOLD, projection accumulators and
        references, RNG/OU noise state, and timestamps); monitor output arrays
        are returned as ``float64`` under ``scientific_profile="classic_compat"``
        (matching classic Python TVB) and ``float32`` under
        ``scientific_profile="unified_v2"``.""",
    )

    scientific_profile = Attr(
        field_type=str,
        label="Scientific profile",
        default="classic_compat",
        required=False,
        doc="""Scientific profile for C++ IR execution: ``"classic_compat"``
        (classic TVB semantics on ``float32`` internal state with ``float64``
        precision islands and ``float64`` monitor output arrays) or
        ``"unified_v2"`` (migrated complete-window monitor semantics on
        ``float32`` internal state with ``float64`` precision islands and
        ``float32`` monitor output arrays).""",
    )

    coupling_schedule = Attr(
        field_type=str,
        label="Coupling stage schedule",
        default="once_per_step",
        required=False,
        doc="""Long-range coupling evaluation schedule: ``"once_per_step"``
        (classic TVB schedule) or ``"per_stage"`` (re-evaluate delayed coupling
        per integrator stage; supported with Heun/Euler/Identity in C++ IR).""",
    )

    rng_mode = Attr(
        field_type=str,
        label="Stochastic RNG mode",
        default="numpy",
        required=False,
        doc="""Random number generator mode for stochastic C++ IR execution:
        ``"numpy"`` (C++ NumPyMT19937 parity) or ``"philox"`` (counter-based
        Philox4x32).""",
    )

    _ref_backend = ReferenceBackend()
    last_run_diagnostics = None

    history = None  # type: SparseHistory

    @property
    def good_history_shape(self):
        """Returns expected history shape."""
        n_reg = self.connectivity.number_of_regions
        shape = self.connectivity.horizon, len(self.model.state_variables), n_reg, self.model.number_of_modes
        return shape

    calls = 0
    current_step = 0
    number_of_nodes = None
    _memory_requirement_guess = None
    _memory_requirement_census = None
    _storage_requirement = None
    _runtime = None

    integrate_next_step = None

    # methods consist of
    # 1) generic configure
    # 2) component specific configure
    # 3) loop preparation
    # 4) loop step
    # 5) estimations

    @property
    def is_surface_simulation(self):
        if self.surface:
            return True
        return False

    def configure_integration_for_model(self):
        self.integrator.configure_boundaries(self.model)
        if self.model.has_nonint_vars:
            self.integrate_next_step = self.integrator.integrate_with_update
            self.integrator. \
                reconfigure_boundaries_and_clamping_for_integration_state_variables(self.model)
        else:
            self.integrate_next_step = self.integrator.integrate

    def _reject_balloon_windkessel(self):
        requested = self.monitors
        if not isinstance(requested, Sequence):
            requested = (requested,)
        if any(isinstance(monitor, monitors.BalloonWindkessel) for monitor in requested):
            raise NotImplementedError(
                "BalloonWindkessel requires the explicit C++ backend "
                "(as a global monitor or local Recorder); classic Simulator execution is not supported"
            )

    def preconfigure(self):
        """Configure just the basic fields, so that memory can be estimated."""
        self._reject_balloon_windkessel()
        self.connectivity.configure()
        if self.surface:
            self.surface.configure()
        if self.stimulus:
            self.stimulus.configure()
        self.coupling.configure()
        # ------- Keep this order of configurations ----
        self.model.configure()  # 1
        self.integrator.configure()  # 2
        # Configure integrators' next step computation
        # and state variables' boundaries and clamping,
        # based on model attributes  # 3
        self.configure_integration_for_model()
        # ----------------------------------------------
        # monitors needs to be a list or tuple, even if there is only one...
        if not isinstance(self.monitors, (list, tuple)):
            self.monitors = [self.monitors]
        # Configure monitors
        for monitor in self.monitors:
            monitor.configure()
        self._set_number_of_nodes()
        self._guesstimate_memory_requirement()

    def _set_number_of_nodes(self):
        # "Nodes" refers to either regions or vertices + non-cortical regions.
        if self.surface is None:
            self.number_of_nodes = self.connectivity.number_of_regions
            self.log.info('Region simulation with %d ROI nodes', self.number_of_nodes)
        else:
            self.number_of_nodes = len(self.surface.region_mapping)
            self.log.info('Surface simulation with %d total nodes (vertices + non-cortical)', self.number_of_nodes)

    def configure(self, full_configure=True):
        """Configure simulator and its components.

        The first step of configuration is to run the configure methods of all
        the Simulator's components, ie its traited attributes.

        Configuration of a Simulator primarily consists of calculating the
        attributes, etc, which depend on the combinations of the Simulator's
        traited attributes (keyword args).

        Converts delays from physical time units into integration steps
        and updates attributes that depend on combinations of the 6 inputs.

        Returns
        -------
        sim: Simulator
            The configured Simulator instance.

        """
        if full_configure:
            # When run from GUI, preconfigure is run separately, and we want to avoid running that part twice
            self.preconfigure()
        self.model._spatialize_model_parameters(sim=self)
        # Configure spatial component of any stimuli
        self._configure_stimuli()
        # Set delays, provided in physical units, in integration steps.
        self.connectivity.set_idelays(self.integrator.dt)
        # Reshape integrator.noise.nsig, if necessary.
        if isinstance(self.integrator, integrators.IntegratorStochastic):
            self._configure_integrator_noise()
        # create history
        # TODO refactor history impl to backend
        self._configure_history()
        # Configure Monitors to work with selected Model, etc...
        self._configure_monitors()
        # Estimate of memory usage.
        self._census_memory_requirement()
        # Allow user to chain configure to another call or assignment.
        return self

    def _prepare_local_coupling(self):
        if self.surface is None:
            return 0.0
        return self.surface.prepare_local_coupling(self.number_of_nodes)

    def _loop_compute_node_coupling(self, step):
        """Compute delayed node coupling values."""
        coupling = self.coupling(step, self.history)
        if self.surface is not None:
            coupling = coupling[:, self.surface.region_mapping]
        return coupling

    def _prepare_stimulus(self):
        if self.stimulus is None:
            stimulus = 0.0
        else:
            # TODO time grid wrong for continuations
            time = numpy.r_[0.0: self.simulation_length: self.integrator.dt]
            self.stimulus.configure_time(time.reshape((1, -1)))
            stimulus = numpy.zeros((self.model.nvar, self.number_of_nodes, 1))
            self.log.debug("stimulus shape is: %s", stimulus.shape)
        return stimulus

    def _loop_update_stimulus(self, step, stimulus):
        """Update stimulus values for current time step."""
        if self.stimulus is not None:
            # TODO stim_step != current step
            base_step = getattr(self, "_loop_start_step", None)
            stim_step = step - (base_step if base_step is not None else (self.current_step + 1))
            stim_vals = self.stimulus(stim_step).reshape((1, -1, 1))
            if (
                self.surface is not None
                and isinstance(self.stimulus, patterns.StimuliSurface)
                and stim_vals.shape[1] == self.surface.number_of_vertices
                and stim_vals.shape[1] < self.number_of_nodes
            ):
                stimulus[self.model.stvar, : stim_vals.shape[1], :] = stim_vals
                stimulus[self.model.stvar, stim_vals.shape[1] :, :] = 0.0
            else:
                stimulus[self.model.stvar, :, :] = stim_vals

    def _loop_update_history(self, step, state):
        """Update history."""
        if self.surface is not None and state.shape[1] > self.connectivity.number_of_regions:
            state = self._ref_backend.surface_state_to_rois(self.surface.region_mapping, self.connectivity.number_of_regions, state)
        self.history.update(step, state)

    def _loop_monitor_output(self, step, state, node_coupling):
        observed = self.model.observe(state)
        output = [monitor.record(step,
                                 node_coupling if isinstance(monitor, monitors.AfferentCoupling) else observed)
                  for monitor in self.monitors]
        if any(outputi is not None for outputi in output):
            return output

    def _resolve_cpp_execution(self, *, random_state=None, simulation_length=None, n_steps=None):
        """Validate execution options and decide whether to dispatch to C++ IR.

        Returns ``(use_cpp: bool, diagnostics: dict)``.
        """
        backend = self.backend
        if backend not in ("python", "cpp", "auto"):
            raise ValueError(
                "Unsupported Simulator.backend %r; expected 'python', 'cpp', or 'auto'"
                % (backend,)
            )

        profile = self.scientific_profile
        if profile not in ("classic_compat", "unified_v2"):
            raise ValueError(
                "Unsupported Simulator.scientific_profile %r; "
                "expected 'classic_compat' or 'unified_v2'" % (profile,)
            )

        schedule = self.coupling_schedule
        if schedule not in ("once_per_step", "per_stage"):
            raise ValueError(
                "Unsupported Simulator.coupling_schedule %r; "
                "expected 'once_per_step' or 'per_stage'" % (schedule,)
            )

        rng_mode = self.rng_mode
        if rng_mode not in ("numpy", "philox"):
            raise ValueError(
                "Unsupported Simulator.rng_mode %r; expected 'numpy' or 'philox'"
                % (rng_mode,)
            )

        is_stochastic = isinstance(self.integrator, integrators.IntegratorStochastic)
        if not is_stochastic:
            rng_label = "none"
        elif rng_mode == "numpy":
            rng_label = "numpy_mt19937"
        else:
            rng_label = "philox4x32"

        raw_mons = self.monitors
        if raw_mons is None:
            mons_seq = ()
        elif isinstance(raw_mons, Sequence):
            mons_seq = raw_mons
        else:
            mons_seq = (raw_mons,)
        n_obsnoise_mons = sum(
            1 for mon in mons_seq if getattr(mon, "obsnoise", None) is not None
        )
        obs_rng_label_cpp = "numpy_mt19937" if rng_mode == "numpy" else "philox4x32"
        obs_modes_py = ["numpy_mt19937"] * n_obsnoise_mons
        obs_modes_cpp = [obs_rng_label_cpp] * n_obsnoise_mons

        non_classic_opts = (
            profile != "classic_compat"
            or schedule != "once_per_step"
            or rng_mode != "numpy"
        )

        if backend == "python":
            if non_classic_opts:
                raise NotImplementedError(
                    "Non-classic options (scientific_profile=%r, coupling_schedule=%r, "
                    "rng_mode=%r) require backend='cpp' or backend='auto'; the Python "
                    "reference backend only implements classic_compat/once_per_step/numpy"
                    % (profile, schedule, rng_mode)
                )
            return False, {
                "requested_backend": "python",
                "executor": "python",
                "scientific_profile": "classic_compat",
                "coupling_schedule": "once_per_step",
                "state_precision": "float64",
                "rng": rng_label,
                "obsnoise_rng_modes": obs_modes_py,
                "cpp_executor_supported": None,
                "isa": None,
                "fallback_reason": None,
                "unsupported_reasons": [],
            }

        if random_state is not None and is_stochastic and rng_mode == "philox":
            raise ValueError(
                "Classic Simulator with rng_mode='philox' does not accept a NumPy "
                "MT19937 random_state; configure noise.noise_seed instead"
            )

        try:
            from tvb.simulator.backend.cpp import _cpp
            from tvb.simulator.backend.cpp.ir_adapters import (
                check_classic_cpp_support,
            )
        except Exception as exc:
            reason = (
                "C++ extension is not available"
                if isinstance(exc, ImportError)
                else f"C++ extension failed to load ({type(exc).__name__}: {exc})"
            )
            if backend == "cpp":
                raise NotImplementedError(
                    "C++ extension is not available for Simulator(backend='cpp')"
                ) from exc
            if non_classic_opts:
                raise NotImplementedError(
                    "C++ extension is not available and Python fallback cannot "
                    "execute non-classic options (scientific_profile=%r, "
                    "coupling_schedule=%r, rng_mode=%r)"
                    % (profile, schedule, rng_mode)
                ) from exc
            if rng_mode == "numpy":
                self._validate_random_state(random_state)
            return False, {
                "requested_backend": "auto",
                "executor": "python",
                "scientific_profile": "classic_compat",
                "coupling_schedule": "once_per_step",
                "state_precision": "float64",
                "rng": "numpy_mt19937" if is_stochastic else "none",
                "obsnoise_rng_modes": obs_modes_py,
                "cpp_executor_supported": False,
                "isa": None,
                "fallback_reason": reason,
                "unsupported_reasons": [reason],
            }

        sup_fn = getattr(_cpp, "cpp_executor_supported", None)
        cpp_exec_supported = bool(sup_fn()) if callable(sup_fn) else True

        supported, reasons = check_classic_cpp_support(
            self,
            profile=profile,
            coupling_schedule=schedule,
            rng_mode=rng_mode,
        )
        if not cpp_exec_supported and supported:
            supported = False
            reasons = [
                "C++ IR executor is not supported on this CPU (requires SSE4.2 or higher)"
            ]

        # R4-M5: Validate incoming random_state tuple before advancing any step.
        if supported and random_state is not None and is_stochastic and rng_mode == "numpy":
            if isinstance(random_state, tuple) and len(random_state) == 5:
                try:
                    r_algo, r_key, r_pos, r_hg, r_cg = random_state
                    if (
                        r_algo != "MT19937"
                        or len(r_key) != 624
                        or int(r_pos) < 0
                        or int(r_pos) > 624
                        or int(r_hg) not in (0, 1)
                        or (int(r_hg) == 1 and not math.isfinite(float(r_cg)))
                    ):
                        supported = False
                        reasons.append("Unsupported random_state MT19937 tuple for C++ backend")
                except Exception:
                    supported = False
                    reasons.append("Invalid random_state tuple for C++ backend")
            else:
                supported = False
                reasons.append("Unsupported random_state type for C++ backend")

        if (supported or backend == "auto") and rng_mode == "numpy":
            self._validate_random_state(random_state)

        # R4-B1 / stimulus parity: when n_steps exceeds Python's simulation_length
        # stimulus grid, defer to Python (which raises IndexError on out-of-range step).
        if supported and self.stimulus is not None and n_steps is not None:
            try:
                eff_sim_len = (
                    float(simulation_length)
                    if simulation_length is not None
                    else float(self.simulation_length)
                )
                n_steps_i = int(n_steps)
                if n_steps_i > 0 and self.integrator.dt > 0:
                    py_stim_len = len(numpy.r_[0.0 : eff_sim_len : self.integrator.dt])
                    if n_steps_i > py_stim_len:
                        supported = False
                        reasons.append(
                            "n_steps (%d) exceeds stimulus grid length (%d) for simulation_length=%s"
                            % (n_steps_i, py_stim_len, eff_sim_len)
                        )
            except Exception:
                pass

        if supported:
            isa_fn = getattr(_cpp, "active_isa", None)
            isa = str(isa_fn()) if callable(isa_fn) else None
            return True, {
                "requested_backend": backend,
                "executor": "cpp",
                "scientific_profile": profile,
                "coupling_schedule": schedule,
                "state_precision": "float32",
                "rng": rng_label,
                "obsnoise_rng_modes": obs_modes_cpp,
                "cpp_executor_supported": cpp_exec_supported,
                "isa": isa,
                "fallback_reason": None,
                "unsupported_reasons": [],
            }

        reason_msg = "; ".join(reasons)
        if backend == "cpp":
            raise NotImplementedError(
                "Classic Simulator cannot run with backend='cpp': " + reason_msg
            )
        if non_classic_opts:
            raise NotImplementedError(
                "Classic Simulator cannot run with C++ backend (%s) and Python "
                "fallback cannot execute non-classic options (scientific_profile=%r, "
                "coupling_schedule=%r, rng_mode=%r)"
                % (reason_msg, profile, schedule, rng_mode)
            )
        return False, {
            "requested_backend": "auto",
            "executor": "python",
            "scientific_profile": "classic_compat",
            "coupling_schedule": "once_per_step",
            "state_precision": "float64",
            "rng": "numpy_mt19937" if is_stochastic else "none",
            "obsnoise_rng_modes": obs_modes_py,
            "cpp_executor_supported": cpp_exec_supported,
            "isa": None,
            "fallback_reason": reason_msg,
            "unsupported_reasons": list(reasons),
        }

    def _acquire_run_epoch(self):
        """Increment and return the monotonic simulator execution ownership token."""
        epoch = int(getattr(self, "_cpp_run_epoch", 0)) + 1
        self._cpp_run_epoch = epoch
        return epoch

    def _validate_random_state(self, random_state):
        """Validate MT19937 random_state without mutating simulator state or epoch."""
        if random_state is None or not isinstance(
            self.integrator, integrators.IntegratorStochastic
        ):
            return
        if (
            type(self.integrator).set_random_state
            is integrators.IntegratorStochastic.set_random_state
            and "set_random_state" not in vars(self.integrator)
        ):
            noise_obj = getattr(self.integrator, "noise", None)
            rs = (
                getattr(noise_obj, "random_stream", None)
                if noise_obj is not None
                else None
            )
            if type(rs) is numpy.random.RandomState and "set_state" not in (
                getattr(rs, "__dict__", None) or ()
            ):
                numpy.random.RandomState().set_state(random_state)

    def _begin_run_epoch(self, simulation_length, eff_sim_len, random_state):
        """Acquire run ownership and apply RNG/metadata atomically on error."""
        self._validate_random_state(random_state)
        prev_epoch = int(getattr(self, "_cpp_run_epoch", 0))
        prev_calls = self.calls
        prev_sim_len = self.simulation_length
        # R5-B2: Acquire run ownership AFTER input validation and BEFORE any
        # state/RNG mutation; enforce ownership symmetrically across both executors.
        run_epoch = self._acquire_run_epoch()
        self.calls += 1
        if simulation_length is not None:
            self.simulation_length = eff_sim_len
        try:
            self._guesstimate_runtime()
            self._calculate_storage_requirement()
            # TODO a provided random_state should be used for history init
            if random_state is not None:
                self.integrator.set_random_state(random_state)
        except Exception:
            if int(getattr(self, "_cpp_run_epoch", 0)) == run_epoch:
                self._cpp_run_epoch = prev_epoch
            self.calls = prev_calls
            self.simulation_length = prev_sim_len
            raise
        return run_epoch

    def _log_backend_execution(self, *, is_cpp):
        """Log execution backend diagnostics once execution actually begins."""
        backend = getattr(self, "backend", "python")
        diag = getattr(self, "last_run_diagnostics", None)
        if diag is None:
            return
        if is_cpp:
            if backend in ("auto", "cpp"):
                self.log.info(
                    "Executing Simulator on %s backend (state_precision=%s, profile=%s, isa=%s)",
                    diag["executor"],
                    diag["state_precision"],
                    diag["scientific_profile"],
                    diag.get("isa"),
                )
        elif backend == "auto":
            self.log.info(
                "Executing Simulator on %s backend (state_precision=%s, fallback_reason=%s)",
                diag["executor"],
                diag["state_precision"],
                diag.get("fallback_reason"),
            )

    def _iter_python(self, simulation_length=None, random_state=None, n_steps=None):
        eff_sim_len = (
            float(simulation_length)
            if simulation_length is not None
            else float(self.simulation_length)
        )
        if n_steps is None:
            resolved_steps = int(math.ceil(eff_sim_len / self.integrator.dt))
        else:
            if not numpy.issubdtype(type(n_steps), numpy.integer):
                raise TypeError("Incorrect type for n_steps: %s, expected integer" % type(n_steps))
            resolved_steps = int(n_steps)
        if resolved_steps < 0:
            raise ValueError("n_steps must be >= 0, got %d" % resolved_steps)

        run_epoch = self._begin_run_epoch(simulation_length, eff_sim_len, random_state)
        local_coupling = self._prepare_local_coupling()
        stimulus = self._prepare_stimulus()
        state = self.current_state
        start_step = self.current_step + 1
        node_coupling = self._loop_compute_node_coupling(start_step)
        n_steps = resolved_steps
        if n_steps > 0:
            self._log_backend_execution(is_cpp=False)

        self._loop_start_step = start_step
        try:
            for step in range(start_step, start_step + n_steps):
                if int(getattr(self, "_cpp_run_epoch", 0)) != run_epoch:
                    raise RuntimeError(
                        "Classic simulator iterator was superseded by a newer run "
                        "on the same Simulator instance."
                    )
                self._loop_update_stimulus(step, stimulus)
                state = self.integrate_next_step(state, self.model, node_coupling, local_coupling, stimulus)
                self._loop_update_history(step, state)
                node_coupling = self._loop_compute_node_coupling(step + 1)
                output = self._loop_monitor_output(step, state, node_coupling)
                self.current_state = state
                self.current_step = step
                if output is not None:
                    yield output
                    if int(getattr(self, "_cpp_run_epoch", 0)) != run_epoch:
                        raise RuntimeError(
                            "Classic simulator iterator was superseded by a newer run "
                            "on the same Simulator instance."
                        )
                    state = self.current_state
        finally:
            if int(getattr(self, "_cpp_run_epoch", 0)) == run_epoch:
                self._loop_start_step = None

    def _iter_cpp(self, simulation_length=None, random_state=None, n_steps=None):
        from tvb.simulator.backend.cpp.ir_adapters import (
            stream_classic_simulator,
        )

        if n_steps is not None and not numpy.issubdtype(type(n_steps), numpy.integer):
            raise TypeError("Incorrect type for n_steps: %s, expected integer" % type(n_steps))
        eff_sim_len = (
            float(simulation_length)
            if simulation_length is not None
            else float(self.simulation_length)
        )
        resolved_steps = (
            int(n_steps)
            if n_steps is not None
            else int(math.ceil(eff_sim_len / self.integrator.dt))
        )
        if resolved_steps < 0:
            raise ValueError("n_steps must be >= 0, got %d" % resolved_steps)

        # R5-B2: Acquire run ownership AFTER input validation and BEFORE
        # set_random_state or zero-step early return.
        run_epoch = self._begin_run_epoch(simulation_length, eff_sim_len, random_state)

        if resolved_steps == 0:
            if self.stimulus is not None:
                self._prepare_stimulus()
            return

        self._log_backend_execution(is_cpp=True)

        yield from stream_classic_simulator(
            self,
            simulation_length=simulation_length,
            n_steps=n_steps,
            profile=self.scientific_profile,
            coupling_schedule=self.coupling_schedule,
            rng_mode=self.rng_mode,
            _run_epoch=run_epoch,
        )

    def __call__(self, simulation_length=None, random_state=None, n_steps=None):
        """
        Return an iterator which steps through simulation time, generating monitor outputs.

        See the run method for a convenient way to collect all output in one call.

        :param simulation_length: Length of the simulation to perform in ms.
        :param random_state:  State of NumPy RNG to use for stochastic integration.
        :param n_steps: Length of the simulation to perform in integration steps. Overrides simulation_length.
        :return: Iterator over monitor outputs.
        """
        self._reject_balloon_windkessel()
        if n_steps is not None:
            if not numpy.issubdtype(type(n_steps), numpy.integer):
                raise TypeError("Incorrect type for n_steps: %s, expected integer" % type(n_steps))
            if int(n_steps) < 0:
                raise ValueError("n_steps must be >= 0, got %d" % int(n_steps))
        use_cpp, diag = self._resolve_cpp_execution(
            random_state=random_state,
            simulation_length=simulation_length,
            n_steps=n_steps,
        )
        self.last_run_diagnostics = diag
        if use_cpp:
            return self._iter_cpp(
                simulation_length=simulation_length,
                random_state=random_state,
                n_steps=n_steps,
            )
        return self._iter_python(
            simulation_length=simulation_length,
            random_state=random_state,
            n_steps=n_steps,
        )

    def _configure_history(self, initial_conditions=None):
        "Initialize history instance; cf. from_simulator for more information."
        self.history = SparseHistory.from_simulator(self, initial_conditions)

    def _configure_integrator_noise(self):
        """
        This enables having noise to be state variable specific and/or to enter
        only via specific brain structures, for example it we only want to
        consider noise as an external input entering the brain via appropriate
        thalamic nuclei.

        Support 3 possible shapes:
            1) number_of_nodes;

            2) number_of_state_variables or number_of_integrated_state_variables; and

            3) (number_of_state_variables or number_of_integrated_state_variables, number_of_nodes).

        """
        # Noise has to have a shape corresponding to only the integrated state variables
        # and the actual simulated nodes (regions for region sims, vertices+subcorticals for surface sims).
        n_nodes = self.number_of_nodes
        if n_nodes is None:
            n_nodes = (
                len(self.surface.region_mapping)
                if self.surface is not None
                else self.connectivity.number_of_regions
            )
        good_nsig_shape = (int(self.model.nintvar), int(n_nodes), int(self.model.number_of_modes))
        if self.integrator.noise.ntau > 0.0:
            self.integrator.noise.configure_coloured(self.integrator.dt, good_nsig_shape)
        else:
            self.integrator.noise.configure_white(self.integrator.dt, good_nsig_shape)

        if self.surface is not None:
            if self.integrator.noise.nsig.size == self.connectivity.number_of_regions:
                self.integrator.noise.nsig = self.integrator.noise.nsig[self.surface.region_mapping]
            elif self.integrator.noise.nsig.size == self.model.nvar * self.connectivity.number_of_regions:
                self.integrator.noise.nsig = \
                    self.integrator.noise.nsig[self.model.state_variable_mask][:, self.surface.region_mapping]
            elif self.integrator.noise.nsig.size == self.model.nintvar * self.connectivity.number_of_regions:
                self.integrator.noise.nsig = self.integrator.noise.nsig[:, self.surface.region_mapping]

        nsig = self.integrator.noise.nsig
        self.log.debug("Given noise shape is %s", nsig.shape)
        if nsig.shape in (good_nsig_shape, (1,)):
            return
        elif nsig.shape == (self.model.nvar,):
            nsig = nsig[self.model.state_variable_mask].reshape((self.model.nintvar, 1, 1))
        elif nsig.shape == (self.model.nintvar,):
            nsig = nsig.reshape((self.model.nintvar, 1, 1))
        elif nsig.shape == (self.number_of_nodes,):
            nsig = nsig.reshape((1, self.number_of_nodes, 1))
        elif nsig.shape == (self.model.nvar, self.number_of_nodes):
            nsig = nsig[self.model.state_variable_mask].reshape((self.model.nintvar, self.number_of_nodes, 1))
        elif nsig.shape == (self.model.nintvar, self.number_of_nodes):
            nsig = nsig.reshape((self.model.nintvar, self.number_of_nodes, 1))
        else:
            msg = "Bad Simulator.integrator.noise.nsig shape: %s"
            self.log.error(msg % str(nsig.shape))

        self.log.debug("Corrected noise shape is %s", nsig.shape)
        self.integrator.noise.nsig = nsig

    def _configure_monitors(self):
        """ Configure the requested Monitors for this Simulator """
        self._reject_balloon_windkessel()
        # Coerce to list if required
        if not isinstance(self.monitors, (list, tuple)):
            self.monitors = [self.monitors]
        # Configure monitors and reset any stale C++ IR continuation sidecars
        for monitor in self.monitors:
            for attr in (
                "_cpp_window_state",
                "_cpp_proj_state",
                "_cpp_philox_step",
                "_cpp_philox_meta",
            ):
                if attr in vars(monitor):
                    delattr(monitor, attr)
            monitor.config_for_sim(self)

    def _configure_stimuli(self):
        """ Configure the defined Stimuli for this Simulator """
        if self.stimulus is not None:
            if self.surface:
                # NOTE the region mapping of the stimuli should also include the subcortical areas
                self.stimulus.configure_space(region_mapping=self.surface.region_mapping)
            else:
                self.stimulus.configure_space()

    # used by simulator adaptor
    def memory_requirement(self):
        """
        Return an estimated of the memory requirements (Bytes) for this
        simulator's current configuration.
        """
        self._guesstimate_memory_requirement()
        return self._memory_requirement_guess

    # appears to be unused
    def runtime(self, simulation_length):
        """
        Return an estimated run time (seconds) for the simulator's current
        configuration and a specified simulation length.

        """
        self.simulation_length = simulation_length
        self._guesstimate_runtime()
        return self._runtime

    # used by simulator adaptor
    def storage_requirement(self):
        """
        Return an estimated storage requirement (Bytes) for the simulator's
        current configuration and a specified simulation length.

        """
        self._calculate_storage_requirement()
        return self._storage_requirement

    def _guesstimate_memory_requirement(self):
        """
        guesstimate the memory required for this simulator.

        Guesstimate is based on the shape of the dominant arrays, and as such
        can operate before configuration.

        NOTE: Assumes returned/yeilded data is in some sense "taken care of" in
            the world outside the simulator, and so doesn't consider it, making
            the simulator's history, and surface if present, the dominant
            memory pigs...

        """
        if self.surface:
            number_of_nodes = self.surface.number_of_vertices
        else:
            number_of_nodes = self.connectivity.number_of_regions

        number_of_regions = self.connectivity.number_of_regions

        magic_number = 2.42  # Current guesstimate is low by about a factor of 2, seems safer to over estimate...
        bits_64 = 8.0  # Bytes
        bits_32 = 4.0  # Bytes
        # NOTE: The speed hack for getting the first element of hist shape should
        #      partially resolves calling of this method with a non-configured
        #     connectivity, there remains the less common issue if no tract_lengths...
        hist_shape = (self.connectivity.tract_lengths.max() / (self.conduction_speed or
                                                               self.connectivity.speed or 3.0) / self.integrator.dt,
                      self.model.nvar, number_of_nodes,
                      self.model.number_of_modes)
        self.log.debug("Estimated history shape is %r", hist_shape)

        memreq = numpy.prod(hist_shape) * bits_64
        if self.surface:
            memreq += self.surface.number_of_triangles * 3 * bits_32 * 2  # normals
            memreq += self.surface.number_of_vertices * 3 * bits_64 * 2  # normals
            memreq += number_of_nodes * number_of_regions * bits_64 * 4  # region_mapping, region_average, region_sum
            # ???memreq += self.surface.local_connectivity.matrix.nnz * 8

        if not hasattr(self.monitors, '__len__'):
            self.monitors = [self.monitors]

        for monitor in self.monitors:
            if not isinstance(monitor, monitors.Bold):
                stock_shape = (monitor.period / self.integrator.dt,
                               len(self.model.variables_of_interest),
                               number_of_nodes,
                               self.model.number_of_modes)
                memreq += numpy.prod(stock_shape) * bits_64
                if hasattr(monitor, "sensors"):
                    try:
                        memreq += number_of_nodes * monitor.sensors.number_of_sensors * bits_64  # projection_matrix
                    except AttributeError:
                        self.log.debug("No sensors specified, guessing memory based on default EEG.")
                        memreq += number_of_nodes * 62.0 * bits_64

            else:
                stock_shape = (monitor.hrf_length * monitor._stock_sample_rate,
                               len(self.model.variables_of_interest),
                               number_of_nodes,
                               self.model.number_of_modes)
                interim_stock_shape = (1.0 / (2.0 ** -2 * self.integrator.dt),
                                       len(self.model.variables_of_interest),
                                       number_of_nodes,
                                       self.model.number_of_modes)
                memreq += numpy.prod(stock_shape) * bits_64
                memreq += numpy.prod(interim_stock_shape) * bits_64

        if psutil and memreq > psutil.virtual_memory().total:
            self.log.warning("There may be insufficient memory for this simulation.")

        self._memory_requirement_guess = magic_number * memreq
        msg = "Memory requirement estimate: simulation will need about %.1f MB"
        self.log.info(msg, self._memory_requirement_guess / 2 ** 20)

    def _census_memory_requirement(self):
        """
        Guesstimate the memory required for this simulator.

        Guesstimate is based on a census of the dominant arrays after the
        simulator has been configured.

        NOTE: Assumes returned/yeilded data is in some sense "taken care of" in
            the world outside the simulator, and so doesn't consider it, making
            the simulator's history, and surface if present, the dominant
            memory pigs...

        """
        magic_number = 2.42  # Current guesstimate is low by about a factor of 2, seems safer to over estimate...
        memreq = self.history.nbytes
        try:
            memreq += self.surface.triangles.nbytes * 2
            memreq += self.surface.vertices.nbytes * 2
            memreq += self.surface.region_mapping.nbytes * self.number_of_nodes * 8. * 4  # region_average, region_sum
            memreq += self.surface.local_connectivity.matrix.nnz * 8
        except AttributeError:
            pass

        for monitor in self.monitors:
            memreq += monitor._stock.nbytes
            if isinstance(monitor, monitors.Bold):
                memreq += monitor._interim_stock.nbytes

        if psutil and memreq > psutil.virtual_memory().total:
            self.log.warning("Memory estimate exceeds total available RAM.")

        self._memory_requirement_census = magic_number * memreq
        # import pdb; pdb.set_trace()
        msg = "Memory requirement census: simulation will need about %.1f MB"
        self.log.info(msg % (self._memory_requirement_census / 1048576.0))

    def _guesstimate_runtime(self):
        """
        Estimate the runtime for this simulator.

        Spread in parallel executions of larger arrays means this will be an over-estimation,
        or rather a single threaded estimation...
        Different choice of integrators and monitors has an additional effect,
        on the magic number though relatively minor

        """
        magic_number = 6.57e-06  # seconds
        self._runtime = (magic_number * self.number_of_nodes * self.model.nvar * self.model.number_of_modes *
                         self.simulation_length / self.integrator.dt)
        msg = "Simulation runtime should be about %0.3f seconds"
        self.log.info(msg, self._runtime)

    def _calculate_storage_requirement(self):
        """
        Calculate the storage requirement for the simulator, configured with
        models, monitors, etc being run for a particular simulation length.
        While this is only approximate, it is far more reliable/accurate than
        the memory and runtime guesstimates.
        """
        self.log.info("Calculating storage requirement for ...")
        strgreq = 0
        for monitor in self.monitors:
            # Avoid division by zero for monitor not yet configured
            # (in framework this is executed, when only preconfigure has been called):
            current_period = monitor.period or self.integrator.dt
            strgreq += (TvbProfile.current.MAGIC_NUMBER * self.simulation_length *
                        self.number_of_nodes * self.model.nvar *
                        self.model.number_of_modes / current_period)
        self.log.info("Calculated storage requirement for simulation: %d " % int(strgreq))
        self._storage_requirement = int(strgreq)

    def run(self, **kwds):
        """Convenience method to call the simulator with **kwds and collect output data."""
        self._reject_balloon_windkessel()
        has_custom_call = (
            type(self).__call__ is not Simulator.__call__
            or "__call__" in vars(self)
        )
        use_cpp, diag = self._resolve_cpp_execution(
            random_state=kwds.get("random_state", None),
            simulation_length=kwds.get("simulation_length", None),
            n_steps=kwds.get("n_steps", None),
        )
        if use_cpp and not has_custom_call:
            from tvb.simulator.backend.cpp.ir_adapters import (
                run_classic_simulator,
            )

            allowed = {"simulation_length", "random_state", "n_steps"}
            unknown = set(kwds) - allowed
            if unknown:
                bad = sorted(unknown)[0]
                raise TypeError(
                    "Simulator.run() got an unexpected keyword argument %r" % (bad,)
                )

            simulation_length = kwds.get("simulation_length", None)
            random_state = kwds.get("random_state", None)
            n_steps = kwds.get("n_steps", None)
            if n_steps is not None and not numpy.issubdtype(type(n_steps), numpy.integer):
                raise TypeError("Incorrect type for n_steps: %s, expected integer" % type(n_steps))
            eff_sim_len = (
                float(simulation_length)
                if simulation_length is not None
                else float(self.simulation_length)
            )
            resolved_steps = (
                int(n_steps)
                if n_steps is not None
                else int(math.ceil(eff_sim_len / self.integrator.dt))
            )
            if resolved_steps < 0:
                raise ValueError("n_steps must be >= 0, got %d" % resolved_steps)

            self._begin_run_epoch(simulation_length, eff_sim_len, random_state)
            self.last_run_diagnostics = diag

            if resolved_steps == 0:
                if self.stimulus is not None:
                    self._prepare_stimulus()
                out_dtype = (
                    numpy.float64
                    if self.scientific_profile == "classic_compat"
                    else numpy.float32
                )
                return [
                    (
                        numpy.array([], dtype=numpy.float64),
                        numpy.array([], dtype=out_dtype),
                    )
                    for _ in self.monitors
                ]

            self._log_backend_execution(is_cpp=True)

            wall_time_start = time.time()
            outputs = run_classic_simulator(
                self,
                simulation_length=simulation_length,
                n_steps=n_steps,
                profile=self.scientific_profile,
                coupling_schedule=self.coupling_schedule,
                rng_mode=self.rng_mode,
            )
            elapsed_wall_time = time.time() - wall_time_start
            if self.simulation_length > 0.0:
                self.log.info("%.3f s elapsed, %.3fx real time", elapsed_wall_time,
                              elapsed_wall_time * 1e3 / self.simulation_length)
            else:
                self.log.info("%.3f s elapsed", elapsed_wall_time)
            return outputs

        ts, xs = [], []
        for _ in self.monitors:
            ts.append([])
            xs.append([])
        wall_time_start = time.time()
        for data in self(**kwds):
            for tl, xl, t_x in zip(ts, xs, data):
                if t_x is not None:
                    t, x = t_x
                    tl.append(t)
                    xl.append(x)
        elapsed_wall_time = time.time() - wall_time_start
        if self.simulation_length > 0.0:
            self.log.info("%.3f s elapsed, %.3fx real time", elapsed_wall_time,
                          elapsed_wall_time * 1e3 / self.simulation_length)
        else:
            self.log.info("%.3f s elapsed", elapsed_wall_time)
        for i in range(len(ts)):
            ts[i] = numpy.array(ts[i])
            xs[i] = numpy.array(xs[i])
        return list(zip(ts, xs))

    def to_numpy(self, initial_conditions=None, **kwargs):
        """Emit a standalone pure-NumPy reference script for this simulator."""
        from tvb.simulator.backend import numpy_ref

        return numpy_ref.emit(self, initial_conditions=initial_conditions, **kwargs)

    def to_matlab(self, initial_conditions=None, **kwargs):
        """Emit a standalone pure-MATLAB/Octave reference function for this simulator."""
        from tvb.simulator.backend import matlab_ref

        return matlab_ref.emit(self, initial_conditions=initial_conditions, **kwargs)

    def compare_cpp(self, initial_conditions=None, **kwargs):
        """Run the standalone NumPy reference against C++ and return a :class:`ParityReport`."""
        from tvb.simulator.backend import numpy_ref

        return numpy_ref.compare_cpp(self, initial_conditions=initial_conditions, **kwargs)

    def to_pyrates(self, *, initial_conditions=None, name=None, path=None, simulation_length=None):
        """Export this simulator to PyRates YAML/Python templates."""
        from tvb.simulator.backend.numpy_ref.pyrates import to_pyrates

        return to_pyrates(
            self,
            initial_conditions=initial_conditions,
            name=name,
            path=path,
            simulation_length=simulation_length,
        )

    def _tvb_visual_block_(self):
        """Return a declarative VisualBlock diagram for rich Jupyter display."""
        from tvb.basic.repr_html import VisualBlock, format_value, peek_trait

        is_configured = (
            getattr(self, "current_state", None) is not None
            and self.history is not None
        )
        status = ("ready", "Configured") if is_configured else ("unready", "Unconfigured")

        sim_len = peek_trait(self, "simulation_length", 1000.0)
        cond_speed = peek_trait(self, "conduction_speed", 3.0)
        backend = peek_trait(self, "backend", "auto")
        sci_profile = peek_trait(self, "scientific_profile", "classic_compat")
        cpl_sched = peek_trait(self, "coupling_schedule", "once_per_step")
        rng_mode = peek_trait(self, "rng_mode", "numpy")

        details = {
            "simulation_length": f"{format_value(sim_len)} ms",
            "conduction_speed": f"{format_value(cond_speed)} mm/ms",
            "backend": backend,
            "scientific_profile": sci_profile,
            "coupling_schedule": cpl_sched,
            "rng_mode": rng_mode,
        }
        if self.number_of_nodes is not None:
            details["number_of_nodes"] = self.number_of_nodes

        subtitle_parts = []
        if self.number_of_nodes is not None:
            subtitle_parts.append(f"{self.number_of_nodes} nodes")
        subtitle_parts.append(f"{format_value(sim_len)} ms")
        subtitle_parts.append(f"backend={backend}")

        comp_items = []
        comp_names = []
        for role, attr in (
            ("Model", "model"),
            ("Connectivity", "connectivity"),
            ("Coupling", "coupling"),
            ("Integrator", "integrator"),
            ("Surface", "surface"),
            ("Stimulus", "stimulus"),
        ):
            val = peek_trait(self, attr)
            if val is not None:
                comp_items.append(val)
                comp_names.append(role)

        serial_children = []
        if comp_items:
            serial_children.append(
                VisualBlock(
                    "parallel",
                    comp_items,
                    names=comp_names,
                    dash_wrapped=False,
                )
            )

        raw_monitors = peek_trait(self, "monitors")
        if raw_monitors is None:
            mon_list = []
        elif isinstance(raw_monitors, (list, tuple)):
            mon_list = [m for m in raw_monitors if m is not None]
        else:
            mon_list = [raw_monitors]

        if mon_list:
            serial_children.append(
                VisualBlock(
                    "parallel",
                    mon_list,
                    title="Monitors",
                    status="neutral",
                    dash_wrapped=True,
                )
            )

        return VisualBlock(
            "serial",
            serial_children,
            title="Simulator",
            subtitles=", ".join(subtitle_parts),
            details=details,
            status=status,
            dash_wrapped=True,
        )
