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
Mosaic model simulation framework for The Virtual Brain.

This module provides a framework for simulating mosaic brain models where different
brain regions can be modeled using different dynamical systems. The framework allows:

1. Definition of subnetworks with their own dynamics (models and integrators)
2. Creation of projections between subnetworks with custom connectivity weights
3. Application of external stimuli to subnetworks with spatiotemporal patterns
4. Simulation of the coupled system with monitoring capabilities

The design emphasizes reusability of subnetworks across different models and
separation of subnetwork dynamics from their connectivity patterns.

Coupling Variable Names
-----------------------
Instead of using integer indices, you can now use descriptive names for state
variables. This makes your code more readable and self-documenting.

Example: Mosaic Simulation with Stimulus
----------------------------------------
>>> import numpy as np
>>> import scipy.sparse as sp
>>> from tvb.simulator.mosaic import (
...     Subnetwork, NetworkSet, InterProjection, Simulator
... )
>>> from tvb.simulator.models import JansenRit, ReducedSetFitzHughNagumo
>>> from tvb.simulator.integrators import HeunDeterministic
>>> from tvb.simulator.monitors import TemporalAverage
>>> from tvb.datatypes import patterns, equations
>>>
>>> # Create subnetworks with different models
>>> cortex = Subnetwork(
...     name='cortex',
...     model=JansenRit(),
...     scheme=HeunDeterministic(dt=0.1),
...     nnodes=76
... )
>>>
>>> thalamus = Subnetwork(
...     name='thalamus',
...     model=ReducedSetFitzHughNagumo(),
...     scheme=HeunDeterministic(dt=0.1),
...     nnodes=76
... )
>>>
>>> # Define projections between subnetworks using named cvars
>>> nets = NetworkSet(
...     subnets=[cortex, thalamus],
...     projections=[
...         InterProjection(
...             source=cortex, target=thalamus,
...             source_cvar='y0',
...             target_cvar='V1',
...             weights=sp.csr_matrix(np.random.randn(76, 76) * 0.1)
...         ),
...     ]
... )
>>>
>>> # Add external stimulus to cortex
>>> stim_weights = np.zeros(76)
>>> stim_weights[0] = 1.0
>>>
>>> temporal = equations.PulseTrain()
>>> temporal.parameters['onset'] = 10.0
>>> temporal.parameters['T'] = 20.0
>>> temporal.parameters['tau'] = 5.0
>>>
>>> stimulus = patterns.StimuliRegion(
...     temporal=temporal,
...     connectivity=connectivity,   # a tvb.datatypes.Connectivity instance
...     weight=stim_weights
... )
>>>
>>> cortex.add_stimulus(
...     stimulus=stimulus,
...     stimulus_cvar='y0',
...     projection_scale=2.0
... )
>>>
>>> # Simulate coupled system
>>> tavg = TemporalAverage(period=1.0)
>>> sim = Simulator(
...     nets=nets,
...     simulation_length=100,
...     monitors=[tavg]
... )
>>> sim.configure()
>>> (t, y), = sim.run()

Advanced Features
----------------
- Multiple source cvars: source_cvar=['y0', 'y1'] maps multiple state variables to target
- Multiple target cvars: target_cvar=['V1', 'V2'] broadcasts to multiple targets
- Repeated cvars: source_cvar=['y0', 'y0', 'y0'] allows more cvars than svars
- External stimuli: Add Stim objects to Subnetwork for controlled external input
- Named cvars in stimuli: Use model.state_variables names instead of indices

Coupling Functions
------------------
Projections can use coupling functions to transform afferent activity:

>>> from tvb.simulator.mosaic.coupling import Linear, Sigmoidal
>>>
>>> # Linear coupling: a * x + b
>>> proj = create_inter_projection(
...     source_subnet=cortex,
...     target_subnet=thalamus,
...     source_cvar='y0',
...     target_cvar='V',
...     weights=weights,
...     coupling=Linear(a=0.5, b=0.1)
... )
>>>
>>> # Sigmoidal coupling: saturating sigmoid
>>> proj = create_inter_projection(
...     source_subnet=cortex,
...     target_subnet=thalamus,
...     source_cvar='y0',
...     target_cvar='V',
...     weights=weights,
...     coupling=Sigmoidal(cmin=0.0, cmax=1.0)
... )

Available coupling functions:
- Linear: a * x + b (linear scaling with offset)
- Scaling: a * x (simple scaling)
- Sigmoidal: cmin + (cmax-cmin) / (1 + exp(-a*(x-midpoint)/sigma)) (post-summation)
- Kuramoto: (a/N) * sin(x) (phase coupling, post-summation)
- Difference: a * x (diffusive coupling, post-summation)
- HyperbolicTangent: a * (1 + tanh((x-midpoint)/sigma)) (pre-summation)
- SigmoidalJansenRit: a * (2*e0) / (1 + exp(r*(v0-x))) (pre-summation, JansenRit-specific)
- PreSigmoidal: H * (Q + tanh(G*(P*x-theta))) (pre-summation with dynamic threshold)
"""
from .base_projection import BaseProjection
from .intra_projection import IntraProjection
from .inter_projection import InterProjection
from .local_projection import (
    LocalConnectivityProjection,
    pool_surface_to_rois,
    broadcast_rois_to_surface,
)
from .recorder import Recorder
from .subnetwork import Subnetwork
from .network import NetworkSet
from .simulator import Simulator, MosaicSimulator
from .stimulus import Stim
from . import cvar_utils
from . import projection_utils
from .projection_utils import (
    create_inter_projection,
    create_intra_projection,
    inter,
    intra,
)
from . import stimulus_utils
from .stimulus_utils import (
    constant_stim,
    create_stimulus,
    pulse_stim,
    sinusoid_stim,
)
from . import coupling
from .coupling import (
    Coupling,
    Linear,
    Scaling,
    Sigmoidal,
    Kuramoto,
    Difference,
    HyperbolicTangent,
    SigmoidalJansenRit,
    PreSigmoidal,
    from_classic_coupling,
)

__all__ = [
    "BaseProjection",
    "IntraProjection",
    "InterProjection",
    "LocalConnectivityProjection",
    "pool_surface_to_rois",
    "broadcast_rois_to_surface",
    "Recorder",
    "Subnetwork",
    "NetworkSet",
    "Simulator",
    "MosaicSimulator",
    "Stim",
    "cvar_utils",
    "projection_utils",
    "create_inter_projection",
    "create_intra_projection",
    "inter",
    "intra",
    "stimulus_utils",
    "create_stimulus",
    "constant_stim",
    "pulse_stim",
    "sinusoid_stim",
    "coupling",
    "Coupling",
    "Linear",
    "Scaling",
    "Sigmoidal",
    "Kuramoto",
    "Difference",
    "HyperbolicTangent",
    "SigmoidalJansenRit",
    "PreSigmoidal",
    "from_classic_coupling",
]
