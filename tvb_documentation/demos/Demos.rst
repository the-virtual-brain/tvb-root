
GUI Demos
=========

The links in this section showcase TVB's web interface.

Simulation
----------

.. Sphinx limitations
      A :target: option on figure allows for links. But not for sphinx refs.
      So clicking the images does not follow the link.
      The images cannot be arranged in a flowing grid.
      To work around the grid issue we have added a css class and a rule for it in default.css
      To work around the target issue we have added direct html links. These are not robust and
      will be weird if this document will be rendered to pdf.


.. figure:: /manuals/UserGuide/screenshots/simulator_phase_plane_interactive.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Simulator.html#phase-plane

      :ref:`Exploring a Model phase space. <phase_plane>`


.. figure:: /manuals/UserGuide/screenshots/simulator.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Simulator.html#simulator-ui

      :ref:`Launch a simulation. <simulator_ui>`

Data Management
---------------

.. figure:: /manuals/UserGuide/screenshots/data.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Project.html#tree-view-ui

      :ref:`View the data types in a project <tree_view_ui>`

.. figure:: /manuals/UserGuide/screenshots/default_operations.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Project.html#operations-ui

      :ref:`Operations executed in the project <operations_ui>`

Visualizers
-----------

.. figure:: /manuals/UserGuide/screenshots/visualizer_timeseries_svgd3.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Simulator-Visualizers.html#ts-svg-ui

      :ref:`Time series view <ts_svg_ui>`



.. figure:: /manuals/UserGuide/screenshots/visualizer_brain.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Simulator-Visualizers.html#brain-activity-view

      :ref:`3D brain activity view <brain_activity_view>`



.. figure:: /manuals/UserGuide/screenshots/visualizer_dual_head_eeg.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Simulator-Visualizers.html#brain-activity-view

      :ref:`brain_dual_view`



.. figure:: /manuals/UserGuide/screenshots/visualizer_tsv.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Simulator-Visualizers.html#brain-volumetric

      :ref:`brain_volumetric`



.. figure:: /manuals/UserGuide/screenshots/connectivity_editor.jpg
      :width: 200px
      :figclass: demo-figure
      :target: ../manuals/UserGuide/UserGuide-UI_Connectivity.html#connectivity-matrix-ui

      :ref:`connectivity_matrix_ui`



.. _scripting_demos:


Python Demos
============

These tutorials are written as IPython Notebooks and they use the scripting interface of TVB.
They can be run interactively if you have TVB’s scientific library and ipython installed.

The first set of "basic" tutorials are listed roughly in the order they should be read,
and cover the basic functionality of TVB's simulator package using very simple
examples.


.. _Analyze Region Corrcoef: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/analyze_region_corrcoef.ipynb
.. _Compare Connectivity Normalization: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/compare_connectivity_normalization.ipynb
.. _Display Source Sensor Geometry: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/display_source_sensor_geometry.ipynb
.. _Encrypt Files before upload in TVB Web GUI: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/encrypt_data.ipynb
.. _Exploring Epileptor 2D: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/exploring_epileptor_2d.ipynb
.. _Exploring Longer Time Series: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/exploring_longer_time_series.ipynb
.. _Exploring Resting State in Epilepsy: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/exploring_resting_state_in_epilepsy.ipynb
.. _Exploring The Bold Monitor: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/exploring_the_bold_monitor.ipynb
.. _Exploring the Epileptor 3D: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/exploring_the_epileptor_codim_3_model.ipynb
.. _Exploring A Surface Mesh: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/exploring_a_surface_mesh.ipynb
.. _Generate a new model using DSL: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/model_generation_using_dsl.ipynb
.. _Generate TimeSeries for import in Web GUI: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/generate_ts_h5_from_library.ipynb
.. _Generate Surrogate Connectivity: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/generate_surrogate_connectivity.ipynb
.. _Integrators Comparison: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/integrators_comparison.ipynb
.. _Integrators Presentation: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/integrators_presentation.ipynb
.. _Interacting With The Framework: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/interacting_with_the_framework.ipynb
.. _Interacting With The Framework and Allen: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/interacting_with_Allen.ipynb
.. _Simulate for Mouse: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_for_mouse.ipynb
.. _Applying multiple Stimuli: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/multiple_stimuli.ipynb
.. _Simulate Bold Continuation: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_bold_continuation.ipynb
.. _Simulate Reduced Wong Wang: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_reduced_wong_wang.ipynb
.. _Simulate Region Bold Stimulus: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_region_bold_stimulus.ipynb
.. _Simulate Region Jansen Rit: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_region_jansen_rit.ipynb
.. _Simulate Region Stimulus: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_region_stimulus.ipynb
.. _Simulate SEEG for Epileptor with Observation Noise: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_seeg_from_epileptors_with_observation_noise.ipynb
.. _Simulate Surface Seeg Eeg Meg: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_surface_seeg_eeg_meg.ipynb
.. _Using Your Own Connectivity: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/using_your_own_connectivity.ipynb
.. _Interacting with TVBClient API by launching simulation and analyzer methods: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/interacting_with_rest_api_fire_simulation.ipynb
.. _Interacting with TVBClient API importers: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/interacting_with_rest_api_launch_operations.ipynb
.. _Launch BIDS derivatives importer: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/launching_bids_adapter.ipynb
.. _Integrating with SIIBRA: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/siibra_tvb_api.ipynb
.. _Simulate Mosaic Getting Started: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_mosaic_getting_started.ipynb
.. _Concise Idioms for Mosaic Simulation, Sweeps, and Fitting: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/mosaic_concise_idioms.ipynb
.. _Simulate Mosaic Stimuli and Advanced: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_mosaic_stimuli_and_advanced.ipynb
.. _Simulate Mosaic Stochastic and BOLD: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_mosaic_stochastic_and_bold.ipynb
.. _Simulate Mosaic Parameter Sweeps: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_mosaic_parameter_sweeps.ipynb
.. _Multithreaded Parameter Sweeps: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/cpp_sweep.ipynb
.. _Simulate Mosaic Multi-dt: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_mosaic_multi_dt.ipynb
.. _C++ Balloon-Windkessel BOLD: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/cpp_balloon_windkessel.ipynb
.. _Multi-Rate Balloon-Windkessel Sweeps: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/cpp_multirate_bw_sweep.ipynb
.. _Simulate Gast-Solla-Kennedy Resting State: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/simulate_gast_solla_kennedy_resting_state.ipynb
.. _Fit Resting-State FC FCD and PSD via Gradients: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_resting_state_fc_fcd.ipynb
.. _Fit Conduction Velocity and CubicHermite Delays: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_conduction_velocity_and_delays.ipynb
.. _Sparse Effective Connectivity with Regularized Horseshoe Prior: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_effective_connectivity_horseshoe.ipynb
.. _Multimodal Mosaic BOLD EEG and Parallel Multiple Shooting: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_multimodal_mosaic_bold_eeg.ipynb
.. _Forward-Mode Model Jacobians and Optional JAX Bridge: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_model_jacobians_and_jax_bridge.ipynb
.. _Multi-Start Global Basin Search from Parameter Sweeps: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_sweep_warmstart_multistart.ipynb
.. _Classic Simulator Evoked Stimulus and Excitability Gradient Fit: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_classic_evoked_and_heterogeneity.ipynb
.. _Hybrid SBI Global Exploration and Gradient MAP Refinement: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_sbi_global_to_local_refinement.ipynb
.. _Mode-Centered Laplace Posterior Approximation and Comparison: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_laplace_posterior_and_comparison.ipynb
.. _Whole-Brain Hopf FC and FCD Inference (SBI vs Laplace on HCP-84): https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_hopf_fcd_sbi_vs_laplace.ipynb
.. _Bayesian Connectome Inference with Pathfinder and NUTS (76 Regions): https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_pathfinder_nuts_76_connectome.ipynb
.. _Bayesian Neural-Field Patch Inference (Wilson-Cowan Traveling Wave): https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/fit_pathfinder_nuts_neural_field_patch.ipynb
.. _SBI Evoked Montbrio Ridge Breaking: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/sbi_montbrio_evoked.ipynb
.. _SBI Jansen-Rit CDE Comparison: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/sbi_jansen_rit_cde_comparison.ipynb
.. _SBI Mosaic Whole-Brain BOLD: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/sbi_mosaic_whole_brain_bold.ipynb
.. _Phase-Plane Analysis of Classic Neural Mass Models: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/phase_plane_classic_models.ipynb
.. _Phase-Plane and Bifurcation Analysis of the Montbrio-Pazo-Roxin Model: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/bifurcation_montbrio_pazo_roxin.ipynb
.. _Bifurcation and Limit-Cycle Analysis of the Jansen-Rit Model: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/bifurcation_jansen_rit_grimbert_faugeras.ipynb
.. _Wilson-Cowan Phase Response Curve and Delay Synchrony: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/bifurcation_wilson_cowan_prc.ipynb
.. _Epileptor2D Codimension-2 Bifurcations and Parameter Sweeps: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/bifurcation_epileptor2d_codim2_sweep.ipynb
.. _Larter-Breakspear 3D Bursting, Period Doubling and Poincare Maps: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/bifurcation_larter_breakspear_poincare.ipynb
.. _NeuralODE Mechanistic Bifurcation Recovery on Gast-Solla-Kennedy: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/bifurcation_neural_ode_gast_solla_kennedy.ipynb
.. _Execution Backends in TVB: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/using_backends.ipynb
.. _Pure-NumPy Reference Code Generation and C++ Parity: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/numpy_reference_backend.ipynb
.. _Exporting TVB Models and Networks to PyRates: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/pyrates_export.ipynb
.. _Standalone MATLAB and Octave Reference Code Generation: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/matlab_reference_backend.ipynb
.. _Next-Generation Theta-Neuron Population Models: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/theta_neuron_models.ipynb
.. _Reproduce Gast et al. 2024 PNAS Figures: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/reproduce_figure_Gast_2024_PNAS.ipynb
.. _Wilson-Cowan Neural Mass Phase-Plane Analysis: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/remake_figure_WilsonCowan.ipynb
.. _Custom Robinson Corticothalamic DDE Model and EEG Spectra: https://nbviewer.thevirtualbrain.org/url/docs.thevirtualbrain.org/demos/custom_model_robinson_eeg_spectra.ipynb


.. figure:: figures/analyze_region_corrcoef.png
      :width: 200px
      :figclass: demo-figure
      :target: `Analyze Region Corrcoef`_

      `Analyze Region Corrcoef`_


.. figure:: figures/compare_connectivity_normalization.png
      :width: 200px
      :figclass: demo-figure
      :target: `Compare Connectivity Normalization`_

      `Compare Connectivity Normalization`_


.. figure:: figures/display_source_sensor_geometry.png
      :width: 200px
      :figclass: demo-figure
      :target: `Display Source Sensor Geometry`_

      `Display Source Sensor Geometry`_


.. figure:: figures/exploring_longer_time_series.png
      :width: 200px
      :figclass: demo-figure
      :target: `Exploring Longer Time Series`_

      `Exploring Longer Time Series`_


.. figure:: figures/exploring_the_bold_monitor.png
      :width: 200px
      :figclass: demo-figure
      :target: `Exploring The Bold Monitor`_

      `Exploring The Bold Monitor`_


.. figure:: figures/exploring_a_surface_mesh.png
      :width: 200px
      :figclass: demo-figure
      :target: `Exploring A Surface Mesh`_

      `Exploring A Surface Mesh`_


.. figure:: figures/generate_surrogate_connectivity.png
      :width: 200px
      :figclass: demo-figure
      :target: `Generate Surrogate Connectivity`_

      `Generate Surrogate Connectivity`_


.. figure:: figures/integrators.png
      :width: 200px
      :figclass: demo-figure
      :target: `Integrators Presentation`_

      `Integrators Presentation`_

.. figure:: figures/integrators.png
      :width: 200px
      :figclass: demo-figure
      :target: `Integrators Comparison`_

      `Integrators Comparison`_


.. figure:: figures/interact_client_api_simulation.png
      :width: 200px
      :figclass: demo-figure
      :target: `Generate a new model using DSL`_

      `Generate a new model using DSL`_


.. figure:: figures/simulate_bold_continuation.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Bold Continuation`_

      `Simulate Bold Continuation`_


.. figure:: figures/simulate_reduced_wong_wang.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Reduced Wong Wang`_

      `Simulate Reduced Wong Wang`_


.. figure:: figures/simulate_region_bold_stimulus.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Region Bold Stimulus`_

      `Simulate Region Bold Stimulus`_


.. figure:: figures/simulate_region_jansen_rit.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Region Jansen Rit`_

      `Simulate Region Jansen Rit`_


.. figure:: figures/simulate_region_stimulus.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Region Stimulus`_

      `Simulate Region Stimulus`_


.. figure:: figures/simulate_surface_seeg_eeg_meg.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Surface Seeg Eeg Meg`_

      `Simulate Surface Seeg Eeg Meg`_


.. figure:: figures/using_your_own_connectivity.png
      :width: 200px
      :figclass: demo-figure
      :target: `Using Your Own Connectivity`_

      `Using Your Own Connectivity`_


.. figure:: figures/stimuli.png
      :width: 200px
      :figclass: demo-figure
      :target: `Applying multiple Stimuli`_

      `Applying multiple Stimuli`_


.. figure:: figures/epileptic_signal.png
      :width: 200px
      :figclass: demo-figure
      :target: `Exploring Epileptor 2D`_

      `Exploring Epileptor 2D`_


.. figure:: figures/epileptic_signal.png
      :width: 200px
      :figclass: demo-figure
      :target: `Exploring Resting State in Epilepsy`_

      `Exploring Resting State in Epilepsy`_


.. figure:: figures/epileptic_signal.png
      :width: 200px
      :figclass: demo-figure
      :target: `Exploring the Epileptor 3D`_

      `Exploring the Epileptor 3D`_


.. figure:: figures/epileptic_signal.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate SEEG for Epileptor with Observation Noise`_

      `Simulate SEEG for Epileptor with Observation Noise`_



Interact with TVB Framework
---------------------------

.. figure:: figures/interacting_with_the_framework.png
      :width: 200px
      :figclass: demo-figure
      :target: `Interacting With The Framework`_

      `Interacting With The Framework`_


.. figure:: figures/interacting_with_the_framework.png
      :width: 200px
      :figclass: demo-figure
      :target: `Generate TimeSeries for import in Web GUI`_

      `Generate TimeSeries for import in Web GUI`_

.. figure:: figures/interacting_with_the_framework.png
      :width: 200px
      :figclass: demo-figure
      :target: `Encrypt Files before upload in TVB Web GUI`_

      `Encrypt Files before upload in TVB Web GUI`_


.. figure:: figures/interacting_with_the_framework.png
      :width: 200px
      :figclass: demo-figure
      :target: `Launch BIDS derivatives importer`_

      `Launch BIDS derivatives importer`_


.. figure:: figures/interacting_with_the_framework.png
      :width: 200px
      :figclass: demo-figure
      :target: `Integrating with SIIBRA`_

      `Integrating with SIIBRA`_


Interact with TVB REST Client API
---------------------------------

.. figure:: figures/interact_client_api_simulation.png
      :width: 200px
      :figclass: demo-figure
      :target: `Interacting with TVBClient API by launching simulation and analyzer methods`_

      `Interacting with TVBClient API by launching simulation and analyzer methods`_

.. figure:: figures/interact_client_api_operation.png
      :width: 200px
      :figclass: demo-figure
      :target: `Interacting with TVBClient API importers`_

      `Interacting with TVBClient API importers`_

Mouse
-----

.. figure:: figures/interacting_with_the_framework.png
      :width: 200px
      :figclass: demo-figure
      :target: `Interacting With The Framework and Allen`_

      `Interacting With The Framework and Allen`_

.. figure:: figures/simulate_for_mouse.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate for Mouse`_

      `Simulate for Mouse`_


Mosaic Simulation
-----------------

.. figure:: figures/simulate_mosaic_getting_started.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Mosaic Getting Started`_

      `Simulate Mosaic Getting Started`_


.. figure:: figures/mosaic_concise_idioms.png
      :width: 200px
      :figclass: demo-figure
      :target: `Concise Idioms for Mosaic Simulation, Sweeps, and Fitting`_

      `Concise Idioms for Mosaic Simulation, Sweeps, and Fitting`_


.. figure:: figures/simulate_mosaic_stimuli_and_advanced.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Mosaic Stimuli and Advanced`_

      `Simulate Mosaic Stimuli and Advanced`_


.. figure:: figures/simulate_mosaic_stochastic_and_bold.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Mosaic Stochastic and BOLD`_

      `Simulate Mosaic Stochastic and BOLD`_


.. figure:: figures/simulate_mosaic_parameter_sweeps.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Mosaic Parameter Sweeps`_

      `Simulate Mosaic Parameter Sweeps`_


.. figure:: figures/cpp_sweep.png
      :width: 200px
      :figclass: demo-figure
      :target: `Multithreaded Parameter Sweeps`_

      `Multithreaded Parameter Sweeps`_


.. figure:: figures/simulate_mosaic_multi_dt.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Mosaic Multi-dt`_

      `Simulate Mosaic Multi-dt`_


.. figure:: figures/cpp_balloon_windkessel.png
      :width: 200px
      :figclass: demo-figure
      :target: `C++ Balloon-Windkessel BOLD`_

      `C++ Balloon-Windkessel BOLD`_


.. figure:: figures/cpp_multirate_bw_sweep.png
      :width: 200px
      :figclass: demo-figure
      :target: `Multi-Rate Balloon-Windkessel Sweeps`_

      `Multi-Rate Balloon-Windkessel Sweeps`_


.. figure:: figures/using_backends.png
      :width: 200px
      :figclass: demo-figure
      :target: `Execution Backends in TVB`_

      `Execution Backends in TVB`_


.. figure:: figures/numpy_reference_backend.png
      :width: 200px
      :figclass: demo-figure
      :target: `Pure-NumPy Reference Code Generation and C++ Parity`_

      `Pure-NumPy Reference Code Generation and C++ Parity`_


.. figure:: figures/pyrates_export.png
      :width: 200px
      :figclass: demo-figure
      :target: `Exporting TVB Models and Networks to PyRates`_

      `Exporting TVB Models and Networks to PyRates`_


.. figure:: figures/matlab_reference_backend.png
      :width: 200px
      :figclass: demo-figure
      :target: `Standalone MATLAB and Octave Reference Code Generation`_

      `Standalone MATLAB and Octave Reference Code Generation`_


Next-Generation & Mean-Field Models
-----------------------------------

.. figure:: figures/theta_neuron_models.png
      :width: 200px
      :figclass: demo-figure
      :target: `Next-Generation Theta-Neuron Population Models`_

      `Next-Generation Theta-Neuron Population Models`_


.. figure:: figures/reproduce_figure_Gast_2024_PNAS.png
      :width: 200px
      :figclass: demo-figure
      :target: `Reproduce Gast et al. 2024 PNAS Figures`_

      `Reproduce Gast et al. 2024 PNAS Figures`_


.. figure:: figures/simulate_gast_solla_kennedy_resting_state.png
      :width: 200px
      :figclass: demo-figure
      :target: `Simulate Gast-Solla-Kennedy Resting State`_

      `Simulate Gast-Solla-Kennedy Resting State`_


.. figure:: figures/custom_model_robinson_eeg_spectra.png
      :width: 200px
      :figclass: demo-figure
      :target: `Custom Robinson Corticothalamic DDE Model and EEG Spectra`_

      `Custom Robinson Corticothalamic DDE Model and EEG Spectra`_


Parameter Fitting and Autodiff
------------------------------

.. figure:: figures/fit_resting_state_fc_fcd.png
      :width: 200px
      :figclass: demo-figure
      :target: `Fit Resting-State FC FCD and PSD via Gradients`_

      `Fit Resting-State FC FCD and PSD via Gradients`_


.. figure:: figures/fit_conduction_velocity_and_delays.png
      :width: 200px
      :figclass: demo-figure
      :target: `Fit Conduction Velocity and CubicHermite Delays`_

      `Fit Conduction Velocity and CubicHermite Delays`_


.. figure:: figures/fit_effective_connectivity_horseshoe.png
      :width: 200px
      :figclass: demo-figure
      :target: `Sparse Effective Connectivity with Regularized Horseshoe Prior`_

      `Sparse Effective Connectivity with Regularized Horseshoe Prior`_


.. figure:: figures/fit_multimodal_mosaic_bold_eeg.png
      :width: 200px
      :figclass: demo-figure
      :target: `Multimodal Mosaic BOLD EEG and Parallel Multiple Shooting`_

      `Multimodal Mosaic BOLD EEG and Parallel Multiple Shooting`_


.. figure:: figures/fit_model_jacobians_and_jax_bridge.png
      :width: 200px
      :figclass: demo-figure
      :target: `Forward-Mode Model Jacobians and Optional JAX Bridge`_

      `Forward-Mode Model Jacobians and Optional JAX Bridge`_


.. figure:: figures/fit_sweep_warmstart_multistart.png
      :width: 200px
      :figclass: demo-figure
      :target: `Multi-Start Global Basin Search from Parameter Sweeps`_

      `Multi-Start Global Basin Search from Parameter Sweeps`_


.. figure:: figures/fit_classic_evoked_and_heterogeneity.png
      :width: 200px
      :figclass: demo-figure
      :target: `Classic Simulator Evoked Stimulus and Excitability Gradient Fit`_

      `Classic Simulator Evoked Stimulus and Excitability Gradient Fit`_


.. figure:: figures/fit_sbi_global_to_local_refinement.png
      :width: 200px
      :figclass: demo-figure
      :target: `Hybrid SBI Global Exploration and Gradient MAP Refinement`_

      `Hybrid SBI Global Exploration and Gradient MAP Refinement`_


.. figure:: figures/fit_pathfinder_nuts_76_connectome.png
      :width: 200px
      :figclass: demo-figure
      :target: `Bayesian Connectome Inference with Pathfinder and NUTS (76 Regions)`_

      `Bayesian Connectome Inference with Pathfinder and NUTS (76 Regions)`_


.. figure:: figures/fit_pathfinder_nuts_neural_field_patch.png
      :width: 200px
      :figclass: demo-figure
      :target: `Bayesian Neural-Field Patch Inference (Wilson-Cowan Traveling Wave)`_

      `Bayesian Neural-Field Patch Inference (Wilson-Cowan Traveling Wave)`_


.. figure:: figures/fit_laplace_posterior_and_comparison.png
      :width: 200px
      :figclass: demo-figure
      :target: `Mode-Centered Laplace Posterior Approximation and Comparison`_

      `Mode-Centered Laplace Posterior Approximation and Comparison`_


.. figure:: figures/fit_hopf_fcd_sbi_vs_laplace.png
      :width: 200px
      :figclass: demo-figure
      :target: `Whole-Brain Hopf FC and FCD Inference (SBI vs Laplace on HCP-84)`_

      `Whole-Brain Hopf FC and FCD Inference (SBI vs Laplace on HCP-84)`_


Simulation-Based Inference
--------------------------

.. figure:: figures/stimuli.png
      :width: 200px
      :figclass: demo-figure
      :target: `SBI Evoked Montbrio Ridge Breaking`_

      `SBI Evoked Montbrio Ridge Breaking`_


.. figure:: figures/simulate_region_jansen_rit.png
      :width: 200px
      :figclass: demo-figure
      :target: `SBI Jansen-Rit CDE Comparison`_

      `SBI Jansen-Rit CDE Comparison`_


.. figure:: figures/exploring_the_bold_monitor.png
      :width: 200px
      :figclass: demo-figure
      :target: `SBI Mosaic Whole-Brain BOLD`_

      `SBI Mosaic Whole-Brain BOLD`_


Phase-Plane and Bifurcation Analysis
------------------------------------

.. figure:: figures/phase_plane_classic_models.png
      :width: 200px
      :figclass: demo-figure
      :target: `Phase-Plane Analysis of Classic Neural Mass Models`_

      `Phase-Plane Analysis of Classic Neural Mass Models`_


.. figure:: figures/bifurcation_montbrio_pazo_roxin.png
      :width: 200px
      :figclass: demo-figure
      :target: `Phase-Plane and Bifurcation Analysis of the Montbrio-Pazo-Roxin Model`_

      `Phase-Plane and Bifurcation Analysis of the Montbrio-Pazo-Roxin Model`_


.. figure:: figures/bifurcation_jansen_rit_grimbert_faugeras.png
      :width: 200px
      :figclass: demo-figure
      :target: `Bifurcation and Limit-Cycle Analysis of the Jansen-Rit Model`_

      `Bifurcation and Limit-Cycle Analysis of the Jansen-Rit Model`_


.. figure:: figures/bifurcation_wilson_cowan_prc.png
      :width: 200px
      :figclass: demo-figure
      :target: `Wilson-Cowan Phase Response Curve and Delay Synchrony`_

      `Wilson-Cowan Phase Response Curve and Delay Synchrony`_


.. figure:: figures/bifurcation_epileptor2d_codim2_sweep.png
      :width: 200px
      :figclass: demo-figure
      :target: `Epileptor2D Codimension-2 Bifurcations and Parameter Sweeps`_

      `Epileptor2D Codimension-2 Bifurcations and Parameter Sweeps`_


.. figure:: figures/bifurcation_larter_breakspear_poincare.png
      :width: 200px
      :figclass: demo-figure
      :target: `Larter-Breakspear 3D Bursting, Period Doubling and Poincare Maps`_

      `Larter-Breakspear 3D Bursting, Period Doubling and Poincare Maps`_


.. figure:: figures/bifurcation_neural_ode_gast_solla_kennedy.png
      :width: 200px
      :figclass: demo-figure
      :target: `NeuralODE Mechanistic Bifurcation Recovery on Gast-Solla-Kennedy`_

      `NeuralODE Mechanistic Bifurcation Recovery on Gast-Solla-Kennedy`_



.. toctree::
      :hidden:

      Demos_Matlab



.. _matlab_demos:

MATLAB Demos
============

These are the first demos of the experimental use of TVB from the MATLAB environment, and they will
be expanded in the future.

.. figure:: ../matlab/html/tvb_demo_region_rww_01.png
      :width: 200px
      :figclass: demo-figure
      :target: Demos_Matlab.html#tvb-demo-region-rww

      :ref:`tvb_demo_region_rww`


.. figure:: ../matlab/html/tvb_demo_two_epi_01.png
      :width: 200px
      :figclass: demo-figure
      :target: Demos_Matlab.html#tvb-demo-two-epi

      :ref:`tvb_demo_two_epi`
