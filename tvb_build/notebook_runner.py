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
import sys
import time
import nbformat
from concurrent.futures import ThreadPoolExecutor, as_completed
from multiprocessing import cpu_count
from nbconvert.preprocessors import ExecutePreprocessor


def execute_notebook(notebook):
    t0 = time.monotonic()
    with open(notebook, encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
        ep = ExecutePreprocessor(timeout=None)
        ep.preprocess(nb)

    elapsed = time.monotonic() - t0
    # with open(notebook, 'w+', encoding='utf-8') as f: # for debug only
    #     nbformat.write(nb, f)
    print(f"{notebook} - successful execution ({elapsed:.1f}s)", flush=True)
    return notebook, elapsed


if __name__ == '__main__':
    # Prevent BLAS/OpenMP thread oversubscription when running multiple
    # notebook kernels concurrently in one CI job.
    for _env_var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(_env_var, "1")

    if len(sys.argv) < 2:
        raise AttributeError("please insert the input path")
    in_path = sys.argv[1]

    if len(sys.argv) >= 3:
        sub_folders = sys.argv[2:]
        # compute relative paths
        sub_folders = [os.path.join(in_path, folder) for folder in sub_folders]
    else:
        sub_folders = []

    skipped_notebooks = [
        'exploring_time_series_interactive.ipynb',  # run separately because of other notebook dependency
        'exploring_the_epileptor_codim_3_model.ipynb', # run separately because of allensdk dependency
        'export_encrypt_decrypt_data.ipynb',
        'integrators_presentation.ipynb', # exclude or we run into Memory error at the automatic run
        'interacting_with_rest_api_fire_simulation.ipynb',
        'interacting_with_rest_api_launch_operations.ipynb',
        'launching_bids_adapter.ipynb',
        'model_generation_using_dsl.ipynb',
        'RateML_CUDA_on_HPC.ipynb',
        'simulate_surface_seeg_eeg_meg.ipynb',
        'Zerlaut_parametersweep_HPC.ipynb',
        'simulate_for_mouse.ipynb', # run separately because of allensdk dependency
        'interacting_with_Allen.ipynb'
    ]

    notebooks = sorted(
        os.path.join(in_path, file) for file in os.listdir(in_path)
        if file[-6:] == ".ipynb" and file not in skipped_notebooks
    )
    for folder in sub_folders:
        notebooks += sorted(
            os.path.join(folder, file) for file in os.listdir(folder)
            if file[-6:] == ".ipynb" and file not in skipped_notebooks
        )

    timings = []
    first_notebook = os.path.join(in_path, 'exploring_time_series_interactive.ipynb')
    if os.path.exists(first_notebook):
        timings.append(execute_notebook(first_notebook))

    default_workers = min(3, max(1, cpu_count()))
    workers = int(os.environ.get("TVB_NOTEBOOK_WORKERS", str(default_workers)))
    print(f"Running {len(notebooks)} notebooks with {workers} parallel workers", flush=True)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_to_nb = {pool.submit(execute_notebook, nb): nb for nb in notebooks}
        for fut in as_completed(future_to_nb):
            nb = future_to_nb[fut]
            try:
                timings.append(fut.result())
            except Exception as exc:
                print(f"{nb} - FAILED: {exc}", flush=True)
                failures.append((nb, exc))

    timings.sort(key=lambda item: item[1], reverse=True)
    print("\nSlowest 15 notebooks:", flush=True)
    for nb, secs in timings[:15]:
        print(f"  {secs:7.1f}s  {nb}", flush=True)

    if failures:
        failed_list = ", ".join(nb for nb, _ in failures)
        raise RuntimeError(f"{len(failures)} notebook(s) failed: {failed_list}") from failures[0][1]
