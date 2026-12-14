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

"""``GeneratedMatlabScript`` and GNU Octave / MATLAB subprocess execution."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..numpy_ref._codegen_shared import render_markdown_code_preview

from ._exprs import validate_matlab_filename_ident


def find_octave() -> Optional[str]:
    """Return path to ``octave-cli`` or ``octave`` if installed."""
    return shutil.which("octave-cli") or shutil.which("octave")


def find_matlab() -> Optional[str]:
    """Return path to ``matlab`` CLI if installed."""
    return shutil.which("matlab")


def has_octave() -> bool:
    """Return True if GNU Octave CLI is available."""
    return find_octave() is not None


def has_matlab() -> bool:
    """Return True if MathWorks MATLAB CLI is available."""
    return find_matlab() is not None


def _resolve_engine(engine: str) -> Tuple[str, str]:
    """Resolve ``engine`` ('auto'|'octave'|'matlab') to ``(kind, binary_path)``."""
    if engine == "auto":
        oct_bin = find_octave()
        if oct_bin is not None:
            return "octave", oct_bin
        mat_bin = find_matlab()
        if mat_bin is not None:
            return "matlab", mat_bin
        raise RuntimeError(
            "Neither GNU Octave ('octave-cli'/'octave') nor MATLAB was found on PATH."
        )
    if engine == "octave":
        oct_bin = find_octave()
        if oct_bin is None:
            raise RuntimeError("GNU Octave ('octave-cli'/'octave') was not found on PATH.")
        return "octave", oct_bin
    if engine == "matlab":
        mat_bin = find_matlab()
        if mat_bin is None:
            raise RuntimeError("MATLAB executable ('matlab') was not found on PATH.")
        return "matlab", mat_bin
    raise ValueError(f"Unsupported engine {engine!r}; expected 'auto', 'octave', or 'matlab'")


def _matlab_quote_path(p: Union[str, os.PathLike]) -> str:
    return str(p).replace("'", "''")


class GeneratedMatlabScript(str):
    """Standalone MATLAB/Octave function file (a ``str`` subclass).

    Behaves as a normal ``str``, while adding:

    - ``save(path="sim_ref.m")`` — writes the ``.m`` function file (defaulting
      to the current working directory) and saves any large arrays into a
      sibling ``<stem>_data.mat`` loaded via ``fileparts(mfilename('fullpath'))``.
    - ``run(initial_state=None, engine="auto")`` — executes the script via
      GNU Octave or MATLAB and returns ``(trajectories, outputs)`` matching
      ``numpy_ref``'s array axis convention ``(T, V, N)``.
    - ``_repr_markdown_()`` — syntax-highlighted preview in Jupyter notebooks.
    """

    sidecar_data: Dict[str, np.ndarray]
    sidecar_placeholder: Optional[str]
    sidecar_name: Optional[str]
    func_placeholder: str
    default_name: str
    subnet_field_map: Dict[str, str]
    subnet_shapes: Dict[str, Tuple[int, int, int]]
    any_multimode: bool

    def __new__(
        cls,
        text: str,
        *,
        sidecar_data: Optional[Dict[str, np.ndarray]] = None,
        sidecar_placeholder: Optional[str] = None,
        sidecar_name: Optional[str] = None,
        func_placeholder: str = "__TVB_FUNC_NAME__",
        default_name: str = "sim_ref.m",
        subnet_field_map: Optional[Dict[str, str]] = None,
        subnet_shapes: Optional[Dict[str, Tuple[int, int, int]]] = None,
        any_multimode: bool = False,
    ) -> "GeneratedMatlabScript":
        obj = super().__new__(cls, text)
        obj.sidecar_data = dict(sidecar_data or {})
        obj.sidecar_placeholder = sidecar_placeholder
        obj.sidecar_name = sidecar_name
        obj.func_placeholder = func_placeholder
        obj.default_name = default_name
        obj.subnet_field_map = dict(subnet_field_map or {})
        obj.subnet_shapes = dict(subnet_shapes or {})
        obj.any_multimode = bool(any_multimode)
        return obj

    def _render_for_path(self, target: Path, sidecar_file: Optional[str] = None) -> str:
        stem = target.stem
        validate_matlab_filename_ident(stem)
        src = str(self).replace(self.func_placeholder, stem, 1)
        if self.sidecar_data and self.sidecar_placeholder and self.sidecar_placeholder in src:
            sc = sidecar_file or self.sidecar_name or f"{stem}_data.mat"
            src = src.replace(self.sidecar_placeholder, repr(sc), 1)
        return src

    def preview(self, func_name: Optional[str] = None) -> str:
        """Return rendered `.m` source with function and sidecar placeholders resolved."""
        stem = func_name or Path(self.default_name).stem
        sc = self.sidecar_name or f"{stem}_data.mat"
        return self._render_for_path(Path(f"{stem}.m"), sidecar_file=sc)

    def save(self, path: Union[str, os.PathLike] = "", *, overwrite: bool = True) -> Path:
        """Write ``.m`` function file (and sibling ``.mat`` sidecar if needed) to ``path``."""
        target = Path(path) if path else Path.cwd() / self.default_name
        if target.suffix != ".m":
            target = target.with_suffix(".m")
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} already exists (pass overwrite=True to replace)")
        validate_matlab_filename_ident(target.stem)
        target.parent.mkdir(parents=True, exist_ok=True)
        sc_name = self.sidecar_name or f"{target.stem}_data.mat"
        src = self._render_for_path(target, sidecar_file=sc_name)
        if self.sidecar_data:
            from scipy.io import savemat

            sc_path = target.with_name(sc_name)
            savemat(sc_path, self.sidecar_data, format="5")
        target.write_text(src, encoding="utf-8")
        return target

    write = save

    def run(
        self,
        initial_state: Optional[Dict[str, np.ndarray]] = None,
        *,
        engine: str = "auto",
    ) -> Any:
        """Execute this script via Octave or MATLAB and return ``(trajs, outs[, local_outs])``."""
        trajs, outs, local_outs, _ = _run_generated_matlab(
            self, initial_state, engine=engine
        )
        return (trajs, outs, local_outs) if local_outs else (trajs, outs)

    def _repr_markdown_(self) -> str:
        shown = self.preview()
        sc_note = (
            f", {len(self.sidecar_data)} sidecar array(s)"
            if self.sidecar_data
            else ""
        )
        return render_markdown_code_preview(
            shown,
            title="Generated MATLAB/Octave reference",
            lang="matlab",
            note=sc_note,
        )


def _parse_shape_vec(arr: Any) -> Tuple[int, ...]:
    return tuple(int(x) for x in np.asarray(arr).ravel())


def _run_generated_matlab(
    src: Union[str, GeneratedMatlabScript],
    ics_dict: Optional[Dict[str, np.ndarray]] = None,
    *,
    engine: str = "auto",
    script_path: Optional[str] = None,
) -> Tuple[
    Dict[str, np.ndarray],
    List[Tuple[np.ndarray, np.ndarray]],
    List[Tuple[np.ndarray, np.ndarray]],
    float,
]:
    """Execute generated ``.m`` code via GNU Octave or MATLAB and load ``out.mat``."""
    eng_kind, eng_bin = _resolve_engine(engine)
    is_gs = isinstance(src, GeneratedMatlabScript)

    with tempfile.TemporaryDirectory(prefix="tvb_mref_") as tmp:
        sp = Path(script_path) if script_path else Path(tmp) / "sim_ref.m"
        if sp.suffix != ".m":
            sp = sp.with_suffix(".m")
        if is_gs:
            src.save(sp, overwrite=True)
            field_map = src.subnet_field_map
            shapes = src.subnet_shapes
            any_mm = src.any_multimode
        else:
            sp.parent.mkdir(parents=True, exist_ok=True)
            sp.write_text(str(src), encoding="utf-8")
            field_map = {}
            shapes = {}
            any_mm = False

        out_mat = Path(tmp) / "out.mat"
        ics_mat = Path(tmp) / "ics.mat"
        if ics_dict is not None:
            from scipy.io import savemat

            mat_ics: Dict[str, np.ndarray] = {}
            for k, arr in ics_dict.items():
                field = field_map.get(k, k)
                a = np.asarray(arr, dtype=np.float64)
                if not any_mm and a.ndim == 3 and a.shape[-1] == 1:
                    a = a[..., 0]
                if field in shapes:
                    sh = shapes[field]
                    n_svar, n_nodes = sh[0], sh[1]
                    n_modes = sh[2] if len(sh) >= 3 else 1
                    if any_mm:
                        a = np.transpose(a.reshape(n_svar, n_nodes, n_modes), (1, 2, 0))
                    else:
                        a = a.reshape(n_svar, n_nodes).T
                elif a.ndim == 2:
                    a = a.T
                mat_ics[field] = np.ascontiguousarray(a, dtype=np.float64)
            savemat(ics_mat, mat_ics, format="5")
            ic_arg = f"load('{_matlab_quote_path(ics_mat)}')"
        else:
            ic_arg = "[]"

        eval_cmd = (
            f"addpath('{_matlab_quote_path(sp.parent)}'); "
            f"{sp.stem}({ic_arg}, '{_matlab_quote_path(out_mat)}');"
        )
        if eng_kind == "octave":
            cmd = [eng_bin, "--no-gui", "--quiet", "--eval", eval_cmd]
        else:
            cmd = [eng_bin, "-batch", eval_cmd]

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(sp.parent), capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(
                f"{eng_kind} execution failed (rc={proc.returncode}):\n"
                f"{proc.stderr or proc.stdout}"[-2000:]
            )

        from scipy.io import loadmat

        d = loadmat(out_mat)
        rev_map = {v: k for k, v in field_map.items()}
        trajs: Dict[str, np.ndarray] = {}
        for k in d:
            if k.startswith("traj_") and not k.endswith("_shape"):
                raw_name = k[5:]
                orig_name = rev_map.get(raw_name, raw_name)
                sh_key = f"{k}_shape"
                sh = _parse_shape_vec(d[sh_key]) if sh_key in d else d[k].shape
                arr = np.asarray(d[k], dtype=np.float64).reshape(sh, order="F")
                trajs[orig_name] = arr

        mon_indices = sorted(
            int(m.group(1))
            for k in d
            for m in [re.match(r"^monitor(\d+)_times$", k)]
            if m
        )
        outs: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in mon_indices:
            t_arr = np.asarray(d[f"monitor{i}_times"], dtype=np.float64).ravel()
            sh = _parse_shape_vec(d[f"monitor{i}_shape"])
            y_arr = np.asarray(d[f"monitor{i}_data"], dtype=np.float64).reshape(sh, order="F")
            outs.append((t_arr, y_arr))

        loc_indices = sorted(
            int(m.group(1))
            for k in d
            for m in [re.match(r"^local(\d+)_times$", k)]
            if m
        )
        local_outs: List[Tuple[np.ndarray, np.ndarray]] = []
        for i in loc_indices:
            t_arr = np.asarray(d[f"local{i}_times"], dtype=np.float64).ravel()
            sh = _parse_shape_vec(d[f"local{i}_shape"])
            y_arr = np.asarray(d[f"local{i}_data"], dtype=np.float64).reshape(sh, order="F")
            local_outs.append((t_arr, y_arr))

        return trajs, outs, local_outs, elapsed
