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

"""``GeneratedScript`` (the ``str`` subclass returned by ``emit``) and script execution helpers."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ._codegen_shared import render_markdown_code_preview



# ===========================================================================
# GeneratedScript (str subclass with notebook display & portable .save())
# ===========================================================================

class GeneratedScript(str):
    """Standalone pure-NumPy script (a ``str`` subclass).

    Behaves everywhere as a regular ``str``, while adding:

    - ``save(path="sim_ref.py")`` — writes the script to ``path`` (defaulting
      to the current working directory) and saves any large arrays into a
      sibling ``*_data.npz`` referenced via a portable relative path.
    - ``run(initial_state=None, isolated=False)`` — executes ``simulate()``.
    - ``_repr_markdown_()`` — syntax-highlighted preview in Jupyter notebooks.
    """

    sidecar_data: Dict[str, np.ndarray]
    sidecar_placeholder: Optional[str]
    sidecar_name: Optional[str]
    default_name: str

    def __new__(
        cls,
        text: str,
        *,
        sidecar_data: Optional[Dict[str, np.ndarray]] = None,
        sidecar_placeholder: Optional[str] = None,
        sidecar_name: Optional[str] = None,
        default_name: str = "sim_ref.py",
    ) -> "GeneratedScript":
        obj = super().__new__(cls, text)
        obj.sidecar_data = dict(sidecar_data or {})
        obj.sidecar_placeholder = sidecar_placeholder
        obj.sidecar_name = sidecar_name
        obj.default_name = default_name
        return obj

    def _source_for_sidecar(self, sidecar_name: str) -> str:
        if self.sidecar_placeholder and self.sidecar_placeholder in self:
            return str(self).replace(self.sidecar_placeholder, repr(sidecar_name), 1)
        return str(self)

    def save(self, path: Union[str, os.PathLike] = "", *, overwrite: bool = True) -> Path:
        """Write script (and portable sibling ``.npz`` sidecar if needed) to ``path`` (default: cwd)."""
        target = Path(path) if path else Path.cwd() / self.default_name
        if target.exists() and not overwrite:
            raise FileExistsError(f"{target} already exists (pass overwrite=True to replace)")
        target.parent.mkdir(parents=True, exist_ok=True)
        src = str(self)
        if self.sidecar_data:
            # An explicit name baked into the text by emit(sidecar_path=...) wins;
            # otherwise name the sidecar after the script so the pair travels together.
            sc_name = self.sidecar_name or f"{target.stem}_data.npz"
            sc_path = target.with_name(sc_name)
            np.savez(sc_path, **self.sidecar_data)
            src = self._source_for_sidecar(sc_name)
        target.write_text(src, encoding="utf-8")
        return target

    write = save

    def run(
        self,
        initial_state: Optional[Dict[str, np.ndarray]] = None,
        *,
        isolated: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], List[Tuple[np.ndarray, np.ndarray]]]:
        """Execute this generated script and return ``(trajectories, outputs)``."""
        trajs, outs, local_outs, _ = _run_generated_source(self, initial_state, isolated=isolated)
        return (trajs, outs, local_outs) if local_outs else (trajs, outs)

    def _repr_markdown_(self) -> str:
        sc_note = (
            f", {len(self.sidecar_data)} sidecar array(s)"
            if self.sidecar_data
            else ""
        )
        shown = str(self)
        if self.sidecar_placeholder:
            shown = shown.replace(self.sidecar_placeholder, "'<script-name>_data.npz'")
        return render_markdown_code_preview(
            shown,
            title="Generated NumPy reference",
            lang="python",
            note=sc_note,
        )


def _run_generated_source(
    src: Union[str, GeneratedScript],
    ics_dict: Optional[Dict[str, np.ndarray]],
    *,
    isolated: bool = False,
    script_path: Optional[str] = None,
) -> Tuple[Dict[str, np.ndarray], List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]], float]:
    """Execute generated pure-NumPy source in-process or in an isolated ``python -I`` subprocess."""
    is_gs = isinstance(src, GeneratedScript)
    if not isolated:
        with tempfile.TemporaryDirectory(prefix="tvb_npref_") as tmp:
            sp = Path(script_path) if script_path else Path(tmp) / "sim_ref.py"
            if is_gs and src.sidecar_data:
                src.save(sp, overwrite=True)
                code_str = sp.read_text(encoding="utf-8")
            else:
                code_str = str(src)
                if script_path:
                    sp.write_text(code_str, encoding="utf-8")
            ns: Dict[str, Any] = {"__file__": str(sp)}
            t0 = time.perf_counter()
            exec(compile(code_str, str(sp), "exec"), ns)
            init_arg = ics_dict if ics_dict is not None else ns["INITIAL_STATE"]
            res = ns["simulate"](init_arg)
            elapsed = time.perf_counter() - t0
            if len(res) == 3:
                return res[0], res[1], res[2], elapsed
            return res[0], res[1], [], elapsed

    with tempfile.TemporaryDirectory(prefix="tvb_npref_") as tmp:
        sp = Path(script_path) if script_path else Path(tmp) / "sim_ref.py"
        if is_gs:
            src.save(sp, overwrite=True)
            code_str = sp.read_text(encoding="utf-8")
        else:
            code_str = str(src)
            sp.write_text(code_str, encoding="utf-8")
        npz_out = Path(tmp) / "out.npz"
        t0 = time.perf_counter()
        if ics_dict is not None or "if __name__" not in code_str:
            ics_npz = Path(tmp) / "ics.npz"
            if ics_dict is not None:
                np.savez(ics_npz, **{str(k): np.asarray(v) for k, v in ics_dict.items()})
            runner = (
                "import sys, numpy as np\n"
                "from pathlib import Path\n"
                "sp, out_p = sys.argv[1], sys.argv[2]\n"
                "ns = {'__file__': sp}\n"
                "exec(compile(Path(sp).read_text(encoding='utf-8'), sp, 'exec'), ns)\n"
                "if len(sys.argv) > 3:\n"
                "    with np.load(sys.argv[3]) as iz:\n"
                "        init_arg = {k: iz[k].copy() for k in iz.files}\n"
                "else:\n"
                "    init_arg = ns['INITIAL_STATE']\n"
                "res = ns['simulate'](init_arg)\n"
                "trajs, outs = res[0], res[1]\n"
                "saved = {f'traj_{k}': v for k, v in trajs.items()}\n"
                "for i, (t, y) in enumerate(outs):\n"
                "    saved[f'monitor{i}_times'], saved[f'monitor{i}_data'] = t, y\n"
                "if len(res) > 2:\n"
                "    for i, (t, y) in enumerate(res[2]):\n"
                "        saved[f'local{i}_times'], saved[f'local{i}_data'] = t, y\n"
                "np.savez(out_p, **saved)\n"
            )
            cmd = [sys.executable, "-I", "-c", runner, str(sp), str(npz_out)]
            if ics_dict is not None:
                cmd.append(str(ics_npz))
        else:
            cmd = [sys.executable, "-I", str(sp), str(npz_out)]
        proc = subprocess.run(
            cmd,
            cwd=str(sp.parent),
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - t0
        if proc.returncode != 0:
            raise RuntimeError(f"Isolated generated script failed (rc={proc.returncode}):\n{proc.stderr[-2000:]}")
        with np.load(npz_out) as z:
            n_m = len([k for k in z.files if k.startswith("monitor") and k.endswith("_times")])
            n_l = len([k for k in z.files if k.startswith("local") and k.endswith("_times")])
            trajs = {k[5:]: z[k].copy() for k in z.files if k.startswith("traj_")}
            outs = [(z[f"monitor{i}_times"].copy(), z[f"monitor{i}_data"].copy()) for i in range(n_m)]
            l_outs = [(z[f"local{i}_times"].copy(), z[f"local{i}_data"].copy()) for i in range(n_l)]
        return trajs, outs, l_outs, elapsed
