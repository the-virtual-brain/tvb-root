#!/usr/bin/env python3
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
# This program is free software: you can redistribute it and/or modify it under
# the terms of the GNU General Public License as published by the Free Software Foundation,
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

"""Assemble browser phase-plane bundles without npm or a network dependency.

The bundles intentionally have no static imports so ``anywidget``, JupyterLab,
JupyterLite, ``file://``, and offline HTML exports use the exact same code.
Edit ``frontend/*.js``, then rebuild with::

    python tvb_library/tvb/simulator/plot/phase_plane/scripts/build_frontend.py
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
STATIC_DIR = ROOT / "static"

WIDGET_SOURCES = (
    "vendor",
    "drawing-support",
    "models-core",
    "engine",
    "coordinates",
    "experiment",
    "dyn-client",
    "controller",
    "components",
    "plot-drawing",
    "control-panels",
    "plot-panels",
    "bifurcation-panel",
    "editor-panel",
    "research-views",
    "navigator-view",
    "presentations",
    "view",
)


def _read_frontend(name: str) -> str:
    return (FRONTEND_DIR / f"{name}.js").read_text(encoding="utf-8").rstrip()


def _adapt_dyn_core_for_worker() -> str:
    """Wrap Emscripten ES6 ``tvb_dyn_core.mjs`` as a non-ESM worker factory."""
    core_path = STATIC_DIR / "tvb_dyn_core.mjs"
    if not core_path.is_file():
        raise FileNotFoundError(
            f"Missing compiled WASM glue {core_path}; run build_dyn_wasm.sh first."
        )
    src = core_path.read_text(encoding="utf-8").rstrip()
    worker_url_expr = (
        '(typeof self !== "undefined" && self.location && self.location.href '
        '? self.location.href : "file:///")'
    )
    src = src.replace("import.meta.url", worker_url_expr)
    for suffix in ("export default Module;", "export default Module"):
        if src.endswith(suffix):
            src = src[: -len(suffix)].rstrip()
            break
    src = re.sub(r"^var\s+Module\s*=", "var createTvbDynCore =", src, count=1)
    # In classic non-module workers, dynamic `await import("module")` inside
    # the Node.js branch is valid syntax in modern JS engines, and only executes
    # when ENVIRONMENT_IS_NODE is true.
    return src.rstrip()


def assemble_widget_js() -> str:
    """Assemble ``static/widget.js`` (import-free ESM for anywidget + HTML)."""
    return "\n".join(_read_frontend(name) for name in WIDGET_SOURCES) + "\n"


def assemble_worker_js() -> str:
    """Assemble ``static/tvb_dyn_worker.js`` (import-free Web Worker script)."""
    parts = [
        _read_frontend("models-core"),
        _adapt_dyn_core_for_worker(),
        _read_frontend("dyn-worker"),
    ]
    return "\n".join(parts) + "\n"


def build(check: bool = False) -> None:
    """Write or verify ``static/widget.js`` and ``static/tvb_dyn_worker.js``."""
    targets = (
        ("static/widget.js", assemble_widget_js()),
        ("static/tvb_dyn_worker.js", assemble_worker_js()),
    )
    for rel_target, content in targets:
        target = ROOT / rel_target
        if check:
            if not target.exists() or target.read_text(encoding="utf-8") != content:
                raise SystemExit(
                    f"Frontend bundle {rel_target} is stale; run "
                    "python tvb_library/tvb/simulator/plot/phase_plane/scripts/build_frontend.py"
                )
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify checked-in static bundles match frontend sources.",
    )
    args = parser.parse_args(argv)
    build(check=args.check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
