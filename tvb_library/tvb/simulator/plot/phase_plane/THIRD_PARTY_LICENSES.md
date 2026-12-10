# Third-Party Licenses (`tvb.simulator.plot.phase_plane`)

The interactive phase-plane and bifurcation frontend under
`tvb/simulator/plot/phase_plane/` incorporates the following permissively
licensed third-party components:

## `trajecturtle` (`tvb_phaseplane`) Frontend & Layout Architecture

- **Files:** `frontend/*.js`, `static/widget.css`, bundled into `static/widget.js` and `static/tvb_dyn_worker.js`
- **Source:** Ported from `trajecturtle` (`main`, commit `7544af7`)
- **License:** MIT License

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Nerdamer CAS (inlined in `frontend/vendor.js`)

- **Version:** `1.1.13`
- **Author:** Martin Donk (`https://github.com/jiggzson/nerdamer`)
- **License:** MIT License (with inlined `BigInteger.js` Unlicense and `big.js` MIT License)

## `canvas2svg` (inlined in `frontend/drawing-support.js`)

- **Source:** `https://github.com/gliffy/canvas2svg`
- **License:** MIT License

## AUTO2000 Core (compiled into `static/tvb_dyn_core.wasm`)

- **Source:** Vendored from PyDSTool (`PyDSTool/PyCont/auto/src/`), repository `https://github.com/robclewley/pydstool`
- **Pinned Commit SHA:** `939e3abc9dd1f180d35152bacbde57e24c85ff26`
- **License:** BSD-3-Clause (PyDSTool, Robert Clewley) and original AUTO2000 permissive license (E. Doedel et al.).
