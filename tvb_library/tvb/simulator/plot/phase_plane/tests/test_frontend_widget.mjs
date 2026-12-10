// -*- coding: utf-8 -*-
// Node.js verification suite for tvb.simulator.plot.phase_plane static bundles:
//   - static/widget.js (UI-thread TVB WASM dynamics + Nerdamer/JS custom ODEs + debounced sync)
//   - static/tvb_dyn_worker.js (in-worker TVB WASM & custom JS AUTO2000 continuation)
//
// Run with:
//   node --test tvb_library/tvb/simulator/plot/phase_plane/tests/test_frontend_widget.mjs

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
import { performance } from 'node:perf_hooks';

import createTvbDynCore from '../static/tvb_dyn_core.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const STATIC_DIR = path.resolve(__dirname, '../static');

// Minimal DOM stub so widget.js loads cleanly without jsdom
globalThis.window = globalThis;
globalThis.document = {
  createElement: () => ({
    style: {},
    setAttribute() {},
    getContext: () => ({}),
  }),
};

// Load static/widget.js via data URL (import-free ESM bundle)
const widgetJsSrc = fs.readFileSync(path.join(STATIC_DIR, 'widget.js'), 'utf8');
const widgetMod = await import(
  'data:text/javascript;base64,' + Buffer.from(widgetJsSrc, 'utf8').toString('base64')
);

const {
  computeExperiment,
  acquireExperiment,
  setUiWasmModule,
  ensureUiWasm,
  getUiWasm,
  resolveDynAssets,
  hasLiveJupyterComm,
  createDynWorkerClient,
  abortPendingDynAssetRequest,
  revokeDynAssetUrls,
  invalidateExperimentCache,
  findSteadyStateND,
  compileModelSpec,
  isSafeIdentifier,
  lowerSpecToJsEquations,
} = widgetMod;

// Helper: create a mock model matching widget.py's standalone mockModel contract
function createMockModel(initialData) {
  const data = {
    model_name: 'custom',
    model_spec: null,
    params: {},
    param_info: {},
    state_names: ['x', 'y'],
    x0: 0.1,
    y0: 0.1,
    xlim: [-2, 2],
    ylim: [-2, 2],
    t_max: 10.0,
    dt: 0.05,
    display: [0, 1],
    clamped: null,
    integrator: 'rk4',
    noise_enable: false,
    noise_sigma: [],
    noise_seed: 0,
    show_nullclines: true,
    show_vector_field: true,
    show_trajectory: true,
    show_fixed_points: true,
    nullcline_x: [],
    nullcline_y: [],
    vector_field: [],
    fixed_points: [],
    trajectory: [],
    reference_trajectory: [],
    reference_scene: {},
    reference_metadata: {},
    sweep_results: [],
    sweep_fixed_points: [],
    sweep_metadata: {},
    sweep_running: false,
    bifurcation_branches: [],
    bifurcation_special_points: [],
    bifurcation_config: {},
    bifurcation_metadata: {},
    bifurcation_presets: [],
    bifurcation_running: false,
    wasm_url: '',
    worker_url: '',
    auto_wasm_url: '',
    auto_worker_url: '',
    ...initialData,
  };
  const callbacks = {};
  let saveCalls = 0;
  return {
    _isMock: true,
    _data: data,
    get saveCalls() { return saveCalls; },
    resetSaveCalls() { saveCalls = 0; },
    get(k) { return data[k]; },
    set(k, v) {
      if (Object.is(data[k], v)) return;
      data[k] = v;
      for (const cb of [...(callbacks['change:' + k] || [])]) cb(this, v);
    },
    save_changes() { saveCalls++; },
    on(ev, cb) {
      (callbacks[ev] ||= []).push(cb);
    },
    off(ev, cb) {
      callbacks[ev] = (callbacks[ev] || []).filter((fn) => fn !== cb);
    },
    send() {},
  };
}

// Helper: build a tvb_dyn_worker.js harness inside a fresh VM context
function createWorkerHarness() {
  const workerSrc = fs.readFileSync(path.join(STATIC_DIR, 'tvb_dyn_worker.js'), 'utf8');
  const replies = [];
  const waiters = [];
  const sandbox = {
    console,
    Math,
    Number,
    String,
    Boolean,
    Array,
    Object,
    Map,
    Set,
    Error,
    TypeError,
    RangeError,
    SyntaxError,
    RegExp,
    JSON,
    Promise,
    Uint8Array,
    Int8Array,
    Uint16Array,
    Int16Array,
    Uint32Array,
    Int32Array,
    Float32Array,
    Float64Array,
    BigInt64Array,
    BigUint64Array,
    ArrayBuffer,
    DataView,
    WebAssembly,
    TextDecoder,
    TextEncoder,
    URL,
    Blob,
    performance,
    setTimeout,
    clearTimeout,
    WorkerGlobalScope: function WorkerGlobalScope() {},
    location: { href: 'http://localhost/tvb_dyn_worker.js' },
    self: null,
  };
  sandbox.globalThis = sandbox;
  sandbox.self = sandbox;
  sandbox.postMessage = (msg) => {
    if (waiters.length > 0) {
      waiters.shift()(msg);
    } else {
      replies.push(msg);
    }
  };
  vm.createContext(sandbox);
  vm.runInContext(workerSrc, sandbox, { filename: 'tvb_dyn_worker.js' });
  assert.equal(typeof sandbox.onmessage, 'function', 'tvb_dyn_worker.js did not register self.onmessage');

  function sendAndWait(payload) {
    return new Promise((resolve) => {
      if (replies.length > 0) {
        resolve(replies.shift());
      } else {
        waiters.push(resolve);
      }
      sandbox.onmessage({ data: payload });
    });
  }

  return { sendAndWait };
}

let dynCore;
let modelsByName;

const PARAMS_SUPHOPF = [-0.5, 1.0];
const PARAMS_MPR = [1.0, 1.0, -5.0, 15.0, 0.0, 1.0, 0.0];
const PARAMS_WC = [
  12.0, 4.0, 13.0, 11.0, 10.0, 10.0, 1.2, 2.8, 1.0, 0.0,
  1.0, 4.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0,
];
const PARAMS_JR = [
  3.25, 22.0, 0.1, 0.05, 6.0, 0.0025, 0.56, 135.0, 1.0, 0.8, 0.25, 0.25, 0.05,
];
const PARAMS_ZERLAUT1 = [
  10.0, -65.0, -65.0, 200.0, 60.0, 4.0, 0.0, 0.0, 500.0, 1.0, 0.0, -80.0,
  1.5, 5.0, 5.0, 5.0, 10000.0, 0.05, 0.05, 0.2, 400.0, 0.0, 20.0,
  0.0, 0.0, 0.0, 0.0, 5.0, 10.5,
  -0.04983106, 0.005063550882777035, -0.023470121807314552,
  0.0022951513725067503, -0.0004105302652029825, 0.010547051343547399,
  -0.03659252821136933, 0.007437487505797858, 0.001265064721846073,
  -0.04072161294490446,
  -0.05149122024209484, 0.004003689190271077, -0.008352013668528155,
  0.0002414237992765705, -0.0005070645080016026, 0.0014345394104282397,
  -0.014686689498949967, 0.004502706285435741, 0.0028472190352532454,
  -0.015357804594594548,
];

function makeTvbSpec(modelMeta, paramVec, stateRanges, bounds = {}, display = [0, 1]) {
  const state_vars = {};
  modelMeta.svar_names.forEach((sv, i) => {
    const [lo, hi] = stateRanges[i];
    state_vars[sv] = {
      default: 0.5 * (lo + hi),
      range: [lo, hi],
      ...(bounds[sv] ? { bounds: bounds[sv] } : {}),
    };
  });
  const parameters = {};
  modelMeta.parm_names.forEach((p, i) => {
    const v = paramVec[i];
    parameters[p] = { default: v, range: [v - 10, v + 10], step: 0.01 };
  });
  return {
    name: modelMeta.name,
    tvb_model_id: modelMeta.id,
    tvb_model_name: modelMeta.name,
    param_order: [...modelMeta.parm_names],
    coupling: null,
    local_coupling: null,
    state_vars,
    parameters,
    bounds,
    equations: {},
    display,
    custom_functions: {},
    integrator: 'rk4',
    noise_per_var: null,
  };
}

test('widget.js imports cleanly & embedded __TVB_DYN_ASSETS__ initializes UI-thread WASM', async () => {
  assert.equal(typeof computeExperiment, 'function');
  assert.equal(typeof acquireExperiment, 'function');
  assert.equal(typeof ensureUiWasm, 'function');

  // Test the standalone HTML embedded asset path (Tier 2 of resolveDynAssets)
  const wasmBytes = fs.readFileSync(path.join(STATIC_DIR, 'tvb_dyn_core.wasm'));
  const coreMjsSource = fs.readFileSync(path.join(STATIC_DIR, 'tvb_dyn_core.mjs'), 'utf8');
  const workerSource = fs.readFileSync(path.join(STATIC_DIR, 'tvb_dyn_worker.js'), 'utf8');

  globalThis.__TVB_DYN_ASSETS__ = {
    wasmBase64: wasmBytes.toString('base64'),
    coreMjsSource,
    workerSource,
  };

  setUiWasmModule(null);
  const assets = await resolveDynAssets(createMockModel({}));
  assert.ok(assets.wasmBytes instanceof Uint8Array && assets.wasmBytes.length === wasmBytes.length);

  dynCore = await ensureUiWasm(createMockModel({}));
  assert.equal(getUiWasm(), dynCore);

  const ptr = dynCore._tvb_dyn_list_models_json();
  const list = JSON.parse(dynCore.UTF8ToString(ptr));
  dynCore._tvb_dyn_free_str(ptr);
  assert.equal(list.length, 30);
  modelsByName = Object.fromEntries(list.map((m) => [m.name, m]));

  delete globalThis.__TVB_DYN_ASSETS__;
});

test('UI-thread WASM computeExperiment succeeds on SupHopf, MPR, WilsonCowan, JansenRit (6D), Zerlaut1 (5D)', () => {
  const cases = [
    {
      name: 'SupHopf',
      params: PARAMS_SUPHOPF,
      ranges: [[-2, 2], [-2, 2]],
      bounds: {},
      display: [0, 1],
      x0: 0.4, y0: -0.3, dt: 0.05, tMax: 10.0,
    },
    {
      name: 'MontbrioPazoRoxin',
      params: PARAMS_MPR,
      ranges: [[0.01, 3.0], [-4.0, 2.0]],
      bounds: { r: [0.0, null] },
      display: [0, 1],
      x0: 0.2, y0: -1.5, dt: 0.01, tMax: 5.0,
    },
    {
      name: 'WilsonCowan',
      params: PARAMS_WC,
      ranges: [[-0.2, 1.0], [-0.2, 1.0]],
      bounds: { E: [0.0, 1.0], I: [0.0, 1.0] },
      display: [0, 1],
      x0: 0.2, y0: 0.2, dt: 0.1, tMax: 20.0,
    },
    {
      name: 'JansenRit',
      params: PARAMS_JR,
      ranges: [[-0.5, 1.5], [-5, 25], [-5, 25], [-1, 1], [-10, 10], [-10, 10]],
      bounds: {},
      display: [0, 3],
      x0: 0.05, y0: 0.0, dt: 0.2, tMax: 40.0,
    },
    {
      name: 'ZerlautAdaptationFirstOrder',
      params: PARAMS_ZERLAUT1,
      ranges: [[0.0, 0.05], [0.0, 0.05], [0.0, 20.0], [-1.0, 1.0], [-1.0, 1.0]],
      bounds: { E: [0.0, null], I: [0.0, null] },
      display: [0, 1],
      x0: 0.002, y0: 0.005, dt: 0.5, tMax: 40.0,
    },
  ];

  // Warmup once so V8 JIT tier-up is settled before frame timing assertions
  {
    const shMeta = modelsByName.SupHopf;
    const shSpec = makeTvbSpec(shMeta, PARAMS_SUPHOPF, [[-2, 2], [-2, 2]], {}, [0, 1]);
    computeExperiment(createMockModel({
      model_name: 'SupHopf', model_spec: shSpec,
      params: { a: -0.5, omega: 1.0 }, state_names: [...shMeta.svar_names],
      xlim: [-2, 2], ylim: [-2, 2], x0: 0.4, y0: -0.3, dt: 0.05, t_max: 10.0,
    }));
  }

  for (const c of cases) {
    const meta = modelsByName[c.name];
    const spec = makeTvbSpec(meta, c.params, c.ranges, c.bounds, c.display);
    const paramsObj = Object.fromEntries(meta.parm_names.map((p, i) => [p, c.params[i]]));
    const model = createMockModel({
      model_name: c.name,
      model_spec: spec,
      params: paramsObj,
      state_names: [...meta.svar_names],
      display: c.display,
      xlim: c.ranges[c.display[0]],
      ylim: c.ranges[c.display[1]],
      x0: c.x0,
      y0: c.y0,
      dt: c.dt,
      t_max: c.tMax,
    });

    const t0 = performance.now();
    const def = computeExperiment(model);
    const elapsedMs = performance.now() - t0;

    assert.equal(def.isTvbWasm, true);
    const vf = model.get('vector_field');
    const ncX = model.get('nullcline_x');
    const ncY = model.get('nullcline_y');
    const fps = model.get('fixed_points');
    const traj = model.get('trajectory');

    assert.equal(vf.length, 144, `${c.name}: expected 12x12 vector field`);
    assert.ok(vf.every((row) => row.every(Number.isFinite)), `${c.name}: non-finite vector field`);
    assert.ok(ncX.length > 0 && ncY.length > 0, `${c.name}: expected non-empty nullclines`);
    assert.ok(ncX.every((p) => p.every(Number.isFinite)), `${c.name}: non-finite ncX`);
    assert.ok(ncY.every((p) => p.every(Number.isFinite)), `${c.name}: non-finite ncY`);
    assert.ok(traj.length > 10, `${c.name}: expected trajectory points`);
    assert.ok(traj.every((row) => row.length === meta.n_svar + 1 && row.every(Number.isFinite)),
      `${c.name}: non-finite trajectory`);
    assert.ok(Array.isArray(fps), `${c.name}: fixed_points must be array`);
    if (c.name === 'JansenRit' || c.name === 'ZerlautAdaptationFirstOrder') {
      assert.ok(
        elapsedMs < 10.0,
        `${c.name}: computeExperiment took ${elapsedMs.toFixed(2)} ms (expected < 10 ms via in-WASM 2D fixed-point solver)`
      );
    }

    // Verify full N-D steady-state finder uses native WASM Dual<double> Newton
    const steady = findSteadyStateND(def, paramsObj);
    assert.equal(steady.converged, true, `${c.name}: findSteadyStateND did not converge (res=${steady.residual})`);
    assert.equal(steady.u.length, meta.n_svar);

    console.log(
      `  [ui-wasm] ${c.name.padEnd(28)} computeExperiment: ${elapsedMs.toFixed(2)} ms ` +
      `(ncX=${ncX.length}, ncY=${ncY.length}, fps=${fps.length}, traj=${traj.length})`
    );
  }
});

test('Custom string ODE (tvb_model_id=-1) succeeds in Nerdamer/JS fallback', () => {
  const customSpec = {
    name: 'VanDerPol',
    tvb_model_id: -1,
    tvb_model_name: null,
    param_order: ['mu'],
    state_vars: {
      x: { default: 0.5, range: [-3, 3] },
      y: { default: 0.0, range: [-3, 3] },
    },
    parameters: {
      mu: { default: 1.0, range: [0.1, 4.0], step: 0.05 },
    },
    equations: {
      x: 'y',
      y: 'mu * (1 - x**2) * y - x',
    },
    display: [0, 1],
    custom_functions: {},
    integrator: 'rk4',
    noise_per_var: null,
  };
  const model = createMockModel({
    model_name: 'custom',
    model_spec: customSpec,
    params: { mu: 1.0 },
    state_names: ['x', 'y'],
    xlim: [-3, 3],
    ylim: [-3, 3],
    x0: 0.5,
    y0: 0.0,
    dt: 0.05,
    t_max: 15.0,
  });

  const def = computeExperiment(model);
  assert.equal(def.isTvbWasm, false);
  assert.equal(model.get('vector_field').length, 144);
  assert.ok(model.get('nullcline_x').length > 0 && model.get('nullcline_y').length > 0);
  assert.ok(model.get('fixed_points').length >= 1, 'Expected unstable origin fixed point');
  assert.ok(model.get('trajectory').length > 20);
});

test('controller.commit debounces save_changes during slider drag and flushes cleanly', async () => {
  const model = createMockModel({
    model_name: 'fitzhugh_nagumo',
    params: { a: 0.7, b: 0.8, epsilon: 0.08, I: 0.5 },
    state_names: ['v', 'w'],
    xlim: [-3, 3],
    ylim: [-1.5, 2.0],
  });
  const ctrl = acquireExperiment(model);
  model.resetSaveCalls();

  // Rapid debounced commits simulating 60 FPS slider dragging
  for (let k = 0; k < 5; k++) {
    ctrl.commit({ params: { a: 0.7, b: 0.8, epsilon: 0.08, I: 0.5 + 0.05 * k } }, { syncMode: 'debounced' });
  }
  assert.equal(model.saveCalls, 0, 'Debounced slider drag should not synchronously flood save_changes');
  // Local state & trajectory updated immediately at 60 FPS
  assert.ok(Math.abs(model.get('params').I - 0.7) < 1e-12);

  // Explicit flush (e.g. pointerup / change) fires save_changes once
  ctrl.flushSync();
  assert.equal(model.saveCalls, 1, 'flushSync should emit a single coalesced save_changes');
  ctrl.release();
});

test('tvb_dyn_worker.js handles TVB WASM (SupHopf EP+HB->LC, MPR 1D LP + 2D CP) & custom JS FHN', async () => {
  const worker = createWorkerHarness();
  const wasmBytes = new Uint8Array(fs.readFileSync(path.join(STATIC_DIR, 'tvb_dyn_core.wasm')));
  const initReply = await worker.sendAndWait({ type: 'init', wasmBytes });
  assert.equal(initReply.type, 'ready');

  // 1. SupHopf TVB WASM: EP -> HB at a ~ 0, then HB -> LC with period ~ 2*pi
  const shMeta = modelsByName.SupHopf;
  const shSpec = makeTvbSpec(shMeta, [-0.5, 1.0], [[-2, 2], [-2, 2]]);
  const shEp = await worker.sendAndWait({
    type: 'run',
    jobId: 1,
    model: { model_name: 'SupHopf', model_spec: shSpec, params: { a: -0.5, omega: 1.0 } },
    continuation: {
      ips: 1, isw: 1, activeParams: ['a'],
      rl0: -1.0, rl1: 1.0, ds: 0.05, dsmin: 1e-4, dsmax: 0.1, nmx: 100, npr: 100,
      stpnt: { u: [0.0, 0.0], par: [-0.5] },
    },
  });
  assert.equal(shEp.type, 'result', `SupHopf EP error: ${shEp.message}`);
  const shHb = shEp.specialPoints.find((sp) => sp.ty === 'HB');
  assert.ok(shHb, 'SupHopf worker EP did not find HB');
  assert.ok(Math.abs(shHb.p) < 1e-4, `Expected SupHopf HB at a=0, got ${shHb.p}`);
  assert.equal(shHb.can_switch_lc, true);

  const shLc = await worker.sendAndWait({
    type: 'run',
    jobId: 2,
    model: { model_name: 'SupHopf', model_spec: shSpec, params: { a: -0.5, omega: 1.0 } },
    continuation: {
      ips: 2, isw: 1, irs: shHb.lab, restartSp: shHb.restartSp, activeParams: ['a'],
      rl0: -0.5, rl1: 1.5, ds: 0.05, dsmin: 1e-4, dsmax: 0.2, nmx: 120, npr: 120, ntst: 30, ncol: 4,
    },
  });
  assert.equal(shLc.type, 'result', `SupHopf LC error: ${shLc.message}`);
  assert.ok(shLc.branch.length >= 10);
  const lastShLc = shLc.branch[shLc.branch.length - 1];
  assert.ok(Math.abs(lastShLc.period - 2 * Math.PI) < 1e-3, `Expected period ~ 2*pi, got ${lastShLc.period}`);
  assert.ok(Array.isArray(lastShLc.u_max) && Array.isArray(lastShLc.u_min));

  // 2. MontbrioPazoRoxin TVB WASM: 1D EP (LP1, LP2) + 2D LP -> CP cusp
  const mprMeta = modelsByName.MontbrioPazoRoxin;
  const mprStartVec = [1.0, 1.0, -8.0, 15.0, 0.0, 1.0, 0.0];
  const mprSpec = makeTvbSpec(mprMeta, mprStartVec, [[0.0, 5.0], [-10.0, 2.0]], { r: [0.0, null] });
  const mprParams = Object.fromEntries(mprMeta.parm_names.map((p, i) => [p, mprStartVec[i]]));
  // Seed lower steady state using WASM via findSteadyStateND
  const mprDef = computeExperiment(createMockModel({
    model_name: 'MontbrioPazoRoxin', model_spec: mprSpec, params: mprParams,
    state_names: ['r', 'V'], xlim: [0.01, 5.0], ylim: [-10.0, 2.0], x0: 0.1, y0: -3.0, dt: 0.01, t_max: 2.0,
  }));
  const mprSeed = findSteadyStateND(mprDef, mprParams, [0.1, -3.0]);
  assert.equal(mprSeed.converged, true);

  const mprEp = await worker.sendAndWait({
    type: 'run',
    jobId: 3,
    model: { model_name: 'MontbrioPazoRoxin', model_spec: mprSpec, params: mprParams },
    continuation: {
      ips: 1, isw: 1, activeParams: ['eta'],
      rl0: -10.0, rl1: 2.0, ds: 0.05, dsmin: 1e-5, dsmax: 0.2, nmx: 400, npr: 400,
      stpnt: { u: mprSeed.u, par: [-8.0] },
    },
  });
  assert.equal(mprEp.type, 'result', `MPR EP error: ${mprEp.message}`);
  const lps = mprEp.specialPoints.filter((sp) => sp.ty === 'LP').sort((a, b) => a.p - b.p);
  assert.equal(lps.length, 2, `Expected 2 LPs on MPR 1D EP, got ${lps.length}`);
  assert.ok(Math.abs(lps[0].p - (-5.74353)) < 1e-2);
  assert.ok(Math.abs(lps[1].p - (-3.13613)) < 1e-2);

  let cp = null;
  for (const ds of [-0.05, 0.05]) {
    const lp2d = await worker.sendAndWait({
      type: 'run',
      jobId: ds < 0 ? 4 : 5,
      model: { model_name: 'MontbrioPazoRoxin', model_spec: mprSpec, params: mprParams },
      continuation: {
        ips: 1, isw: 2, irs: lps[0].lab, restartSp: lps[0].restartSp,
        activeParams: ['eta', 'J'],
        rl0: -10.0, rl1: 2.0, ds, dsmin: 1e-5, dsmax: 0.2, nmx: 500, npr: 500,
      },
    });
    assert.equal(lp2d.type, 'result', `MPR 2D LP error: ${lp2d.message}`);
    const found = lp2d.specialPoints.find((sp) => sp.ty === 'CP');
    if (found) { cp = found; break; }
  }
  assert.ok(cp, 'MPR 2D LP continuation in worker did not detect CP cusp');
  assert.ok(Math.abs(cp.p - (-1.732)) < 0.05);
  assert.ok(Math.abs(cp.p2 - 7.796) < 0.1);

  // 3. Custom JS ODE (FitzHugh-Nagumo via pre-lowered js_equations, ZERO Nerdamer in worker): EP + HB -> LC
  const workerBundleBytes = fs.statSync(path.join(STATIC_DIR, 'tvb_dyn_worker.js')).size;
  assert.ok(workerBundleBytes < 150_000, `Expected stripped tvb_dyn_worker.js < 150 KB, got ${workerBundleBytes} B`);

  const fhnSpec = {
    name: 'CustomFHN',
    tvb_model_id: -1,
    tvb_model_name: null,
    state_vars: { v: { default: 0, range: [-3, 3] }, w: { default: 0, range: [-2, 2] } },
    parameters: {
      a: { default: 0.7, range: [-1, 2], step: 0.01 },
      b: { default: 0.8, range: [0, 2], step: 0.01 },
      eps: { default: 0.08, range: [0.001, 1], step: 0.005 },
      I: { default: 0.0, range: [-0.5, 2.0], step: 0.01 },
    },
    equations: {
      v: 'v - v**3 / 3 - w + I',
      w: 'eps * (v + a - b * w)',
    },
    js_equations: {
      v: '(v - (Math.pow(v, 3) / 3) - w + I)',
      w: '(eps * (v + a - (b * w)))',
    },
    display: [0, 1],
    custom_functions: {},
    integrator: 'rk4',
    noise_per_var: null,
  };
  const v0 = -1.1994080352354286;
  const w0 = (v0 + 0.7) / 0.8;
  const fhnEp = await worker.sendAndWait({
    type: 'run',
    jobId: 6,
    model: { model_name: 'custom', model_spec: fhnSpec, params: { a: 0.7, b: 0.8, eps: 0.08, I: 0.0 } },
    continuation: {
      ips: 1, isw: 1, activeParams: ['I'],
      rl0: -0.5, rl1: 2.0, ds: 0.02, dsmin: 1e-5, dsmax: 0.1, nmx: 300, npr: 300,
      stpnt: { u: [v0, w0], par: [0.0] },
    },
  });
  assert.equal(fhnEp.type, 'result', `Custom FHN EP error: ${fhnEp.message}`);
  const fhnHb = fhnEp.specialPoints.find((sp) => sp.ty === 'HB');
  assert.ok(fhnHb, 'Custom FHN worker EP did not detect HB');

  const fhnLc = await worker.sendAndWait({
    type: 'run',
    jobId: 7,
    model: { model_name: 'custom', model_spec: fhnSpec, params: { a: 0.7, b: 0.8, eps: 0.08, I: 0.0 } },
    continuation: {
      ips: 2, isw: 1, irs: fhnHb.lab, restartSp: fhnHb.restartSp, activeParams: ['I'],
      rl0: 0.0, rl1: 2.0, ds: 0.05, dsmin: 1e-5, dsmax: 0.2, nmx: 100, npr: 100, ntst: 30, ncol: 4,
    },
  });
  assert.equal(fhnLc.type, 'result', `Custom FHN LC error: ${fhnLc.message}`);
  assert.ok(fhnLc.branch.length >= 10, `Expected >= 10 custom FHN LC pts, got ${fhnLc.branch.length}`);
  assert.ok(fhnLc.branch[fhnLc.branch.length - 1].period > 1.0);

  // 4. Nerdamer main-thread lowering (editor spec without js_equations) -> worker continuation
  const editorSpec = { ...fhnSpec };
  delete editorSpec.js_equations;
  const loweredSpec = lowerSpecToJsEquations(editorSpec);
  assert.ok(loweredSpec.js_equations && typeof loweredSpec.js_equations.v === 'string');
  const loweredEp = await worker.sendAndWait({
    type: 'run',
    jobId: 8,
    model: { model_name: 'custom', model_spec: loweredSpec, params: { a: 0.7, b: 0.8, eps: 0.08, I: 0.0 } },
    continuation: {
      ips: 1, isw: 1, activeParams: ['I'],
      rl0: -0.5, rl1: 2.0, ds: 0.02, dsmin: 1e-5, dsmax: 0.1, nmx: 300, npr: 300,
      stpnt: { u: [v0, w0], par: [0.0] },
    },
  });
  assert.equal(loweredEp.type, 'result', `Lowered editor FHN EP error: ${loweredEp.message}`);
  assert.ok(loweredEp.specialPoints.some((sp) => sp.ty === 'HB'));

  console.log(
    `  [worker] size=${(workerBundleBytes / 1024).toFixed(1)} KB; ` +
    `SupHopf LC (T=${lastShLc.period.toFixed(5)}), MPR CP (eta=${cp.p.toFixed(4)}, J=${cp.p2.toFixed(4)}), ` +
    `Custom FHN HB (I=${fhnHb.p.toFixed(4)}) -> LC (${fhnLc.branch.length} pts)`
  );
});

test('non-zero local_coupling shifts UI-thread WASM derivatives, fixed points, and worker continuation identically', async () => {
  const linMeta = modelsByName.Linear;
  // Linear: dV/dt = gamma * V + c_0 + lc_0
  const linSpec = makeTvbSpec(linMeta, [-2.0], [[-5.0, 5.0]], {}, [0]);
  linSpec.coupling = [0.0];
  linSpec.local_coupling = [3.0];

  const model = createMockModel({
    model_name: 'Linear',
    model_spec: linSpec,
    params: { gamma: -2.0 },
    state_names: ['V'],
    display: [0],
    xlim: [-5.0, 5.0],
    ylim: [-1.0, 1.0],
    x0: 0.0,
    y0: 0.0,
    dt: 0.05,
    t_max: 6.0,
  });

  const def = computeExperiment(model);
  // Derivative at V = 1.0: -2 * 1 + 0 + 3 = +1.0
  const dVal = def.f(0, [1.0], { gamma: -2.0 });
  assert.ok(Math.abs(dVal[0] - 1.0) < 1e-12, `Expected dV/dt=1.0 with lc=[3], got ${dVal[0]}`);

  // Fixed point at V = 1.5
  const fps = model.get('fixed_points');
  assert.equal(fps.length, 1, `Expected 1 shifted fixed point, got ${JSON.stringify(fps)}`);
  assert.ok(Math.abs(fps[0][0] - 1.5) < 1e-9, `Expected fp at 1.5, got ${fps[0][0]}`);
  assert.equal(fps[0][2], 'stable_node');

  // Trajectory converges to V = 1.5
  const traj = model.get('trajectory');
  assert.ok(Math.abs(traj[traj.length - 1][1] - 1.5) < 1e-3);

  // Full N-D steady-state finder agrees
  const steady = findSteadyStateND(def, { gamma: -2.0 });
  assert.equal(steady.converged, true);
  assert.ok(Math.abs(steady.u[0] - 1.5) < 1e-9);

  // Worker continuation with same local_coupling matches V = -3 / gamma
  const worker = createWorkerHarness();
  const wasmBytes = new Uint8Array(fs.readFileSync(path.join(STATIC_DIR, 'tvb_dyn_core.wasm')));
  assert.equal((await worker.sendAndWait({ type: 'init', wasmBytes })).type, 'ready');
  const ep = await worker.sendAndWait({
    type: 'run',
    jobId: 1,
    model: { model_name: 'Linear', model_spec: linSpec, params: { gamma: -2.0 } },
    continuation: {
      ips: 1, isw: 1, activeParams: ['gamma'],
      rl0: -4.0, rl1: -0.5, ds: 0.1, dsmin: 1e-4, dsmax: 0.2, nmx: 40, npr: 40,
      stpnt: { u: steady.u, par: [-2.0] },
    },
  });
  assert.equal(ep.type, 'result', `Linear local_coupling continuation failed: ${ep.message}`);
  assert.ok(ep.branch.length >= 5);
  for (const pt of ep.branch) {
    const expectedV = -3.0 / pt.p;
    assert.ok(Math.abs(pt.u[0] - expectedV) < 1e-5, `At gamma=${pt.p}, expected V=${expectedV}, got ${pt.u[0]}`);
  }
});

test('compileModelSpec strictly rejects malicious and reserved JS identifiers', async () => {
  const badNames = [
    'a = alert(1)',
    'x; process.exit(1)',
    'constructor',
    '__proto__',
    'prototype',
    'globalThis',
    'window',
    'eval',
    'Function',
    'return',
    '1invalid',
    '',
  ];

  for (const bad of badNames) {
    assert.equal(isSafeIdentifier(bad), false, `Expected isSafeIdentifier(${JSON.stringify(bad)}) === false`);
    // Bad state_var name
    assert.throws(() => compileModelSpec({
      name: 'bad_sv',
      state_vars: { [bad]: { default: 0, range: [-1, 1] } },
      parameters: {},
      equations: { [bad]: '0' },
      js_equations: { [bad]: '0' },
    }), /Invalid or unsafe/i);

    // Bad parameter name
    assert.throws(() => compileModelSpec({
      name: 'bad_param',
      state_vars: { x: { default: 0, range: [-1, 1] } },
      parameters: { [bad]: { default: 0, range: [-1, 1], step: 0.1 } },
      equations: { x: 'x' },
      js_equations: { x: 'x' },
    }), /Invalid or unsafe/i);

    // Bad custom_functions name
    assert.throws(() => compileModelSpec({
      name: 'bad_cf',
      state_vars: { x: { default: 0, range: [-1, 1] } },
      parameters: {},
      equations: { x: 'x' },
      js_equations: { x: 'x' },
      custom_functions: { [bad]: { vars: ['u'], expr: 'u' } },
    }), /Invalid or unsafe/i);

    // Bad custom_functions arg name
    assert.throws(() => compileModelSpec({
      name: 'bad_cf_arg',
      state_vars: { x: { default: 0, range: [-1, 1] } },
      parameters: {},
      equations: { x: 'x' },
      js_equations: { x: 'x' },
      custom_functions: { myfn: { vars: [bad], expr: '1' } },
    }), /Invalid or unsafe/i);
  }

  // Worker also rejects malicious identifiers in js_equations path
  const worker = createWorkerHarness();
  const wasmBytes = new Uint8Array(fs.readFileSync(path.join(STATIC_DIR, 'tvb_dyn_core.wasm')));
  await worker.sendAndWait({ type: 'init', wasmBytes });
  const badReply = await worker.sendAndWait({
    type: 'run',
    jobId: 99,
    model: {
      model_name: 'custom',
      model_spec: {
        name: 'evil',
        tvb_model_id: -1,
        state_vars: { 'x = alert(1)': { default: 0, range: [-1, 1] } },
        parameters: { a: { default: 1, range: [0, 2], step: 0.1 } },
        js_equations: { 'x = alert(1)': '0' },
      },
      params: { a: 1 },
    },
    continuation: { ips: 1, isw: 1, activeParams: ['a'], rl0: 0, rl1: 2, stpnt: { u: [0], par: [1] } },
  });
  assert.equal(badReply.type, 'error');
  assert.match(badReply.message, /Invalid or unsafe/i);
});

test('tvb-docs hydrate.js mock proxy fails fast (no 15s hang) & Tier 1b __TVB_DYN_BASE_URL__ resolves cleanly', async () => {
  // Simulate tvb-docs hydrate.js proxy: has no-op send()/on(), no _isMock, no comm/widget_manager
  const hydrateProxy = {
    get: () => '',
    on() {},
    off() {},
    send() {},
  };
  assert.equal(hasLiveJupyterComm(hydrateProxy), false);

  const t0 = performance.now();
  await assert.rejects(
    () => resolveDynAssets(hydrateProxy),
    /TVB dynamics WASM assets are unavailable/,
  );
  const elapsedMs = performance.now() - t0;
  assert.ok(elapsedMs < 200, `Expected fast fail on hydrate proxy, took ${elapsedMs.toFixed(1)} ms`);

  // Tier 1b static sibling fallback via globalThis.__TVB_DYN_BASE_URL__
  globalThis.__TVB_DYN_BASE_URL__ = 'https://docs.example.org/assets/phase_plane';
  try {
    const resolved = await resolveDynAssets(hydrateProxy);
    assert.equal(resolved.wasmUrl, 'https://docs.example.org/assets/phase_plane/tvb_dyn_core.wasm');
    assert.equal(resolved.workerUrl, 'https://docs.example.org/assets/phase_plane/tvb_dyn_worker.js');
    assert.equal(resolved.coreMjsUrl, 'https://docs.example.org/assets/phase_plane/tvb_dyn_core.mjs');
  } finally {
    delete globalThis.__TVB_DYN_BASE_URL__;
  }

  // Live Jupyter comm check accepts models with comm or widget_manager, and aborts cleanly on release
  const listenersA = [];
  const liveModelA = {
    comm: {},
    get: () => '',
    on(ev, cb) { if (ev === 'msg:custom') listenersA.push(cb); },
    off(ev, cb) {
      const idx = listenersA.indexOf(cb);
      if (idx >= 0) listenersA.splice(idx, 1);
    },
    send() {},
  };
  assert.equal(hasLiveJupyterComm(liveModelA), true);
  const pendingA = resolveDynAssets(liveModelA);
  // Release model A before kernel responds
  abortPendingDynAssetRequest(liveModelA);
  await assert.rejects(() => pendingA, /aborted/i);
  assert.equal(listenersA.length, 0, 'Expected msg:custom listener detached on abort');
  revokeDynAssetUrls();
});

test('controller.release() terminates idle live Worker & cancel() during worker startup leaks zero workers', async () => {
  const OrigWorker = globalThis.Worker;
  const spawned = [];

  class FakeWorker {
    constructor(url) {
      this.url = url;
      this.terminated = false;
      this._listeners = { message: [], error: [] };
      this._onPost = null;
      spawned.push(this);
    }
    addEventListener(type, fn) { (this._listeners[type] ||= []).push(fn); }
    removeEventListener(type, fn) {
      this._listeners[type] = (this._listeners[type] || []).filter((f) => f !== fn);
    }
    _emit(type, payload) {
      if (this.terminated) return;
      for (const fn of [...(this._listeners[type] || [])]) fn({ data: payload });
    }
    postMessage(msg) {
      if (FakeWorker.onPost) FakeWorker.onPost(this, msg);
    }
    terminate() {
      this.terminated = true;
    }
  }

  globalThis.Worker = FakeWorker;
  try {
    // Part A: controller.release() must terminate an idle worker after a COMPLETED continuation
    FakeWorker.onPost = (w, msg) => {
      if (msg.type === 'init') {
        setTimeout(() => w._emit('message', { type: 'ready' }), 0);
      } else if (msg.type === 'run') {
        setTimeout(() => w._emit('message', {
          type: 'result',
          jobId: msg.jobId,
          branch: [{ p: -0.5, u: [0, 0], stable: true }],
          specialPoints: [],
          restartHandles: {},
          elapsedMs: 1,
        }), 0);
      }
    };

    const shMeta = modelsByName.SupHopf;
    const shSpec = makeTvbSpec(shMeta, PARAMS_SUPHOPF, [[-2, 2], [-2, 2]]);
    const model = createMockModel({
      model_name: 'SupHopf',
      model_spec: shSpec,
      params: { a: -0.5, omega: 1.0 },
      state_names: ['x', 'y'],
      xlim: [-2, 2],
      ylim: [-2, 2],
      wasm_url: 'http://localhost/tvb_dyn_core.wasm',
      worker_url: 'http://localhost/tvb_dyn_worker.js',
    });
    const ctrl = acquireExperiment(model);
    const res = await ctrl.startEquilibriumContinuation({ param1: 'a', range: [-1, 1] });
    assert.ok(res && res.branch, 'Expected continuation to complete');
    assert.equal(model.get('bifurcation_running'), false);
    assert.equal(spawned.length, 1);
    assert.equal(spawned[0].terminated, false, 'Worker should remain warm until release');

    ctrl.release();
    assert.equal(spawned[0].terminated, true, 'controller.release() must terminate idle Worker');

    // Part B: cancel() during worker startup (before 'ready') must not leak a worker
    spawned.length = 0;
    let triggerDelayedReady = null;
    FakeWorker.onPost = (w, msg) => {
      if (msg.type === 'init') {
        triggerDelayedReady = () => w._emit('message', { type: 'ready' });
      }
    };

    const client = createDynWorkerClient(model);
    const runPromise = client.run({ model: { model_name: 'SupHopf' }, continuation: {} });
    // Wait a tick for Worker to be constructed and 'init' posted
    await new Promise((r) => setTimeout(r, 15));
    assert.equal(spawned.length, 1);
    client.cancel();
    await assert.rejects(() => runPromise, /cancelled/i);
    assert.equal(spawned[0].terminated, true, 'Worker created before cancel() must be terminated');
    // Firing stale ready callback must be a no-op
    if (triggerDelayedReady) triggerDelayedReady();

    // Subsequent run starts a fresh worker cleanly
    FakeWorker.onPost = (w, msg) => {
      if (msg.type === 'init') setTimeout(() => w._emit('message', { type: 'ready' }), 0);
      if (msg.type === 'run') setTimeout(() => w._emit('message', {
        type: 'result', jobId: msg.jobId, branch: [], specialPoints: [], restartHandles: {}, elapsedMs: 1,
      }), 0);
    };
    const res2 = await client.run({ model: { model_name: 'SupHopf' }, continuation: {} });
    assert.deepEqual(res2.branch, []);
    assert.equal(spawned.length, 2);
    assert.equal(spawned[1].terminated, false);
    client.cancel();
    assert.equal(spawned[1].terminated, true);
  } finally {
    globalThis.Worker = OrigWorker;
    revokeDynAssetUrls();
  }
});

test('inverted bounds (lo > hi) return [] safely without crashing', () => {
  const shMeta = modelsByName.SupHopf;
  const shSpec = makeTvbSpec(shMeta, PARAMS_SUPHOPF, [[-2, 2], [-2, 2]]);
  const model = createMockModel({
    model_name: 'SupHopf',
    model_spec: shSpec,
    params: { a: -0.5, omega: 1.0 },
    state_names: ['x', 'y'],
    display: [0, 1],
    xlim: [2, -2], // inverted!
    ylim: [-2, 2],
    x0: 0.1,
    y0: 0.1,
    dt: 0.05,
    t_max: 2.0,
  });

  computeExperiment(model);
  assert.deepEqual(model.get('fixed_points'), []);

  // Also test inverted state_vars range / bounds in findSteadyStateND
  const invertedSpec = makeTvbSpec(shMeta, PARAMS_SUPHOPF, [[5, -5], [-2, 2]], { x: [3, -3] });
  const invDef = compileModelSpec(invertedSpec);
  const steady = findSteadyStateND(invDef, { a: -0.5, omega: 1.0 });
  assert.equal(typeof steady.converged, 'boolean');
});

test('WASM load failure persists in controller.error across slider drags (no error wipe or retry spam)', async () => {
  const savedWasm = getUiWasm();
  setUiWasmModule(null);
  try {
    const shMeta = modelsByName.SupHopf;
    const shSpec = makeTvbSpec(shMeta, PARAMS_SUPHOPF, [[-2, 2], [-2, 2]]);
    const model = createMockModel({
      model_name: 'SupHopf',
      model_spec: shSpec,
      params: { a: -0.5, omega: 1.0 },
      state_names: ['x', 'y'],
      xlim: [-2, 2],
      ylim: [-2, 2],
      // No wasm_url, no embedded assets, _isMock=true -> ensureUiWasm rejects fast
    });
    const ctrl = acquireExperiment(model);
    await new Promise((r) => setTimeout(r, 20));
    assert.ok(ctrl.error instanceof Error, 'Expected WASM load failure in controller.error');

    // Dragging a slider must NOT wipe controller.error back to null
    ctrl.commit({ params: { a: -0.3, omega: 1.0 } }, { syncMode: 'debounced' });
    assert.ok(ctrl.error instanceof Error, 'Slider drag must preserve wasmError on TVB WASM model');
    ctrl.release();
  } finally {
    setUiWasmModule(savedWasm);
  }
});

test('NeuralODE UI-thread WASM switching between distinct models, n_parm=0, and missing payload guard', () => {
  const makeNodeSpec = (w10, w11) => ({
    name: 'NeuralODE',
    tvb_model_id: 13,
    tvb_model_name: 'NeuralODE',
    param_order: [],
    coupling: null,
    local_coupling: null,
    n_modes: 1,
    state_vars: {
      x: { default: 0, range: [-1.5, 1.5] },
      y: { default: 0, range: [-1.5, 1.5] },
    },
    parameters: {},
    bounds: {},
    equations: {},
    display: [0, 1],
    custom_functions: {},
    integrator: 'rk4',
    noise_per_var: null,
    neural_ode: {
      n_svar: 2,
      n_cvar: 0,
      n_lc: 0,
      n_parm: 0,
      n_modes: 1,
      hidden_dims: [2],
      activation: 'tanh',
      leaky_slope: 0.01,
      parm_names: [],
      weights: [
        1, 0,
        0, 1,
        0, 0,
        w10, 0,
        0, w11,
        0, 0,
      ],
    },
  });

  const specA = makeNodeSpec(-2, -3);
  const specB = makeNodeSpec(-5, -1);
  const defA = compileModelSpec(specA);
  const defB = compileModelSpec(specB);

  const fA1 = defA.f(0, [0.5, 0.5], {});
  assert.ok(Math.abs(fA1[0] - (-2 * Math.tanh(0.5))) < 1e-12);
  assert.ok(Math.abs(fA1[1] - (-3 * Math.tanh(0.5))) < 1e-12);

  // Switch to specB on the same shared UI-thread WASM instance
  const fB = defB.f(0, [0.5, 0.5], {});
  assert.ok(Math.abs(fB[0] - (-5 * Math.tanh(0.5))) < 1e-12);
  assert.ok(Math.abs(fB[1] - (-1 * Math.tanh(0.5))) < 1e-12);

  // Switch back to specA and run computeExperiment
  const modelA = createMockModel({
    model_name: 'NeuralODE',
    model_spec: specA,
    params: {},
    state_names: ['x', 'y'],
    display: [0, 1],
    xlim: [-1.5, 1.5],
    ylim: [-1.5, 1.5],
    x0: 0.5,
    y0: -0.5,
    dt: 0.05,
    t_max: 2.0,
  });
  computeExperiment(modelA);
  assert.equal(modelA.get('fixed_points').length, 1);
  assert.ok(Math.abs(modelA.get('fixed_points')[0][0]) < 1e-6);

  // Missing neural_ode payload on tvb_model_id=13 must throw loudly instead of evaluating stale model
  const badSpec = { ...specA };
  delete badSpec.neural_ode;
  const badDef = compileModelSpec(badSpec);
  assert.throws(() => badDef.f(0, [0.5, 0.5], {}), /missing neural_ode payload/);
});
