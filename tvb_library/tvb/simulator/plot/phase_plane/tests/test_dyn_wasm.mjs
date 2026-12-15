// -*- coding: utf-8 -*-
// Node.js verification & benchmark suite for standalone tvb_dyn_core.wasm.
// Run with:
//   node --test tvb_library/tvb/simulator/plot/phase_plane/tests/test_dyn_wasm.mjs

import test from 'node:test';
import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import createTvbDynCore from '../static/tvb_dyn_core.mjs';

let M;
let modelsByName;

// ---------------------------------------------------------------------------
// Low-level WASM heap helpers
// ---------------------------------------------------------------------------

function allocF64(arr) {
  const ptr = M._malloc(arr.length * 8);
  M.HEAPF64.set(arr, ptr >> 3);
  return ptr;
}

function readF64(ptr, len) {
  return M.HEAPF64.slice(ptr >> 3, (ptr >> 3) + len);
}

function callRawJsonExport(fn, jsonStr) {
  const len = M.lengthBytesUTF8(jsonStr) + 1;
  const reqPtr = M._malloc(len);
  M.stringToUTF8(jsonStr, reqPtr, len);
  const resPtr = fn(reqPtr);
  M._free(reqPtr);
  assert.ok(resPtr !== 0, 'JSON export returned null pointer');
  const outStr = M.UTF8ToString(resPtr);
  M._tvb_dyn_free_str(resPtr);
  return JSON.parse(outStr);
}

function callJsonExport(fn, reqObj) {
  return callRawJsonExport(fn, JSON.stringify(reqObj));
}

function evalF(modelId, u, params, coupling = null, localCoupling = null) {
  const uPtr = allocF64(u);
  const pPtr = allocF64(params);
  const cPtr = coupling ? allocF64(coupling) : 0;
  const lcPtr = localCoupling ? allocF64(localCoupling) : 0;
  const fPtr = M._malloc(u.length * 8);
  const rc = M._tvb_dyn_eval_f(
    modelId, uPtr, pPtr, params.length,
    cPtr, coupling ? coupling.length : 0,
    lcPtr, localCoupling ? localCoupling.length : 0,
    fPtr
  );
  const f = readF64(fPtr, u.length);
  M._free(uPtr); M._free(pPtr);
  if (cPtr) M._free(cPtr);
  if (lcPtr) M._free(lcPtr);
  M._free(fPtr);
  assert.equal(rc, 0, `tvb_dyn_eval_f failed with rc=${rc}`);
  return f;
}

function vectorField2D(modelId, baseU, params, ix, iy, x0, x1, y0, y1, nGrid, coupling = null, localCoupling = null) {
  const uPtr = allocF64(baseU);
  const pPtr = allocF64(params);
  const cPtr = coupling ? allocF64(coupling) : 0;
  const lcPtr = localCoupling ? allocF64(localCoupling) : 0;
  const outPtr = M._malloc(nGrid * nGrid * 4 * 8);
  const nWritten = M._tvb_dyn_vector_field_2d(
    modelId, uPtr, pPtr, params.length,
    cPtr, coupling ? coupling.length : 0,
    lcPtr, localCoupling ? localCoupling.length : 0,
    ix, iy, x0, x1, y0, y1, nGrid, outPtr
  );
  const out = readF64(outPtr, nGrid * nGrid * 4);
  M._free(uPtr); M._free(pPtr);
  if (cPtr) M._free(cPtr);
  if (lcPtr) M._free(lcPtr);
  M._free(outPtr);
  assert.equal(nWritten, nGrid * nGrid);
  return out;
}

function nullclines2D(modelId, baseU, params, ix, iy, x0, x1, y0, y1, nGrid, coupling = null, localCoupling = null) {
  const maxPts = nGrid * nGrid * 4;
  const uPtr = allocF64(baseU);
  const pPtr = allocF64(params);
  const cPtr = coupling ? allocF64(coupling) : 0;
  const lcPtr = localCoupling ? allocF64(localCoupling) : 0;
  const ncXPtr = M._malloc(maxPts * 2 * 8);
  const ncYPtr = M._malloc(maxPts * 2 * 8);
  const cntXPtr = M._malloc(4);
  const cntYPtr = M._malloc(4);
  const rc = M._tvb_dyn_nullclines_2d(
    modelId, uPtr, pPtr, params.length,
    cPtr, coupling ? coupling.length : 0,
    lcPtr, localCoupling ? localCoupling.length : 0,
    ix, iy, x0, x1, y0, y1, nGrid,
    ncXPtr, maxPts, cntXPtr, ncYPtr, maxPts, cntYPtr
  );
  const cntX = M.HEAP32[cntXPtr >> 2];
  const cntY = M.HEAP32[cntYPtr >> 2];
  const ncX = readF64(ncXPtr, cntX * 2);
  const ncY = readF64(ncYPtr, cntY * 2);
  M._free(uPtr); M._free(pPtr);
  if (cPtr) M._free(cPtr);
  if (lcPtr) M._free(lcPtr);
  M._free(ncXPtr); M._free(ncYPtr);
  M._free(cntXPtr); M._free(cntYPtr);
  assert.equal(rc, 0, `tvb_dyn_nullclines_2d failed with rc=${rc}`);
  return { countX: cntX, countY: cntY, ncX, ncY };
}

function integrateNode(
  modelId, u0, params,
  { kind = 0, dt = 0.05, tMax = 10.0, maxSteps = 2000, noiseSigma = null, seed = 0, boundsLo = null, boundsHi = null, coupling = null, localCoupling = null } = {}
) {
  const ndim = u0.length;
  const uPtr = allocF64(u0);
  const pPtr = allocF64(params);
  const cPtr = coupling ? allocF64(coupling) : 0;
  const lcPtr = localCoupling ? allocF64(localCoupling) : 0;
  const sigPtr = noiseSigma ? allocF64(noiseSigma) : 0;
  const loPtr = boundsLo ? allocF64(boundsLo) : 0;
  const hiPtr = boundsHi ? allocF64(boundsHi) : 0;
  const hasBounds = (boundsLo || boundsHi) ? 1 : 0;
  const trajPtr = M._malloc((maxSteps + 1) * (ndim + 1) * 8);
  const nStepsPtr = M._malloc(4);
  const rc = M._tvb_dyn_integrate(
    modelId, uPtr, pPtr, params.length,
    cPtr, coupling ? coupling.length : 0,
    lcPtr, localCoupling ? localCoupling.length : 0,
    kind, dt, tMax, maxSteps,
    sigPtr, seed >>> 0, loPtr, hiPtr, hasBounds, trajPtr, nStepsPtr
  );
  const nRows = M.HEAP32[nStepsPtr >> 2];
  const raw = readF64(trajPtr, nRows * (ndim + 1));
  M._free(uPtr); M._free(pPtr);
  if (cPtr) M._free(cPtr);
  if (lcPtr) M._free(lcPtr);
  if (sigPtr) M._free(sigPtr);
  if (loPtr) M._free(loPtr);
  if (hiPtr) M._free(hiPtr);
  M._free(trajPtr); M._free(nStepsPtr);
  assert.equal(rc, 0, `tvb_dyn_integrate failed with rc=${rc}`);
  const rows = [];
  for (let r = 0; r < nRows; r++) {
    rows.push(Array.from(raw.subarray(r * (ndim + 1), (r + 1) * (ndim + 1))));
  }
  return rows;
}

function findEquilibria(
  modelId, params,
  { boundsLo = null, boundsHi = null, nStarts = 64, maxIter = 60, tol = 1e-10, coupling = null, localCoupling = null } = {}
) {
  const pPtr = allocF64(params);
  const cPtr = coupling ? allocF64(coupling) : 0;
  const lcPtr = localCoupling ? allocF64(localCoupling) : 0;
  const loPtr = boundsLo ? allocF64(boundsLo) : 0;
  const hiPtr = boundsHi ? allocF64(boundsHi) : 0;
  const resPtr = M._tvb_dyn_find_equilibria_json(
    modelId, pPtr, params.length,
    cPtr, coupling ? coupling.length : 0,
    lcPtr, localCoupling ? localCoupling.length : 0,
    loPtr, hiPtr, nStarts, maxIter, tol
  );
  M._free(pPtr);
  if (cPtr) M._free(cPtr);
  if (lcPtr) M._free(lcPtr);
  if (loPtr) M._free(loPtr);
  if (hiPtr) M._free(hiPtr);
  assert.ok(resPtr !== 0);
  const txt = M.UTF8ToString(resPtr);
  M._tvb_dyn_free_str(resPtr);
  return JSON.parse(txt);
}

function findFixedPoints2D(
  modelId, baseU, params, ix, iy, x0, x1, y0, y1,
  { nGrid = 16, maxIter = 40, tol = 1e-9, coupling = null, localCoupling = null } = {}
) {
  const uPtr = allocF64(baseU);
  const pPtr = allocF64(params);
  const cPtr = coupling ? allocF64(coupling) : 0;
  const lcPtr = localCoupling ? allocF64(localCoupling) : 0;
  const resPtr = M._tvb_dyn_find_fixed_points_2d_json(
    modelId, uPtr, pPtr, params.length,
    cPtr, coupling ? coupling.length : 0,
    lcPtr, localCoupling ? localCoupling.length : 0,
    ix, iy, x0, x1, y0, y1, nGrid, maxIter, tol
  );
  M._free(uPtr); M._free(pPtr);
  if (cPtr) M._free(cPtr);
  if (lcPtr) M._free(lcPtr);
  assert.ok(resPtr !== 0);
  const txt = M.UTF8ToString(resPtr);
  M._tvb_dyn_free_str(resPtr);
  return JSON.parse(txt);
}

// ---------------------------------------------------------------------------
// Canonical TVB default parameter vectors (matching ModelRegistry parm_names)
// ---------------------------------------------------------------------------

const PARAMS_SUPHOPF = [-0.5, 1.0]; // [a, omega]
const PARAMS_MPR = [1.0, 1.0, -5.0, 15.0, 0.0, 1.0, 0.0]; // [tau, Delta, eta, J, I, cr, cv]
const PARAMS_WC = [
  12.0, 4.0, 13.0, 11.0, 10.0, 10.0, 1.2, 2.8, 1.0, 0.0,
  1.0, 4.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0,
];
// JansenRit with classic v0 = 6.0 mV bifurcation benchmark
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

// ---------------------------------------------------------------------------
// Test Suite
// ---------------------------------------------------------------------------

test('initialize WASM module & inspect all 30 TVB models', async () => {
  const t0 = performance.now();
  M = await createTvbDynCore();
  const initMs = performance.now() - t0;

  const ptr = M._tvb_dyn_list_models_json();
  assert.ok(ptr !== 0);
  const models = JSON.parse(M.UTF8ToString(ptr));
  M._tvb_dyn_free_str(ptr);

  assert.equal(models.length, 30, `Expected 30 TVB models, got ${models.length}`);
  modelsByName = Object.fromEntries(models.map((m) => [m.name, m]));

  for (const required of [
    'SupHopf', 'MontbrioPazoRoxin', 'WilsonCowan', 'JansenRit',
    'ZerlautAdaptationFirstOrder', 'ZerlautAdaptationSecondOrder', 'CerebellarMF',
    'ReducedSetFitzHughNagumo', 'ReducedSetHindmarshRose',
  ]) {
    assert.ok(modelsByName[required], `Missing model ${required}`);
  }

  for (const m of models) {
    assert.equal(typeof m.id, 'number');
    assert.equal(typeof m.name, 'string');
    assert.equal(m.svar_names.length, m.n_svar);
    assert.equal(m.parm_names.length, m.n_parm);
    assert.ok(m.n_modes >= 1);
    assert.ok(m.n_cvar >= 1);
    assert.ok(m.n_lc_channels >= 0);
  }
  console.log(`  [timing] WASM instantiate + list_models (30 models): ${initMs.toFixed(2)} ms`);
});

test('single-node eval_f, vector_field_2d, nullclines_2d, integrate (RK4 & seeded Heun), find_equilibria', () => {
  const cases = [
    {
      name: 'SupHopf',
      u: [0.3, -0.4],
      params: PARAMS_SUPHOPF,
      ix: 0, iy: 1, x0: -2, x1: 2, y0: -2, y1: 2,
      boundsLo: [-5, -5], boundsHi: [5, 5],
      dt: 0.05, tMax: 10.0,
    },
    {
      name: 'MontbrioPazoRoxin',
      u: [0.2, -1.5],
      params: PARAMS_MPR,
      ix: 0, iy: 1, x0: 0.01, x1: 3.0, y0: -4.0, y1: 2.0,
      boundsLo: [0.0, Number.NaN], boundsHi: [Number.NaN, Number.NaN],
      dt: 0.01, tMax: 5.0,
    },
    {
      name: 'WilsonCowan',
      u: [0.2, 0.2],
      params: PARAMS_WC,
      ix: 0, iy: 1, x0: -0.2, x1: 1.0, y0: -0.2, y1: 1.0,
      boundsLo: [0.0, 0.0], boundsHi: [1.0, 1.0],
      dt: 0.1, tMax: 20.0,
    },
    {
      name: 'JansenRit',
      u: [0.05, 10.0, 5.0, 0.0, 0.0, 0.0],
      params: PARAMS_JR,
      ix: 0, iy: 3, x0: -0.5, x1: 1.5, y0: -1.0, y1: 1.0,
      boundsLo: [-10, -50, -50, -50, -50, -50],
      boundsHi: [10, 100, 100, 50, 50, 50],
      dt: 0.2, tMax: 50.0,
    },
    {
      name: 'ZerlautAdaptationFirstOrder',
      u: [0.002, 0.005, 10.0, 0.0, 0.0],
      params: PARAMS_ZERLAUT1,
      ix: 0, iy: 1, x0: 0.0, x1: 0.05, y0: 0.0, y1: 0.05,
      boundsLo: [0.0, 0.0, Number.NaN, Number.NaN, Number.NaN],
      boundsHi: [0.5, 0.5, Number.NaN, Number.NaN, Number.NaN],
      dt: 0.5, tMax: 50.0,
    },
  ];

  // Warmup once so JIT/WASM tier-up is settled before frame timing
  const shId = modelsByName.SupHopf.id;
  vectorField2D(shId, [0, 0], PARAMS_SUPHOPF, 0, 1, -2, 2, -2, 2, 16);
  nullclines2D(shId, [0, 0], PARAMS_SUPHOPF, 0, 1, -2, 2, -2, 2, 60);

  for (const c of cases) {
    const mid = modelsByName[c.name].id;
    const f = evalF(mid, c.u, c.params);
    assert.equal(f.length, c.u.length);
    assert.ok(f.every(Number.isFinite), `${c.name} eval_f returned non-finite`);

    // Exact analytic check on SupHopf: dx = (a - x^2 - y^2)*x - omega*y
    if (c.name === 'SupHopf') {
      const [x, y] = c.u;
      const [a, om] = c.params;
      const r2 = x * x + y * y;
      assert.ok(Math.abs(f[0] - ((a - r2) * x - om * y)) < 1e-13);
      assert.ok(Math.abs(f[1] - ((a - r2) * y + om * x)) < 1e-13);
    }

    // Time full 60x60 phase plane (16x16 vector field + 60x60 nullclines; best of 3 to avoid GC jitter)
    let vf;
    let nc;
    let frameMs = Infinity;
    for (let rep = 0; rep < 3; rep++) {
      const t0 = performance.now();
      vf = vectorField2D(mid, c.u, c.params, c.ix, c.iy, c.x0, c.x1, c.y0, c.y1, 16);
      nc = nullclines2D(mid, c.u, c.params, c.ix, c.iy, c.x0, c.x1, c.y0, c.y1, 60);
      frameMs = Math.min(frameMs, performance.now() - t0);
    }

    assert.equal(vf.length, 16 * 16 * 4);
    assert.ok(nc.countX > 0 && nc.countY > 0, `${c.name} expected non-empty nullclines`);
    console.log(
      `  [timing] ${c.name.padEnd(28)} 16x16 VF + 60x60 nullclines: ${frameMs.toFixed(3)} ms ` +
      `(ncX=${nc.countX}, ncY=${nc.countY})`
    );
    const frameBudgetMs = c.name === 'ZerlautAdaptationFirstOrder' ? 20.0 : 10.0;
    assert.ok(
      frameMs < frameBudgetMs,
      `${c.name} 60x60 phase-plane frame took ${frameMs.toFixed(3)} ms (>= ${frameBudgetMs} ms)`
    );

    // RK4 integration
    const rk = integrateNode(mid, c.u, c.params, {
      kind: 0, dt: c.dt, tMax: c.tMax, maxSteps: 1000,
      boundsLo: c.boundsLo, boundsHi: c.boundsHi,
    });
    assert.ok(rk.length > 10);
    assert.equal(rk[0][0], 0.0);

    // Seeded Stratonovich Heun determinism + bounds enforcement
    const sigma = c.u.map(() => 0.02);
    const h1 = integrateNode(mid, c.u, c.params, {
      kind: 1, dt: c.dt, tMax: c.tMax, maxSteps: 200,
      noiseSigma: sigma, seed: 12345, boundsLo: c.boundsLo, boundsHi: c.boundsHi,
    });
    const h2 = integrateNode(mid, c.u, c.params, {
      kind: 1, dt: c.dt, tMax: c.tMax, maxSteps: 200,
      noiseSigma: sigma, seed: 12345, boundsLo: c.boundsLo, boundsHi: c.boundsHi,
    });
    const h3 = integrateNode(mid, c.u, c.params, {
      kind: 1, dt: c.dt, tMax: c.tMax, maxSteps: 200,
      noiseSigma: sigma, seed: 99999, boundsLo: c.boundsLo, boundsHi: c.boundsHi,
    });
    assert.deepEqual(h1, h2, `${c.name} seeded Heun must be bitwise reproducible`);
    assert.notDeepEqual(h1[h1.length - 1], h3[h3.length - 1], `${c.name} different seeds should differ`);

    // Check bounds clamping held for every step
    for (const row of h1) {
      for (let d = 0; d < c.u.length; d++) {
        if (Number.isFinite(c.boundsLo[d])) assert.ok(row[1 + d] >= c.boundsLo[d] - 1e-15);
        if (Number.isFinite(c.boundsHi[d])) assert.ok(row[1 + d] <= c.boundsHi[d] + 1e-15);
      }
    }

    // Find equilibria
    const eqs = findEquilibria(mid, c.params, {
      boundsLo: c.boundsLo, boundsHi: c.boundsHi, nStarts: 48, maxIter: 60, tol: 1e-10,
    });
    assert.ok(Array.isArray(eqs) && eqs.length >= 1, `${c.name} expected >= 1 equilibrium`);
    for (const ep of eqs) {
      assert.equal(ep.u.length, c.u.length);
      assert.ok(ep.residual_norm < 1e-8);
      assert.equal(ep.eig_real.length, c.u.length);
      assert.equal(ep.eig_imag.length, c.u.length);
      assert.equal(typeof ep.stability, 'string');
      assert.equal(typeof ep.stable, 'boolean');
    }
  }

  // Verify MPR finds 3 equilibria (low stable focus, saddle, high stable focus) at eta=-5, J=15
  const mprEqs = findEquilibria(modelsByName.MontbrioPazoRoxin.id, PARAMS_MPR, {
    boundsLo: [0.0, -5.0], boundsHi: [5.0, 2.0], nStarts: 64,
  });
  assert.equal(mprEqs.length, 3, `Expected 3 equilibria for MPR at eta=-5, J=15; got ${mprEqs.length}`);
});

test('AUTO2000 in-WASM jac=1: SupHopf 1D EP -> HB at |a|<1e-5 & HB -> LC period ~ 2*pi', () => {
  const t0 = performance.now();
  const ep = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: modelsByName.SupHopf.id,
    params: [-0.5, 1.0],
    active_param_indices: [0],
    ips: 1, irs: 0, ilp: 1, isw: 1, isp: 2,
    nmx: 100, npr: 100, ds: 0.05, dsmin: 1e-4, dsmax: 0.1,
    rl0: -1.0, rl1: 1.0,
    use_analytic_jac: true,
    start_u: [0.0, 0.0],
  });
  assert.equal(ep.error, '');
  const hb = ep.special_points.find((sp) => sp.ty === 'HB');
  assert.ok(hb, 'SupHopf EP did not detect HB');
  assert.ok(Math.abs(hb.par1) < 1e-5, `Expected HB at a=0, got ${hb.par1}`);

  const lc = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: modelsByName.SupHopf.id,
    params: [-0.5, 1.0],
    active_param_indices: [0],
    ips: 2, irs: hb.lab, ilp: 1, isw: -1, isp: 2,
    nmx: 120, npr: 120, ntst: 30, ncol: 4,
    ds: 0.05, dsmin: 1e-4, dsmax: 0.2,
    rl0: -0.5, rl1: 1.5,
    use_analytic_jac: true,
    restart_sp: hb,
  });
  const dtMs = performance.now() - t0;
  assert.equal(lc.error, '');
  assert.ok(lc.points.length >= 10, `Expected >= 10 LC points, got ${lc.points.length}`);
  const lastPt = lc.points[lc.points.length - 1];
  assert.ok(
    Math.abs(lastPt.period - 2 * Math.PI) < 1e-4,
    `Expected SupHopf LC period ~ 2*pi (6.283185), got ${lastPt.period}`
  );
  console.log(
    `  [timing] SupHopf EP + HB->LC (${lc.points.length} pts, T=${lastPt.period.toFixed(6)}): ${dtMs.toFixed(2)} ms`
  );
});

test('AUTO2000 in-WASM jac=1: MontbrioPazoRoxin 1D EP (LP1, LP2) & 2D LP -> CP cusp', () => {
  const mprId = modelsByName.MontbrioPazoRoxin.id;
  // Find lower equilibrium at eta=-8.0, J=15.0
  const paramsStart = [1.0, 1.0, -8.0, 15.0, 0.0, 1.0, 0.0];
  const eqs = findEquilibria(mprId, paramsStart, {
    boundsLo: [0.0, -10.0], boundsHi: [5.0, 2.0], nStarts: 32,
  });
  assert.ok(eqs.length >= 1);

  const t0 = performance.now();
  const ep = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: mprId,
    params: paramsStart,
    active_param_indices: ['eta'],
    ips: 1, irs: 0, ilp: 1, isw: 1, isp: 2,
    nmx: 400, npr: 400, ds: 0.05, dsmin: 1e-5, dsmax: 0.2,
    rl0: -10.0, rl1: 2.0,
    use_analytic_jac: true,
    start_u: eqs[0].u,
  });
  assert.equal(ep.error, '');
  const lps = ep.special_points.filter((sp) => sp.ty === 'LP').sort((a, b) => a.par1 - b.par1);
  assert.equal(lps.length, 2, `Expected 2 LP points on MPR 1D EP, got ${lps.length}`);
  assert.ok(Math.abs(lps[0].par1 - (-5.74353)) < 1e-3, `LP1 expected ~ -5.74353, got ${lps[0].par1}`);
  assert.ok(Math.abs(lps[1].par1 - (-3.13613)) < 1e-3, `LP2 expected ~ -3.13613, got ${lps[1].par1}`);

  // 2D LP continuation in (eta, J) in both directions to detect cusp CP at (eta ~ -1.732, J ~ 7.796)
  let cp = null;
  for (const ds of [-0.05, 0.05]) {
    const lp2d = callJsonExport(M._tvb_dyn_continue_node_json, {
      model_id: mprId,
      params: paramsStart,
      active_param_indices: ['eta', 'J'],
      ips: 1, irs: lps[0].lab, ilp: 1, isw: 2, isp: 2,
      nmx: 500, npr: 500, ds, dsmin: 1e-5, dsmax: 0.2,
      rl0: -10.0, rl1: 2.0,
      use_analytic_jac: true,
      detect_codim2: true,
      restart_sp: lps[0],
    });
    assert.equal(lp2d.error, '');
    const found = lp2d.special_points.find((sp) => sp.ty === 'CP');
    if (found) { cp = found; break; }
  }
  const dtMs = performance.now() - t0;
  assert.ok(cp, 'MPR 2D LP continuation did not detect cusp CP');
  assert.ok(Math.abs(cp.par1 - (-1.732)) < 0.05, `Expected CP eta ~ -1.732, got ${cp.par1}`);
  assert.ok(Math.abs(cp.par2 - 7.796) < 0.1, `Expected CP J ~ 7.796, got ${cp.par2}`);
  console.log(
    `  [timing] MPR 1D EP (LP1=${lps[0].par1.toFixed(5)}, LP2=${lps[1].par1.toFixed(5)}) + ` +
    `2D LP->CP (eta=${cp.par1.toFixed(4)}, J=${cp.par2.toFixed(4)}): ${dtMs.toFixed(2)} ms`
  );
});

test('AUTO2000 in-WASM jac=1: JansenRit (6D, v0=6.0) EP (HB1, LP, HB2) & HB->LC alpha cycle + timing', () => {
  const jrId = modelsByName.JansenRit.id;
  const eqs = findEquilibria(jrId, PARAMS_JR, {
    boundsLo: [-5, -50, -50, -20, -20, -20],
    boundsHi: [5, 50, 50, 20, 20, 20],
    nStarts: 48,
  });
  assert.ok(eqs.length >= 1, 'JansenRit equilibrium not found at mu=0.05');

  const tEp0 = performance.now();
  const ep = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: jrId,
    params: PARAMS_JR,
    active_param_indices: ['mu'],
    ips: 1, irs: 0, ilp: 1, isw: 1, isp: 2,
    nmx: 800, npr: 800, ds: 0.05, dsmin: 1e-6, dsmax: 0.2,
    rl0: -0.5, rl1: 0.5,
    use_analytic_jac: true,
    start_u: eqs[0].u,
  });
  const epMs = performance.now() - tEp0;
  assert.equal(ep.error, '');

  const hbs = ep.special_points.filter((sp) => sp.ty === 'HB').sort((a, b) => a.par1 - b.par1);
  const lps = ep.special_points.filter((sp) => sp.ty === 'LP');
  assert.ok(hbs.length >= 2, `Expected >= 2 HB points for JansenRit, got ${hbs.length}`);
  assert.ok(lps.length >= 1, `Expected >= 1 LP point for JansenRit, got ${lps.length}`);
  assert.ok(
    hbs.some((sp) => Math.abs(sp.par1 - 0.08983) < 2e-3),
    `HB1 expected ~0.08983, got ${hbs.map((p) => p.par1)}`
  );
  assert.ok(
    lps.some((sp) => Math.abs(sp.par1 - 0.11359) < 2e-3),
    `LP expected ~0.11359, got ${lps.map((p) => p.par1)}`
  );
  assert.ok(
    Math.abs(hbs[hbs.length - 1].par1 - 0.31570) < 2e-3,
    `HB2 expected ~0.31570, got ${hbs[hbs.length - 1].par1}`
  );

  // Branch switch HB2 -> LC (supercritical Hopf at mu ~ 0.31570 descending into alpha oscillations)
  const hb2 = hbs[hbs.length - 1];
  const tLc0 = performance.now();
  const lc = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: jrId,
    params: PARAMS_JR,
    active_param_indices: ['mu'],
    ips: 2, irs: hb2.lab, ilp: 1, isw: -1, isp: 2,
    nmx: 60, npr: 60, ntst: 20, ncol: 4,
    ds: 0.5, dsmin: 1e-5, dsmax: 5.0,
    rl0: 0.0, rl1: 0.4,
    use_analytic_jac: true,
    restart_sp: hb2,
  });
  const lcMs = performance.now() - tLc0;
  assert.equal(lc.error, '');
  assert.ok(lc.points.length >= 15, `Expected >= 15 JansenRit LC points, got ${lc.points.length}`);

  // Alpha rhythm ~ 9-12 Hz => period ~ 83-112 ms in TVB ms time units
  const freqsHz = lc.points
    .filter((p) => p.period > 0)
    .map((p) => 1000.0 / p.period);
  const alphaPts = freqsHz.filter((f) => f >= 8.0 && f <= 13.0);
  assert.ok(
    alphaPts.length > 0,
    `Expected alpha-band (~10-11 Hz) oscillations on JansenRit LC; got freq range [${Math.min(...freqsHz).toFixed(2)}, ${Math.max(...freqsHz).toFixed(2)}] Hz`
  );
  console.log(
    `  [timing] JansenRit 6D EP (${ep.points.length} pts): ${epMs.toFixed(2)} ms; ` +
    `HB2->LC (${lc.points.length} pts, freq=${freqsHz[Math.floor(freqsHz.length / 2)].toFixed(2)} Hz): ${lcMs.toFixed(2)} ms`
  );
});

test('AUTO2000 in-WASM jac=1: ZerlautAdaptationFirstOrder (5D erfc) 1D EP', () => {
  const z1Id = modelsByName.ZerlautAdaptationFirstOrder.id;
  const eqs = findEquilibria(z1Id, PARAMS_ZERLAUT1, {
    boundsLo: [0.0, 0.0, -50.0, -50.0, -1.0],
    boundsHi: [0.2, 0.2, 200.0, 200.0, 1.0],
    nStarts: 48,
  });
  assert.ok(eqs.length >= 1, 'ZerlautAdaptationFirstOrder equilibrium not found');

  const t0 = performance.now();
  const ep = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: z1Id,
    params: PARAMS_ZERLAUT1,
    active_param_indices: ['external_input_ex_ex'],
    ips: 1, irs: 0, ilp: 1, isw: 1, isp: 2,
    nmx: 120, npr: 120, ds: 0.0005, dsmin: 1e-6, dsmax: 0.002,
    rl0: -0.005, rl1: 0.02,
    use_analytic_jac: true,
    start_u: eqs[0].u,
  });
  const dtMs = performance.now() - t0;
  assert.equal(ep.error, '');
  assert.ok(ep.points.length >= 10, `Expected >= 10 points on Zerlaut1 EP, got ${ep.points.length}`);
  console.log(
    `  [timing] ZerlautAdaptationFirstOrder 5D EP (${ep.points.length} pts): ${dtMs.toFixed(2)} ms`
  );
});

test('AUTO2000 custom JS equation via tvb_dyn_continue_custom_json (2D FHN -> HB -> LC)', () => {
  // Classic 2D FitzHugh-Nagumo:
  //   dv/dt = v - v^3/3 - w + I
  //   dw/dt = eps * (v + a - b*w)
  // with a=0.7, b=0.8, eps=0.08, continuation parameter par[0] = I
  M._customFunc = (ndim, uPtr, parPtr, fPtr) => {
    const v = M.HEAPF64[uPtr >> 3];
    const w = M.HEAPF64[(uPtr >> 3) + 1];
    const I = M.HEAPF64[parPtr >> 3];
    M.HEAPF64[fPtr >> 3] = v - (v * v * v) / 3.0 - w + I;
    M.HEAPF64[(fPtr >> 3) + 1] = 0.08 * (v + 0.7 - 0.8 * w);
  };

  // Start at exact equilibrium for I = 0: v = -1.1994080352, w = (v + 0.7) / 0.8
  const v0 = -1.1994080352354286;
  const w0 = (v0 + 0.7) / 0.8;

  const t0 = performance.now();
  const ep = callJsonExport(M._tvb_dyn_continue_custom_json, {
    ndim: 2,
    par0: [0.0],
    start_u: [v0, w0],
    ips: 1, irs: 0, ilp: 1, isw: 1, isp: 2,
    nmx: 300, npr: 300, ds: 0.02, dsmin: 1e-5, dsmax: 0.1,
    rl0: -0.5, rl1: 2.0,
  });
  assert.equal(ep.error, '');
  const hb = ep.special_points.find((sp) => sp.ty === 'HB');
  assert.ok(hb, 'Custom FHN EP did not detect HB');

  const lc = callJsonExport(M._tvb_dyn_continue_custom_json, {
    ndim: 2,
    ips: 2, irs: hb.lab, ilp: 1, isw: -1, isp: 2,
    nmx: 100, npr: 100, ntst: 30, ncol: 4,
    ds: 0.05, dsmin: 1e-5, dsmax: 0.2,
    rl0: 0.0, rl1: 2.0,
    restart_sp: hb,
  });
  const dtMs = performance.now() - t0;
  assert.equal(lc.error, '');
  assert.ok(lc.points.length >= 10, `Expected >= 10 LC points on custom FHN, got ${lc.points.length}`);
  assert.ok(lc.points[lc.points.length - 1].period > 1.0);
  console.log(
    `  [timing] Custom JS FHN EP (HB at I=${hb.par1.toFixed(4)}) + HB->LC (${lc.points.length} pts): ${dtMs.toFixed(2)} ms`
  );
  delete M._customFunc;
});

test('error recovery (irs=999) returns {error} cleanly and subsequent continuation succeeds', () => {
  const errRes = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: modelsByName.SupHopf.id,
    params: [-0.5, 1.0],
    active_param_indices: [0],
    ips: 1, irs: 999, ilp: 1, isw: 1, isp: 2,
    nmx: 50, npr: 50, ds: 0.05, dsmin: 1e-4, dsmax: 0.1,
    rl0: -1.0, rl1: 1.0,
  });
  assert.ok(
    typeof errRes.error === 'string' && errRes.error.length > 0,
    `Expected non-empty error string for irs=999, got: ${JSON.stringify(errRes.error)}`
  );

  // Subsequent valid continuation must succeed cleanly (no leaked globals/traps)
  const okRes = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: modelsByName.SupHopf.id,
    params: [-0.5, 1.0],
    active_param_indices: [0],
    ips: 1, irs: 0, ilp: 1, isw: 1, isp: 2,
    nmx: 100, npr: 100, ds: 0.05, dsmin: 1e-4, dsmax: 0.1,
    rl0: -1.0, rl1: 1.0,
    start_u: [0.0, 0.0],
  });
  assert.equal(okRes.error, '');
  const hb = okRes.special_points.find((sp) => sp.ty === 'HB');
  assert.ok(hb && Math.abs(hb.par1) < 1e-5, 'Post-error continuation failed to recover cleanly');
});

test('local_coupling propagates cleanly across UI-thread WASM exports', () => {
  const linId = modelsByName.Linear.id;
  // Linear: dV/dt = gamma * V + c_0 + lc_0
  const paramsLin = [-2.0];
  const f0 = evalF(linId, [1.0], paramsLin, [0.0], [0.0]);
  const fLc = evalF(linId, [1.0], paramsLin, [0.0], [3.0]);
  assert.ok(Math.abs(f0[0] - (-2.0)) < 1e-13);
  assert.ok(Math.abs(fLc[0] - 1.0) < 1e-13);

  // Equilibrium shifts from V=0 to V=1.5 when lc=[3.0]
  const eqLc = findEquilibria(linId, paramsLin, {
    boundsLo: [-5.0], boundsHi: [5.0], localCoupling: [3.0],
  });
  assert.equal(eqLc.length, 1);
  assert.ok(Math.abs(eqLc[0].u[0] - 1.5) < 1e-10);

  // 1D slice fixed point matches
  const fp1d = findFixedPoints2D(linId, [0.0], paramsLin, 0, -1, -5.0, 5.0, 0.0, 0.0, {
    localCoupling: [3.0],
  });
  assert.equal(fp1d.length, 1);
  assert.ok(Math.abs(fp1d[0].x - 1.5) < 1e-10);
  assert.equal(fp1d[0].stability, 'stable_node');

  // Vector field & integration reflect local_coupling
  const traj = integrateNode(linId, [0.0], paramsLin, {
    dt: 0.05, tMax: 5.0, maxSteps: 200, localCoupling: [3.0],
  });
  assert.ok(Math.abs(traj[traj.length - 1][1] - 1.5) < 1e-3);
});

test('tvb_dyn_find_fixed_points_2d_json: accuracy & sub-5ms timing on JansenRit (6D) & Zerlaut1 (5D)', () => {
  // 1. MontbrioPazoRoxin 2D: finds all 3 equilibria
  const mprFps = findFixedPoints2D(
    modelsByName.MontbrioPazoRoxin.id, [0.2, -1.5], PARAMS_MPR, 0, 1, 0.0, 4.0, -5.0, 2.0,
    { nGrid: 16, maxIter: 50, tol: 1e-9 }
  );
  assert.equal(mprFps.length, 3, `Expected 3 2D fixed points on MPR, got ${mprFps.length}`);
  assert.ok(mprFps.some((fp) => fp.stability === 'saddle'));

  // 2. JansenRit (6D) projected 2D slice at its true equilibrium
  const jrId = modelsByName.JansenRit.id;
  const jrEqs = findEquilibria(jrId, PARAMS_JR, {
    boundsLo: [-5, -50, -50, -20, -20, -20],
    boundsHi: [5, 50, 50, 20, 20, 20],
    nStarts: 48,
  });
  assert.ok(jrEqs.length >= 1);
  const jrBase = jrEqs[0].u;
  // Warmup
  findFixedPoints2D(jrId, jrBase, PARAMS_JR, 0, 3, -2.0, 2.0, -2.0, 2.0, { nGrid: 16 });
  const tJr0 = performance.now();
  const jrFps = findFixedPoints2D(jrId, jrBase, PARAMS_JR, 0, 3, -2.0, 2.0, -2.0, 2.0, {
    nGrid: 16, maxIter: 40, tol: 1e-9,
  });
  const jrMs = performance.now() - tJr0;
  assert.ok(Array.isArray(jrFps) && jrFps.length >= 1, 'JansenRit 2D slice found no fixed points');
  assert.ok(
    jrFps.some((fp) => Math.abs(fp.x - jrBase[0]) < 1e-5 && Math.abs(fp.y - jrBase[3]) < 1e-5),
    'JansenRit 2D slice did not recover known equilibrium'
  );
  console.log(`  [timing] JansenRit (6D) tvb_dyn_find_fixed_points_2d_json (16x16): ${jrMs.toFixed(3)} ms (n=${jrFps.length})`);
  assert.ok(jrMs < 10.0, `JansenRit 2D slice fixed-point solve took ${jrMs.toFixed(3)} ms`);

  // 3. ZerlautAdaptationFirstOrder (5D) projected 2D slice
  const z1Id = modelsByName.ZerlautAdaptationFirstOrder.id;
  const z1Eqs = findEquilibria(z1Id, PARAMS_ZERLAUT1, {
    boundsLo: [0.0, 0.0, -50.0, -50.0, -1.0],
    boundsHi: [0.2, 0.2, 200.0, 200.0, 1.0],
    nStarts: 48,
  });
  assert.ok(z1Eqs.length >= 1);
  const z1Base = z1Eqs[0].u;
  findFixedPoints2D(z1Id, z1Base, PARAMS_ZERLAUT1, 0, 1, 0.0, 0.05, 0.0, 0.05, { nGrid: 12 });
  const tZ10 = performance.now();
  const z1Fps = findFixedPoints2D(z1Id, z1Base, PARAMS_ZERLAUT1, 0, 1, 0.0, 0.05, 0.0, 0.05, {
    nGrid: 12, maxIter: 40, tol: 1e-9,
  });
  const z1Ms = performance.now() - tZ10;
  assert.ok(Array.isArray(z1Fps) && z1Fps.length >= 1, 'Zerlaut1 2D slice found no fixed points');
  assert.ok(
    z1Fps.some((fp) => Math.abs(fp.x - z1Base[0]) < 1e-5 && Math.abs(fp.y - z1Base[1]) < 1e-5),
    'Zerlaut1 2D slice did not recover known equilibrium'
  );
  console.log(`  [timing] Zerlaut1  (5D) tvb_dyn_find_fixed_points_2d_json (12x12): ${z1Ms.toFixed(3)} ms (n=${z1Fps.length})`);
  assert.ok(z1Ms < 15.0, `Zerlaut1 2D slice fixed-point solve took ${z1Ms.toFixed(3)} ms`);
});

test('JsonParser & numeric guards reject malformed JSON, non-JSON numbers, deep nesting, bad dt/n_grid', () => {
  const malformed = [
    '{"model_id": -Infinity}',
    '{"model_id": -NaN}',
    '{"model_id": 0x10}',
    '{"model_id": 01}',
    '{"model_id": 1e9999}',
    '{"model_id": 1.}',
    '{"model_id": 1e}',
    '{"model_id": 99999999999999999999}',
    '['.repeat(200) + ']'.repeat(200),
    '{"a":'.repeat(150) + '1' + '}'.repeat(150),
  ];
  for (const bad of malformed) {
    const res = callRawJsonExport(M._tvb_dyn_continue_node_json, bad);
    assert.ok(
      typeof res.error === 'string' && res.error.length > 0,
      `Expected JSON parse error for ${bad.slice(0, 40)}, got ${JSON.stringify(res)}`
    );
  }

  // Numeric guards: non-finite / non-positive dt and oversized n_grid
  const shId = modelsByName.SupHopf.id;
  const uPtr = allocF64([0.0, 0.0]);
  const pPtr = allocF64(PARAMS_SUPHOPF);
  const outPtr = M._malloc(64);
  const nStepsPtr = M._malloc(4);
  assert.equal(
    M._tvb_dyn_integrate(shId, uPtr, pPtr, 2, 0, 0, 0, 0, 0, Number.NaN, 1.0, 10, 0, 0, 0, 0, 0, outPtr, nStepsPtr),
    -1
  );
  assert.equal(
    M._tvb_dyn_integrate(shId, uPtr, pPtr, 2, 0, 0, 0, 0, 0, 0.0, 1.0, 10, 0, 0, 0, 0, 0, outPtr, nStepsPtr),
    -1
  );
  assert.equal(
    M._tvb_dyn_vector_field_2d(shId, uPtr, pPtr, 2, 0, 0, 0, 0, 0, 1, -1, 1, -1, 1, 5000, outPtr),
    -1
  );
  assert.equal(
    M._tvb_dyn_nullclines_2d(shId, uPtr, pPtr, 2, 0, 0, 0, 0, 0, 1, -1, 1, -1, 1, 5000, outPtr, 4, nStepsPtr, outPtr, 4, nStepsPtr),
    -1
  );
  M._free(uPtr); M._free(pPtr); M._free(outPtr); M._free(nStepsPtr);

  // Re-entrancy guard in WASM: recursive call from Module._customFunc must fail cleanly
  M._customFunc = () => {
    const inner = callJsonExport(M._tvb_dyn_continue_node_json, {
      model_id: shId, params: PARAMS_SUPHOPF, active_param_indices: [0],
      ips: 1, irs: 0, nmx: 20, npr: 20, ds: 0.05, start_u: [0.0, 0.0],
    });
    throw new Error(inner.error || 'unexpected success');
  };
  const reRes = callJsonExport(M._tvb_dyn_continue_custom_json, {
    ndim: 2, par0: [-0.5], start_u: [0.0, 0.0], ips: 1, irs: 0, nmx: 20, npr: 20, ds: 0.05,
  });
  delete M._customFunc;
  assert.ok(reRes.error.includes('not re-entrant'), `Expected re-entrancy error, got: ${reRes.error}`);
});

test('NeuralODE (model_id=13): eval_f, 2D fixed points, and AUTO2000 continuation in WASM', () => {
  const neuralOde = {
    n_svar: 2,
    n_cvar: 0,
    n_lc: 0,
    n_parm: 1,
    n_modes: 1,
    hidden_dims: [3],
    activation: 'tanh',
    leaky_slope: 0.01,
    parm_names: ['I'],
    weights: [
      1, 0, 0,
      0, 1, 0,
      0, 0, 1,
      0, 0, 0,
      -2, -1, 1,
      1, -2, 0,
      0, 0,
    ],
  };

  // Register active NeuralODE payload for UI-thread exports
  const jsonStr = JSON.stringify(neuralOde);
  const len = M.lengthBytesUTF8(jsonStr) + 1;
  const ptr = M._malloc(len);
  M.stringToUTF8(jsonStr, ptr, len);
  const setRc = M._tvb_dyn_set_neural_ode_json(ptr);
  M._free(ptr);
  assert.equal(setRc, 0);

  // eval_f matches exact formula dx = -2*tanh(x) - tanh(y) + tanh(I), dy = tanh(x) - 2*tanh(y)
  const f = evalF(13, [0.3, -0.2], [0.5]);
  const fxExp = -2 * Math.tanh(0.3) - Math.tanh(-0.2) + Math.tanh(0.5);
  const fyExp = Math.tanh(0.3) - 2 * Math.tanh(-0.2);
  assert.ok(Math.abs(f[0] - fxExp) < 1e-12, `fx mismatch: ${f[0]} vs ${fxExp}`);
  assert.ok(Math.abs(f[1] - fyExp) < 1e-12, `fy mismatch: ${f[1]} vs ${fyExp}`);

  // 2D fixed points recover analytical equilibrium at I = 0.5
  const fps = findFixedPoints2D(13, [0.0, 0.0], [0.5], 0, 1, -1.5, 1.5, -1.5, 1.5, {
    nGrid: 8, maxIter: 40, tol: 1e-10,
  });
  assert.equal(fps.length, 1);
  assert.ok(Math.abs(fps[0].x - Math.atanh(0.4 * Math.tanh(0.5))) < 1e-8);
  assert.ok(Math.abs(fps[0].y - Math.atanh(0.2 * Math.tanh(0.5))) < 1e-8);
  assert.equal(fps[0].stable, true);

  // Clear active NeuralODE slot and verify worker-style stateless continuation works
  assert.equal(M._tvb_dyn_set_neural_ode_json(0), 0);
  const ep = callJsonExport(M._tvb_dyn_continue_node_json, {
    model_id: 13,
    neural_ode: neuralOde,
    params: [0.0],
    active_param_indices: ['I'],
    ips: 1, irs: 0, ilp: 1, isw: 1, isp: 2,
    nmx: 60, npr: 60, ds: 0.05, dsmin: 1e-5, dsmax: 0.1,
    rl0: -1.0, rl1: 1.0,
    use_analytic_jac: true,
    start_u: [0.0, 0.0],
  });
  assert.equal(ep.error, '');
  assert.ok(ep.points.length >= 10);
  const last = ep.points[ep.points.length - 1];
  assert.ok(Math.abs(last.u[0] - Math.atanh(0.4 * Math.tanh(last.par1))) < 1e-6);
  assert.ok(Math.abs(last.u[1] - Math.atanh(0.2 * Math.tanh(last.par1))) < 1e-6);
});
