// Unified TVB WASM dynamics + AUTO2000 Web Worker message handler.
// Bundled into static/tvb_dyn_worker.js alongside tvb_dyn_core.mjs and models-core.js.

let _dynModule = null;

function _callDynJson(M, fn, reqObj) {
  const jsonStr = JSON.stringify(reqObj);
  const len = M.lengthBytesUTF8(jsonStr) + 1;
  let reqPtr = 0;
  let resPtr = 0;
  try {
    reqPtr = M._malloc(len);
    if (!reqPtr) {
      throw new Error('WASM out of memory');
    }
    M.stringToUTF8(jsonStr, reqPtr, len);
    resPtr = fn(reqPtr);
    if (!resPtr) {
      throw new Error('tvb_dyn_core returned null pointer for continuation request');
    }
    const outStr = M.UTF8ToString(resPtr);
    return JSON.parse(outStr);
  } finally {
    if (resPtr) M._tvb_dyn_free_str(resPtr);
    if (reqPtr) M._free(reqPtr);
  }
}

async function _initDynModule({ wasmModule = null, wasmBytes = null, wasmUrl = null } = {}) {
  const factory = typeof createTvbDynCore === 'function' ? createTvbDynCore : null;
  if (!factory) {
    throw new Error('createTvbDynCore factory is not bundled in worker');
  }
  const opts = {
    print: () => {},
    printErr: () => {},
  };
  let hasInstantiateFailed = false;
  let instantiateFailed = null;
  let rejectInstantiate = null;
  if (wasmModule && typeof WebAssembly !== 'undefined' && wasmModule instanceof WebAssembly.Module) {
    hasInstantiateFailed = true;
    instantiateFailed = new Promise((_, reject) => { rejectInstantiate = reject; });
    opts.instantiateWasm = (imports, successCallback) => {
      WebAssembly.instantiate(wasmModule, imports).then(
        (inst) => {
          successCallback(inst, wasmModule);
        },
        (err) => {
          rejectInstantiate?.(err instanceof Error ? err : new Error(String(err)));
        },
      );
      return {};
    };
  } else if (wasmBytes) {
    opts.wasmBinary = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  } else if (wasmUrl) {
    opts.locateFile = (path) => (path.endsWith('.wasm') ? wasmUrl : path);
  }
  const initPromise = factory(opts);
  _dynModule = await (hasInstantiateFailed ? Promise.race([initPromise, instantiateFailed]) : initPromise);
  return _dynModule;
}

function _normalizeBranchPoints(points, ips, is2D, fixedPeriod = null) {
  const isLC = ips === 2;
  return (points || []).map((pt) => {
    const out = {
      p: pt.par1,
      u: Array.isArray(pt.u) ? pt.u : [],
      stable: pt.stable === null || pt.stable === undefined ? true : Boolean(pt.stable),
      ty: null,
      lab: 0,
    };
    if (is2D && Number.isFinite(pt.par2)) {
      out.p2 = pt.par2;
    }
    if (isLC) {
      out.u_max = Array.isArray(pt.u_max) ? pt.u_max : out.u;
      out.u_min = Array.isArray(pt.u_min) ? pt.u_min : out.u;
      out.period = Number.isFinite(pt.period) ? pt.period : fixedPeriod;
    }
    return out;
  });
}

function _normalizeSpecialPoints(specialPoints, ndim, ips, is2D) {
  const isLC = ips === 2;
  const normalized = [];
  const restartHandles = {};
  for (const sp of specialPoints || []) {
    const u1 = Array.isArray(sp.u1_based) ? sp.u1_based : (Array.isArray(sp.u1Based) ? sp.u1Based : []);
    const uState = Array.isArray(sp.u) && sp.u.length > 0
      ? sp.u
      : (u1.length > ndim ? u1.slice(1, ndim + 1) : u1.slice(0, ndim));
    const restartSp = {
      itp: sp.itp,
      lab: sp.lab,
      ty: sp.ty,
      par1: sp.par1,
      par2: sp.par2,
      period: sp.period,
      u: uState,
      u1_based: u1,
      u1Based: u1,
      par: Array.isArray(sp.par) ? sp.par : [],
      has_mesh: Boolean(sp.has_mesh || (Array.isArray(sp.ups) && sp.ups.length > 0)),
      nar: sp.nar,
      ntst: sp.ntst,
      ncol: sp.ncol,
      ntpl: sp.ntpl,
      nfpr: sp.nfpr,
      ...(Array.isArray(sp.ups) && sp.ups.length > 0 ? {
        icp: sp.icp,
        rldot: sp.rldot,
        t: sp.t,
        ups: sp.ups,
        udotps: sp.udotps,
      } : {}),
    };
    restartHandles[sp.lab] = restartSp;
    const spPeriod = Number.isFinite(sp.period) && sp.period > 0
      ? sp.period
      : (sp.par?.[10] ?? sp.par2 ?? 0);
    const isNonBifLcPoint = sp.ty === 'UZ' || sp.ty === 'EP' || sp.ty === 'RG';
    const item = {
      lab: sp.lab,
      ty: sp.ty,
      p: sp.par1,
      u: uState,
      can_switch_lc: sp.ty === 'HB',
      can_trace_2d: sp.ty === 'LP' || sp.ty === 'HB' || sp.ty === 'LPC' || sp.ty === 'PD' || sp.ty === 'TR',
      can_trace_homoclinic: Boolean(restartSp.has_mesh && isNonBifLcPoint && (sp.ty === 'UZ' || spPeriod >= 15)),
      restartSp,
    };
    if (is2D && Number.isFinite(sp.par2)) {
      item.p2 = sp.par2;
    }
    if (isLC) {
      item.period = spPeriod;
    }
    normalized.push(item);
  }
  return { specialPoints: normalized, restartHandles };
}

function _prepareRestartSp(restartSp, is2D, p1Name, mergedParams) {
  if (!restartSp) return null;
  const copy = { ...restartSp };
  if (is2D && p1Name && mergedParams[p1Name] !== undefined) {
    const parCopy = [...(copy.par || [])];
    if (parCopy.length < 2 || (parCopy[1] === 0 && mergedParams[p1Name] !== 0)) {
      parCopy[0] = parCopy[0] ?? 0;
      parCopy[1] = Number(mergedParams[p1Name]);
      copy.par = parCopy;
    }
  }
  return copy;
}

async function _handleWorkerMessage(data) {
  const msg = data || {};
  if (msg.type === 'init') {
    await _initDynModule({
      wasmModule: msg.wasmModule ?? null,
      wasmBytes: msg.wasmBytes ?? null,
      wasmUrl: msg.wasmUrl ?? null,
    });
    return { type: 'ready' };
  }

  if (msg.type === 'run') {
    if (!_dynModule) {
      throw new Error('tvb_dyn_core WASM is not initialized in worker');
    }
    const M = _dynModule;
    const { jobId, model = {}, continuation = {} } = msg;
    const spec = model.model_spec || null;
    const isTvbWasm = Boolean(spec && typeof spec.tvb_model_id === 'number' && spec.tvb_model_id >= 0);

    const activeParams = Array.isArray(continuation.activeParams) ? continuation.activeParams : [];
    const ips = continuation.ips ?? 1;
    let isw = continuation.isw ?? 1;
    const is2D = Math.abs(isw) === 2 || activeParams.length > 1;
    const p0Name = activeParams[0] || null;
    const p1Name = activeParams.length > 1 ? activeParams[1] : null;

    const iuz = [...(continuation.iuz ?? [])];
    const vuz = [...(continuation.vuz ?? [])];
    if (continuation.stopPeriod !== undefined && continuation.stopPeriod !== null) {
      iuz.push(-10);
      vuz.push(Number(continuation.stopPeriod));
    }

    const defaultIcp = continuation.icp ?? (ips === 2 && is2D ? [0, 1] : null);

    let ndim;
    let res;
    let fixedPeriod = null;
    const t0 = performance.now();

    if (isTvbWasm) {
      // Built-in TVB model fast-path: native C++ Dual<double> jac=1, zero JS crossings!
      const stateNames = Object.keys(spec.state_vars || {});
      ndim = stateNames.length;
      const paramOrder = Array.isArray(spec.param_order) && spec.param_order.length > 0
        ? spec.param_order
        : Object.keys(spec.parameters || {});
      const defaultParams = {};
      for (const [k, v] of Object.entries(spec.parameters || {})) {
        defaultParams[k] = Number(v?.default ?? 0);
      }
      const mergedParams = { ...defaultParams, ...(model.params || {}) };
      const paramsVec = paramOrder.map((k) => Number(mergedParams[k] ?? 0));
      const effectiveRestartSp = _prepareRestartSp(continuation.restartSp ?? null, is2D, p1Name, mergedParams);

      // Branch switch from Hopf (HB, itp==3) to limit cycles requires isw=-1 in AUTO2000
      if (ips === 2 && isw === 1 && effectiveRestartSp && (effectiveRestartSp.itp === 3 || effectiveRestartSp.ty === 'HB')) {
        isw = -1;
      }
      if (ips === 2 && is2D && effectiveRestartSp?.par?.[10] !== undefined) {
        fixedPeriod = effectiveRestartSp.par[10];
      }

      const activeIndices = activeParams.map((pname) => {
        const idx = paramOrder.indexOf(pname);
        return idx >= 0 ? idx : pname;
      });

      const req = {
        model_id: spec.tvb_model_id,
        params: paramsVec,
        active_param_indices: activeIndices,
        ips,
        irs: continuation.irs ?? (effectiveRestartSp?.lab ?? 0),
        ilp: continuation.ilp ?? 1,
        isw,
        isp: continuation.isp ?? 2,
        nmx: continuation.nmx ?? 200,
        npr: continuation.npr ?? 200,
        ntst: continuation.ntst ?? 50,
        ncol: continuation.ncol ?? 4,
        ds: continuation.ds ?? 0.05,
        dsmin: continuation.dsmin ?? 1e-4,
        dsmax: continuation.dsmax ?? 0.2,
        rl0: continuation.rl0 ?? -1e30,
        rl1: continuation.rl1 ?? 1e30,
        use_analytic_jac: true,
        detect_codim2: is2D,
        ...(defaultIcp ? { icp: defaultIcp } : {}),
        ...(iuz.length > 0 ? { iuz, vuz } : {}),
        ...(continuation.stpnt?.u ? { start_u: continuation.stpnt.u } : {}),
        ...(spec.neural_ode ? { neural_ode: spec.neural_ode } : {}),
        ...(effectiveRestartSp ? { restart_sp: effectiveRestartSp } : {}),
        ...(Array.isArray(spec.coupling) && spec.coupling.length > 0 ? { coupling: spec.coupling } : {}),
        ...(Array.isArray(spec.local_coupling) && spec.local_coupling.length > 0 ? { local_coupling: spec.local_coupling } : {}),
      };
      res = _callDynJson(M, M._tvb_dyn_continue_node_json, req);
    } else {
      // Custom JS / Nerdamer equation or classic preset path via Module._customFunc
      const def = resolveModel(model.model_name, spec);
      ndim = def.dim;
      const mergedParams = { ...(def.defaultParams || {}), ...(model.params || {}) };
      const callParams = { ...mergedParams };
      const effectiveRestartSp = _prepareRestartSp(continuation.restartSp ?? null, is2D, p1Name, mergedParams);

      if (ips === 2 && isw === 1 && effectiveRestartSp && (effectiveRestartSp.itp === 3 || effectiveRestartSp.ty === 'HB')) {
        isw = -1;
      }
      if (ips === 2 && is2D && effectiveRestartSp?.par?.[10] !== undefined) {
        fixedPeriod = effectiveRestartSp.par[10];
      }

      const uScratch = new Array(ndim);
      M._customFunc = (n, uPtr, parPtr, fPtr) => {
        const uOff = uPtr >>> 3;
        const pOff = parPtr >>> 3;
        const fOff = fPtr >>> 3;
        for (let i = 0; i < n; i++) uScratch[i] = M.HEAPF64[uOff + i];
        if (p0Name) callParams[p0Name] = M.HEAPF64[pOff];
        if (p1Name) callParams[p1Name] = M.HEAPF64[pOff + 1];
        const rhs = def.f(0, uScratch, callParams);
        for (let i = 0; i < n; i++) {
          const val = rhs[i];
          if (!Number.isFinite(val)) {
            throw new Error(`Non-finite f[${i}]=${val} in model ${model.model_name}`);
          }
          M.HEAPF64[fOff + i] = val;
        }
      };

      const par0 = [];
      if (continuation.stpnt?.par) {
        for (const v of continuation.stpnt.par) par0.push(Number(v));
      } else if (continuation.stpnt?.p) {
        for (const v of continuation.stpnt.p) par0.push(Number(v));
      } else {
        if (p0Name) par0.push(Number(mergedParams[p0Name] ?? 0));
        if (p1Name) par0.push(Number(mergedParams[p1Name] ?? 0));
      }

      const req = {
        ndim,
        ips,
        irs: continuation.irs ?? (effectiveRestartSp?.lab ?? 0),
        ilp: continuation.ilp ?? 1,
        isw,
        isp: continuation.isp ?? 2,
        nmx: continuation.nmx ?? 200,
        npr: continuation.npr ?? 200,
        ntst: continuation.ntst ?? 50,
        ncol: continuation.ncol ?? 4,
        ds: continuation.ds ?? 0.05,
        dsmin: continuation.dsmin ?? 1e-4,
        dsmax: continuation.dsmax ?? 0.2,
        rl0: continuation.rl0 ?? -1e30,
        rl1: continuation.rl1 ?? 1e30,
        detect_codim2: is2D,
        ...(defaultIcp ? { icp: defaultIcp } : {}),
        ...(iuz.length > 0 ? { iuz, vuz } : {}),
        ...(continuation.stpnt?.u ? { start_u: continuation.stpnt.u } : {}),
        ...(par0.length > 0 ? { par0 } : {}),
        ...(effectiveRestartSp ? { restart_sp: effectiveRestartSp } : {}),
      };

      try {
        res = _callDynJson(M, M._tvb_dyn_continue_custom_json, req);
      } finally {
        delete M._customFunc;
      }
    }

    const elapsedMs = performance.now() - t0;
    if (res.error) {
      throw new Error(res.error);
    }

    const branch = _normalizeBranchPoints(res.points, ips, is2D, fixedPeriod);
    const { specialPoints, restartHandles } = _normalizeSpecialPoints(res.special_points, ndim, ips, is2D);
    return { type: 'result', jobId, branch, specialPoints, restartHandles, elapsedMs };
  }

  throw new Error(`Unknown worker message type: ${msg.type}`);
}

if (typeof self !== 'undefined' && typeof self.postMessage === 'function') {
  self.onmessage = async (event) => {
    const jobId = event.data?.jobId;
    try {
      const reply = await _handleWorkerMessage(event.data);
      self.postMessage(reply);
    } catch (err) {
      self.postMessage({
        type: 'error',
        ...(jobId !== undefined ? { jobId } : {}),
        message: err?.message || String(err),
      });
    }
  };
}
