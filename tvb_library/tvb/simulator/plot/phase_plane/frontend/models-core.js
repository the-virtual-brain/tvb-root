/** Safe exponential that prevents overflow. */
function expClamp(x) {
  return Math.exp(Math.max(-709, Math.min(709, x)));
}

function _sigmoid(x, k, theta) {
  return 1.0 / (1.0 + expClamp(-k * (x - theta)));
}

const MODELS = {
  wilson_cowan: {
    dim: 2,
    stateNames: ["E", "I"],
    stateVars: ["E", "I"],
    display: [0, 1],
    defaultParams: {
      aee: 10.0, aei: 10.0, aie: 10.0, aii: 2.0,
      Pe: -2.0, Pi: -8.0,
      ke: 1.0, ki: 1.0,
      thetae: 4.0, thetai: 4.0,
    },
    paramInfo: {
      aee: [0.0, 20.0, 10.0, "E→E coupling"],
      aei: [0.0, 20.0, 10.0, "I→E coupling"],
      aie: [0.0, 20.0, 10.0, "E→I coupling"],
      aii: [0.0, 20.0, 2.0, "I→I coupling"],
      Pe: [-10.0, 10.0, -2.0, "External E input"],
      Pi: [-10.0, 10.0, -8.0, "External I input"],
      ke: [0.1, 5.0, 1.0, "E sigmoid gain"],
      ki: [0.1, 5.0, 1.0, "I sigmoid gain"],
      thetae: [0.0, 10.0, 4.0, "E sigmoid threshold"],
      thetai: [0.0, 10.0, 4.0, "I sigmoid threshold"],
    },
    defaultXlim: [-0.2, 1.2],
    defaultYlim: [-0.2, 1.2],
    defaultLims: [[-0.2, 1.2], [-0.2, 1.2]],
    f: (_t, [E, I], p) => {
      const Se = (x) => _sigmoid(x, p.ke, p.thetae);
      const Si = (x) => _sigmoid(x, p.ki, p.thetai);
      return [
        -E + Se(p.aee * E - p.aei * I + p.Pe),
        -I + Si(p.aie * E - p.aii * I + p.Pi),
      ];
    },
  },

  fitzhugh_nagumo: {
    dim: 2,
    stateNames: ["v", "w"],
    stateVars: ["v", "w"],
    display: [0, 1],
    defaultParams: { a: 0.7, b: 0.8, epsilon: 0.08, I: 0.5 },
    paramInfo: {
      a: [-1.0, 2.0, 0.7, "Recovery offset"],
      b: [0.0, 2.0, 0.8, "Recovery gain"],
      epsilon: [0.001, 1.0, 0.08, "Time scale (ε)"],
      I: [-2.0, 2.0, 0.5, "External current"],
    },
    defaultXlim: [-3.0, 3.0],
    defaultYlim: [-1.5, 2.0],
    defaultLims: [[-3.0, 3.0], [-1.5, 2.0]],
    f: (_t, [v, w], p) => [
      v - (v * v * v) / 3.0 - w + p.I,
      p.epsilon * (v + p.a - p.b * w),
    ],
  },

  mpr: {
    dim: 2,
    stateNames: ["r", "v"],
    stateVars: ["r", "v"],
    display: [0, 1],
    defaultParams: { delta: 1.0, eta_bar: -5.0, J: 15.0, I: 0.0 },
    paramInfo: {
      delta: [0.01, 5.0, 1.0, "Lorentzian half-width Δ"],
      eta_bar: [-20.0, 10.0, -5.0, "Mean excitability η̄"],
      J: [-20.0, 30.0, 15.0, "Synaptic coupling J"],
      I: [-10.0, 10.0, 0.0, "External input I"],
    },
    defaultXlim: [0.0, 2.0],
    defaultYlim: [-4.0, 2.0],
    defaultLims: [[0.0, 2.0], [-4.0, 2.0]],
    f: (_t, [r, v], p) => {
      const r_eff = Math.max(r, 1e-10);
      const dr = p.delta / Math.PI + 2.0 * r_eff * v;
      const dv = v * v + p.eta_bar + p.J * r_eff + p.I - (Math.PI * r_eff) ** 2;
      return [dr, dv];
    },
  },

  hindmarsh_rose: {
    dim: 3,
    stateNames: ["x", "y", "z"],
    stateVars: ["x", "y", "z"],
    display: [0, 1],
    defaultParams: { a: 1.0, b: 3.0, c: 1.0, d: 5.0, I: 3.0, r: 0.001, s: 4.0, x_r: -1.6 },
    paramInfo: {
      a: [0.5, 2.0, 1.0, "Cubic coefficient a"],
      b: [1.0, 5.0, 3.0, "Quadratic coefficient b"],
      c: [0.0, 2.0, 1.0, "Constant drive c"],
      d: [1.0, 10.0, 5.0, "Quadratic loss d"],
      I: [-2.0, 6.0, 3.0, "Applied current I"],
      r: [0.0001, 0.01, 0.001, "Slow time scale r"],
      s: [1.0, 8.0, 4.0, "Slow gain s"],
      x_r: [-3.0, 0.0, -1.6, "Resting offset x_r"],
    },
    defaultXlim: [-3.0, 3.0],
    defaultYlim: [-20.0, 10.0],
    defaultLims: [[-3.0, 3.0], [-20.0, 10.0], [-1.0, 3.5]],
    f: (_t, [x, y, z], p) => {
      const dx = y - p.a * x * x * x + p.b * x * x - z + p.I;
      const dy = p.c - p.d * x * x - y;
      const dz = p.r * (p.s * (x - p.x_r) - z);
      return [dx, dy, dz];
    },
  },
};

// ═══════════════════════════════════════════════════════════════
//  TVB COMPILED WASM MODEL SPEC (tvb_dyn_core.wasm fast-path)
// ═══════════════════════════════════════════════════════════════

function _getActiveUiWasm() {
  if (typeof getUiWasm === 'function') return getUiWasm();
  return globalThis.__TVB_DYN_UI_WASM__ || null;
}

function _isTvbWasmSpec(spec) {
  return Boolean(spec && typeof spec === 'object' && typeof spec.tvb_model_id === 'number' && spec.tvb_model_id >= 0);
}

function _ensureWasmNeuralOde(M, def) {
  if (!def || def.tvbModelId !== 13) return;
  if (!def.neuralOdeJson) {
    throw new Error('NeuralODE model spec (tvb_model_id=13) is missing neural_ode payload');
  }
  if (M.__lastNeuralOdeJson === def.neuralOdeJson) return;
  if (typeof M._tvb_dyn_set_neural_ode_json !== 'function') {
    throw new Error('tvb_dyn_core WASM missing _tvb_dyn_set_neural_ode_json export');
  }
  const len = M.lengthBytesUTF8(def.neuralOdeJson) + 1;
  let ptr = 0;
  try {
    ptr = M._malloc(len);
    if (!ptr) throw new Error('WASM out of memory');
    M.stringToUTF8(def.neuralOdeJson, ptr, len);
    const rc = M._tvb_dyn_set_neural_ode_json(ptr);
    if (rc !== 0) {
      throw new Error(`tvb_dyn_set_neural_ode_json failed (rc=${rc})`);
    }
    M.__lastNeuralOdeJson = def.neuralOdeJson;
  } finally {
    if (ptr) M._free(ptr);
  }
}

function _evalTvbWasmF(M, modelId, state, paramVec, couplingVec, localCouplingVec, def = null) {
  if (def) _ensureWasmNeuralOde(M, def);
  const ndim = state.length;
  const cLen = couplingVec && couplingVec.length > 0 ? couplingVec.length : 0;
  const lcLen = localCouplingVec && localCouplingVec.length > 0 ? localCouplingVec.length : 0;
  let uPtr = 0;
  let pPtr = 0;
  let cPtr = 0;
  let lcPtr = 0;
  let fPtr = 0;
  try {
    uPtr = M._malloc(Math.max(1, ndim * 8));
    if (!uPtr) throw new Error('WASM out of memory');
    pPtr = M._malloc(Math.max(1, paramVec.length * 8));
    if (!pPtr) throw new Error('WASM out of memory');
    if (cLen > 0) {
      cPtr = M._malloc(cLen * 8);
      if (!cPtr) throw new Error('WASM out of memory');
    }
    if (lcLen > 0) {
      lcPtr = M._malloc(lcLen * 8);
      if (!lcPtr) throw new Error('WASM out of memory');
    }
    fPtr = M._malloc(Math.max(1, ndim * 8));
    if (!fPtr) throw new Error('WASM out of memory');

    M.HEAPF64.set(state, uPtr >>> 3);
    if (paramVec.length > 0) M.HEAPF64.set(paramVec, pPtr >>> 3);
    if (cPtr) M.HEAPF64.set(couplingVec, cPtr >>> 3);
    if (lcPtr) M.HEAPF64.set(localCouplingVec, lcPtr >>> 3);

    const rc = M._tvb_dyn_eval_f(
      modelId, uPtr, pPtr, paramVec.length,
      cPtr, cLen, lcPtr, lcLen, fPtr,
    );
    if (rc !== 0) {
      throw new Error(`tvb_dyn_eval_f failed for model_id=${modelId} (rc=${rc})`);
    }
    const out = new Array(ndim);
    const fOff = fPtr >>> 3;
    for (let i = 0; i < ndim; i++) out[i] = M.HEAPF64[fOff + i];
    return out;
  } finally {
    if (uPtr) M._free(uPtr);
    if (pPtr) M._free(pPtr);
    if (cPtr) M._free(cPtr);
    if (lcPtr) M._free(lcPtr);
    if (fPtr) M._free(fPtr);
  }
}

/** Build a MODELS-compatible entry backed natively by tvb_dyn_core.wasm. */
function compileTvbWasmSpec(spec) {
  const stateVars = Object.keys(spec.state_vars || {});
  const dim = stateVars.length;
  if (dim <= 0) {
    throw new Error('compileTvbWasmSpec: spec.state_vars must be non-empty');
  }
  const paramOrder = Array.isArray(spec.param_order) && spec.param_order.length > 0
    ? [...spec.param_order]
    : Object.keys(spec.parameters || {});

  const defaultParams = {};
  const paramInfo = {};
  if (spec.parameters) {
    for (const [name, info] of Object.entries(spec.parameters)) {
      const defVal = Number(info?.default ?? 0);
      const lo = Array.isArray(info?.range) ? Number(info.range[0]) : defVal - 1;
      const hi = Array.isArray(info?.range) ? Number(info.range[1]) : defVal + 1;
      defaultParams[name] = defVal;
      paramInfo[name] = [lo, hi, defVal, info?.doc || info?.label || ('Parameter ' + name)];
    }
  }

  const defaultLims = stateVars.map((name) => {
    const sv = spec.state_vars[name];
    return sv && Array.isArray(sv.range) && sv.range.length === 2
      ? [Number(sv.range[0]), Number(sv.range[1])]
      : [-5, 5];
  });
  const bounds = stateVars.map((name) => {
    const b = spec.state_vars[name]?.bounds ?? spec.bounds?.[name];
    return Array.isArray(b) && b.length === 2 ? [b[0], b[1]] : null;
  });
  const hasBounds = bounds.some((b) => b !== null);
  const display = Array.isArray(spec.display) && spec.display.length > 0
    ? [...spec.display]
    : (dim > 1 ? [0, 1] : [0]);
  const defaultXlim = defaultLims[display[0]] || [-5, 5];
  const defaultYlim = display.length > 1 ? (defaultLims[display[1]] || [-5, 5]) : [-5, 5];

  const coupling = Array.isArray(spec.coupling) && spec.coupling.length > 0
    ? Float64Array.from(spec.coupling, (v) => Number(v) || 0)
    : null;
  const localCoupling = Array.isArray(spec.local_coupling) && spec.local_coupling.length > 0
    ? Float64Array.from(spec.local_coupling, (v) => Number(v) || 0)
    : null;

  const tvbModelId = spec.tvb_model_id;
  const tvbModelName = spec.tvb_model_name || spec.name || `TVBModel_${tvbModelId}`;
  const neuralOde = spec.neural_ode && typeof spec.neural_ode === 'object' ? spec.neural_ode : null;
  const neuralOdeJson = neuralOde ? JSON.stringify(neuralOde) : null;

  function packParams(params) {
    const vec = new Float64Array(paramOrder.length);
    for (let i = 0; i < paramOrder.length; i++) {
      const k = paramOrder[i];
      const v = params && params[k] !== undefined ? params[k] : defaultParams[k];
      vec[i] = Number(v ?? 0);
    }
    return vec;
  }

  const entry = {
    dim,
    stateNames: stateVars,
    stateVars,
    display,
    defaultParams,
    paramInfo,
    defaultXlim: [...defaultXlim],
    defaultYlim: [...defaultYlim],
    defaultLims: defaultLims.map((l) => [...l]),
    bounds: hasBounds ? bounds : null,
    isTvbWasm: true,
    tvbModelId,
    tvbModelName,
    neuralOde,
    neuralOdeJson,
    paramOrder,
    coupling,
    localCoupling,
    packParams,
    f: null,
    _paramNames: paramOrder,
  };

  entry.f = function f(_t, state, params) {
    const M = _getActiveUiWasm();
    if (!M) {
      const err = new Error(`TVB WASM engine is loading for ${tvbModelName}…`);
      err.isWasmPending = true;
      throw err;
    }
    const pVec = packParams(params);
    return _evalTvbWasmF(M, tvbModelId, state, pVec, coupling, localCoupling, entry);
  };

  return entry;
}

// ═══════════════════════════════════════════════════════════════
//  CUSTOM MODEL COMPILATION (nerdamer on UI thread / js_equations in worker)
// ═══════════════════════════════════════════════════════════════

const _SAFE_IDENT_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;
const _FORBIDDEN_IDENTIFIERS = new Set([
  'break', 'case', 'catch', 'class', 'const', 'continue', 'debugger', 'default',
  'delete', 'do', 'else', 'enum', 'export', 'extends', 'false', 'finally', 'for',
  'function', 'if', 'import', 'in', 'instanceof', 'let', 'new', 'null', 'return',
  'super', 'switch', 'this', 'throw', 'true', 'try', 'typeof', 'var', 'void',
  'while', 'with', 'yield', 'await', 'async', 'static', 'implements', 'interface',
  'package', 'private', 'protected', 'public', 'arguments', 'eval',
  'constructor', '__proto__', 'prototype', 'toString', 'valueOf', 'hasOwnProperty',
  'Function', 'Object', 'Array', 'Proxy', 'Reflect', 'Symbol', 'Promise',
  'window', 'self', 'globalThis', 'global', 'document', 'location', 'navigator',
  'fetch', 'XMLHttpRequest', 'WebSocket', 'Worker', 'importScripts', 'process',
  'require', 'module', 'exports', 'Math', 'Number', 'String', 'Boolean', 'JSON',
  'Infinity', 'NaN', 'undefined',
]);

function isSafeIdentifier(name) {
  return typeof name === 'string' && _SAFE_IDENT_RE.test(name) && !_FORBIDDEN_IDENTIFIERS.has(name);
}

function _assertSafeIdentifier(name, kind = 'identifier') {
  if (!isSafeIdentifier(name)) {
    throw new Error(`Invalid or unsafe ${kind} name: ${JSON.stringify(name)}`);
  }
}

function _safe_exp(x) {
  return Math.exp(Math.max(-709, Math.min(709, x)));
}

function _step(x) {
  return x >= 0 ? 1 : 0;
}

function _heaviside(x) {
  return x > 0 ? 1 : (x < 0 ? 0 : 0.5);
}

function _rww_H(x, d) {
  return Math.abs(d * x) < 1e-7
    ? 1 / d
    : x / (1 - Math.exp(Math.max(-709, Math.min(709, -d * x))));
}

/** Validate all state, parameter, and custom-function identifiers in a custom model spec. */
function _validateCustomSpecIdentifiers(spec) {
  const stateVars = Object.keys(spec.state_vars || {});
  if (stateVars.length === 0) {
    throw new Error('compileModelSpec: spec.state_vars must be non-empty');
  }
  const paramNames = Object.keys(spec.parameters || {});
  for (const name of stateVars) _assertSafeIdentifier(name, 'state variable');
  for (const name of paramNames) _assertSafeIdentifier(name, 'parameter');

  if (spec.custom_functions && typeof spec.custom_functions === 'object') {
    for (const [fname, entry] of Object.entries(spec.custom_functions)) {
      _assertSafeIdentifier(fname, 'custom function');
      const vars = Array.isArray(entry?.vars) ? entry.vars : [];
      for (const v of vars) _assertSafeIdentifier(v, 'custom function argument');
    }
  }
  if (spec.js_custom_functions && typeof spec.js_custom_functions === 'object') {
    for (const [fname, entry] of Object.entries(spec.js_custom_functions)) {
      _assertSafeIdentifier(fname, 'custom function');
      if (entry && typeof entry === 'object' && Array.isArray(entry.vars)) {
        for (const v of entry.vars) _assertSafeIdentifier(v, 'custom function argument');
      }
    }
  }
  return { stateVars, paramNames };
}

/** Topological sort of custom functions based on dependency graph.
 *
 *  @param {Object} cfDict - {name: {vars: [...], expr: "..."}}
 *  @returns {Array} [[name, vars, exprStr], ...] in dependency order
 */
function sortCustomFunctions(cfDict) {
  if (!cfDict || Object.keys(cfDict).length === 0) return [];
  const names = Object.keys(cfDict);
  const visited = {};
  const ordered = [];

  function visit(name, path) {
    if (visited[name]) return;
    if (path.has(name)) {
      console.warn('Circular dependency in custom_functions involving', name);
      return;
    }
    path.add(name);
    const entry = cfDict[name];
    const expr = (entry && entry.expr) || '';
    for (const other of names) {
      if (other !== name && expr.includes(other)) {
        visit(other, path);
      }
    }
    path.delete(name);
    visited[name] = true;
    ordered.push([name, (entry && entry.vars) || [], expr]);
  }

  for (const name of names) {
    if (!visited[name]) visit(name, new Set());
  }
  return ordered;
}

let _builtinMathRegistered = false;
/** Register safe_exp, step, and rww_H in nerdamer's parser and Math2 compiler scope. */
function registerBuiltinMathHelpers() {
  if (_builtinMathRegistered || typeof nerdamer === 'undefined') return;
  const core = nerdamer.getCore();
  core.Math2.safe_exp = function safe_exp(x) {
    return Math.exp(Math.max(-709, Math.min(709, x)));
  };
  core.Math2.step = function step(x) {
    return x >= 0 ? 1 : 0;
  };
  core.Math2.rww_H = function rww_H(x, d) {
    return Math.abs(d * x) < 1e-7
      ? 1 / d
      : x / (1 - Math.exp(Math.max(-709, Math.min(709, -d * x))));
  };
  const wrap = (name) => (...args) => {
    const flat = args.length === 1 && Array.isArray(args[0]) ? args[0] : args;
    return core.PARSER.symfunction(name, flat);
  };
  core.PARSER.functions.safe_exp = [wrap('safe_exp'), 1];
  core.PARSER.functions.step = [wrap('step'), 1];
  core.PARSER.functions.rww_H = [wrap('rww_H'), [1, 2]];
  _builtinMathRegistered = true;
}

/** Register custom functions with nerdamer in topological order.
 *
 *  @param {Object} cfDict - {name: {vars: [...], expr: "..."}}
 */
function registerCustomFunctions(cfDict) {
  registerBuiltinMathHelpers();
  if (!cfDict || Object.keys(cfDict).length === 0) return;
  const ordered = sortCustomFunctions(cfDict);
  for (const [name, vars, body] of ordered) {
    _assertSafeIdentifier(name, 'custom function');
    for (const v of vars) _assertSafeIdentifier(v, 'custom function argument');
    try {
      nerdamer.setFunction(name, vars, body);
    } catch (e) {
      console.warn('Failed to register custom function', name, e);
    }
  }
}

// ═══════════════════════════════════════════════════════════════
//  CSP-SAFE MATH EXPRESSION COMPILER (zero eval / zero Function)
// ═══════════════════════════════════════════════════════════════

const _SAFE_MATH_FNS = Object.freeze({
  safe_exp: _safe_exp,
  step: _step,
  rww_H: _rww_H,
  __heaviside__: _heaviside,
});

function _tokenizeMathJs(src) {
  const tokens = [];
  const n = src.length;
  let i = 0;
  while (i < n) {
    const ch = src[i];
    if (ch <= ' ') { i++; continue; }
    // Number literal
    if ((ch >= '0' && ch <= '9') || (ch === '.' && i + 1 < n && src[i + 1] >= '0' && src[i + 1] <= '9')) {
      const start = i;
      while (i < n && src[i] >= '0' && src[i] <= '9') i++;
      if (i < n && src[i] === '.') {
        i++;
        while (i < n && src[i] >= '0' && src[i] <= '9') i++;
      }
      if (i < n && (src[i] === 'e' || src[i] === 'E')) {
        i++;
        if (i < n && (src[i] === '+' || src[i] === '-')) i++;
        const expStart = i;
        while (i < n && src[i] >= '0' && src[i] <= '9') i++;
        if (i === expStart) throw new Error(`Invalid number exponent at position ${start}`);
      }
      tokens.push({ t: 'num', v: Number(src.slice(start, i)) });
      continue;
    }
    // Identifier
    if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch === '_' || ch === '$') {
      const start = i++;
      while (i < n && /[A-Za-z0-9_$]/.test(src[i])) i++;
      tokens.push({ t: 'id', v: src.slice(start, i) });
      continue;
    }
    // 3-char operators
    const tri = src.slice(i, i + 3);
    if (tri === '===' || tri === '!==') {
      tokens.push({ t: 'op', v: tri });
      i += 3;
      continue;
    }
    // 2-char operators
    const duo = src.slice(i, i + 2);
    if (duo === '**' || duo === '<=' || duo === '>=' || duo === '==' || duo === '!=' || duo === '&&' || duo === '||' || duo === '=>') {
      tokens.push({ t: 'op', v: duo });
      i += 2;
      continue;
    }
    // Single-char operators & punctuation
    if ('+-*/%<>!?:().,;={}'.includes(ch)) {
      tokens.push({ t: 'op', v: ch });
      i++;
      continue;
    }
    throw new Error(`Unexpected character ${JSON.stringify(ch)} in JS equation`);
  }
  tokens.push({ t: 'eof', v: '' });
  return tokens;
}

function _compileMathExpr(src, customFns) {
  const tokens = _tokenizeMathJs(src);
  let pos = 0;
  const MAX_DEPTH = 128;

  const peek = (off = 0) => tokens[pos + off] || tokens[tokens.length - 1];
  const eat = (type, val = null) => {
    const tok = peek();
    if (tok.t !== type || (val !== null && tok.v !== val)) {
      throw new Error(`Expected ${val ?? type}, got ${JSON.stringify(tok.v || tok.t)}`);
    }
    pos++;
    return tok;
  };
  const match = (type, val) => {
    const tok = peek();
    if (tok.t === type && tok.v === val) { pos++; return true; }
    return false;
  };

  function parseBlock(depth) {
    if (depth > MAX_DEPTH) throw new Error('Expression nesting depth exceeded');
    eat('op', '{');
    const stmts = [];
    while (!match('op', '}')) {
      if (peek().t === 'eof') throw new Error('Unterminated block in JS equation');
      if (peek().t === 'id' && (peek().v === 'var' || peek().v === 'let' || peek().v === 'const')) {
        pos++;
        const vname = eat('id').v;
        eat('op', '=');
        const initFn = parseTernary(depth + 1);
        match('op', ';');
        stmts.push({ kind: 'decl', name: vname, fn: initFn });
      } else if (peek().t === 'id' && peek().v === 'return') {
        pos++;
        const retFn = parseTernary(depth + 1);
        match('op', ';');
        stmts.push({ kind: 'ret', fn: retFn });
      } else {
        const exprFn = parseTernary(depth + 1);
        match('op', ';');
        stmts.push({ kind: 'expr', fn: exprFn });
      }
    }
    return (env) => {
      const localEnv = Object.create(env);
      for (const s of stmts) {
        if (s.kind === 'decl') localEnv[s.name] = s.fn(localEnv);
        else if (s.kind === 'ret') return s.fn(localEnv);
        else s.fn(localEnv);
      }
      return 0;
    };
  }

  function parseTernary(depth) {
    if (depth > MAX_DEPTH) throw new Error('Expression nesting depth exceeded');
    const cond = parseOr(depth + 1);
    if (match('op', '?')) {
      const thenFn = parseTernary(depth + 1);
      eat('op', ':');
      const elseFn = parseTernary(depth + 1);
      return (env) => (cond(env) ? thenFn(env) : elseFn(env));
    }
    return cond;
  }

  function parseOr(depth) {
    let left = parseAnd(depth + 1);
    while (match('op', '||')) {
      const rhs = parseAnd(depth + 1);
      const lhs = left;
      left = (env) => lhs(env) || rhs(env);
    }
    return left;
  }

  function parseAnd(depth) {
    let left = parseEq(depth + 1);
    while (match('op', '&&')) {
      const rhs = parseEq(depth + 1);
      const lhs = left;
      left = (env) => lhs(env) && rhs(env);
    }
    return left;
  }

  function parseEq(depth) {
    let left = parseRel(depth + 1);
    while (peek().t === 'op' && (peek().v === '===' || peek().v === '!==' || peek().v === '==' || peek().v === '!=')) {
      const op = tokens[pos++].v;
      const rhs = parseRel(depth + 1);
      const lhs = left;
      if (op === '===' || op === '==') left = (env) => lhs(env) === rhs(env);
      else left = (env) => lhs(env) !== rhs(env);
    }
    return left;
  }

  function parseRel(depth) {
    let left = parseAdd(depth + 1);
    while (peek().t === 'op' && (peek().v === '<' || peek().v === '<=' || peek().v === '>' || peek().v === '>=')) {
      const op = tokens[pos++].v;
      const rhs = parseAdd(depth + 1);
      const lhs = left;
      if (op === '<') left = (env) => lhs(env) < rhs(env);
      else if (op === '<=') left = (env) => lhs(env) <= rhs(env);
      else if (op === '>') left = (env) => lhs(env) > rhs(env);
      else left = (env) => lhs(env) >= rhs(env);
    }
    return left;
  }

  function parseAdd(depth) {
    let left = parseMul(depth + 1);
    while (peek().t === 'op' && (peek().v === '+' || peek().v === '-')) {
      const op = tokens[pos++].v;
      const rhs = parseMul(depth + 1);
      const lhs = left;
      left = op === '+' ? (env) => lhs(env) + rhs(env) : (env) => lhs(env) - rhs(env);
    }
    return left;
  }

  function parseMul(depth) {
    let left = parseUnary(depth + 1);
    while (peek().t === 'op' && (peek().v === '*' || peek().v === '/' || peek().v === '%')) {
      const op = tokens[pos++].v;
      const rhs = parseUnary(depth + 1);
      const lhs = left;
      if (op === '*') left = (env) => lhs(env) * rhs(env);
      else if (op === '/') left = (env) => lhs(env) / rhs(env);
      else left = (env) => lhs(env) % rhs(env);
    }
    return left;
  }

  function parseUnary(depth) {
    if (depth > MAX_DEPTH) throw new Error('Expression nesting depth exceeded');
    if (match('op', '+')) { const fn = parseUnary(depth + 1); return (env) => +fn(env); }
    if (match('op', '-')) { const fn = parseUnary(depth + 1); return (env) => -fn(env); }
    if (match('op', '!')) { const fn = parseUnary(depth + 1); return (env) => !fn(env); }
    return parsePow(depth + 1);
  }

  function parsePow(depth) {
    const base = parsePrimary(depth + 1);
    if (match('op', '**')) {
      const exp = parseUnary(depth + 1);
      return (env) => base(env) ** exp(env);
    }
    return base;
  }

  function parseArgList(depth) {
    const args = [];
    if (!match('op', ')')) {
      do {
        args.push(parseTernary(depth + 1));
      } while (match('op', ','));
      eat('op', ')');
    }
    return args;
  }

  function parsePrimary(depth) {
    if (depth > MAX_DEPTH) throw new Error('Expression nesting depth exceeded');
    const tok = peek();
    if (tok.t === 'num') {
      pos++;
      const val = tok.v;
      return () => val;
    }
    if (tok.t === 'id') {
      pos++;
      const name = tok.v;
      if (name === 'true') return () => true;
      if (name === 'false') return () => false;
      if (name === 'NaN') return () => Number.NaN;
      if (name === 'Infinity') return () => Number.POSITIVE_INFINITY;
      if (name === 'Math' && match('op', '.')) {
        const prop = eat('id').v;
        if (!Object.prototype.hasOwnProperty.call(Math, prop)) {
          throw new Error(`Unsupported Math property: Math.${prop}`);
        }
        const member = Math[prop];
        if (match('op', '(')) {
          if (typeof member !== 'function') {
            throw new Error(`Math.${prop} is not a function`);
          }
          const argFns = parseArgList(depth + 1);
          return (env) => member(...argFns.map((f) => f(env)));
        }
        return () => member;
      }
      if (match('op', '(')) {
        const argFns = parseArgList(depth + 1);
        if (Object.prototype.hasOwnProperty.call(_SAFE_MATH_FNS, name)) {
          const fn = _SAFE_MATH_FNS[name];
          return (env) => fn(...argFns.map((f) => f(env)));
        }
        if (customFns && Object.prototype.hasOwnProperty.call(customFns, name)) {
          const fn = customFns[name];
          return (env) => fn(env, argFns.map((f) => f(env)));
        }
        throw new Error(`Unsupported function call: ${name}`);
      }
      return (env) => env[name];
    }
    if (match('op', '(')) {
      // Zero-arg arrow function: () => { ... } or () => expr
      if (peek().t === 'op' && peek().v === ')' && peek(1).t === 'op' && peek(1).v === '=>') {
        pos += 2;
        const bodyFn = peek().t === 'op' && peek().v === '{' ? parseBlock(depth + 1) : parseTernary(depth + 1);
        eat('op', ')');
        if (match('op', '(')) {
          eat('op', ')');
          return bodyFn;
        }
        throw new Error('Arrow functions are only supported as immediately-invoked expressions');
      }
      // Single-arg arrow function: (v => expr)
      if (peek().t === 'id' && peek(1).t === 'op' && peek(1).v === '=>') {
        const argName = tokens[pos++].v;
        pos++; // '=>'
        const bodyFn = parseTernary(depth + 1);
        eat('op', ')');
        if (match('op', '(')) {
          const callArgs = parseArgList(depth + 1);
          if (callArgs.length !== 1) {
            throw new Error('Arrow IIFE expects exactly 1 argument');
          }
          const argExpr = callArgs[0];
          return (env) => {
            const sub = Object.create(env);
            sub[argName] = argExpr(env);
            return bodyFn(sub);
          };
        }
        throw new Error('Arrow functions are only supported as immediately-invoked expressions');
      }
      const inner = parseTernary(depth + 1);
      eat('op', ')');
      return inner;
    }
    throw new Error(`Unexpected token ${JSON.stringify(tok.v || tok.t)} in JS equation`);
  }

  const root = parseTernary(0);
  if (peek().t !== 'eof') {
    throw new Error(`Unexpected trailing token ${JSON.stringify(peek().v)} in JS equation`);
  }
  return root;
}

function _parseCustomFunctionEntry(entry, fname) {
  const trimmed = entry.trim();
  const header = /^function\s+[A-Za-z_]\w*\s*\(([^)]*)\)\s*\{/.exec(trimmed);
  if (!header || !trimmed.endsWith('}')) {
    throw new Error(`Unsupported js_custom_functions format for ${fname}`);
  }
  const inner = trimmed.slice(header[0].length, -1).trim();
  const retPrefix = /^return(?:\s+|(?=\())/.exec(inner);
  if (!retPrefix || !inner.endsWith(';')) {
    throw new Error(`Unsupported js_custom_functions format for ${fname}`);
  }
  const bodyExpr = inner.slice(retPrefix[0].length, -1).trim();
  if (!bodyExpr) {
    throw new Error(`Unsupported js_custom_functions format for ${fname}`);
  }
  const rawArgs = header[1].trim();
  const vars = rawArgs ? rawArgs.split(',').map((s) => s.trim()) : [];
  return { vars, bodyExpr };
}

/** Compile pre-lowered spec.js_equations (+ optional spec.js_custom_functions) without Nerdamer or eval/Function. */
function _compileJsEquations(spec, stateVars, allArgNames) {
  const jsEqs = spec.js_equations;
  if (!jsEqs || typeof jsEqs !== 'object' || Object.keys(jsEqs).length === 0) {
    throw new Error('compileModelSpec: js_equations is required when Nerdamer is unavailable');
  }
  const customFns = Object.create(null);
  if (spec.js_custom_functions && typeof spec.js_custom_functions === 'object') {
    const cfDefs = [];
    for (const [fname, entry] of Object.entries(spec.js_custom_functions)) {
      _assertSafeIdentifier(fname, 'custom function');
      let vars = [];
      let bodyExpr = null;
      if (typeof entry === 'string') {
        ({ vars, bodyExpr } = _parseCustomFunctionEntry(entry, fname));
      } else if (entry && typeof entry === 'object' && typeof entry.expr === 'string') {
        vars = Array.isArray(entry.vars) ? entry.vars : [];
        bodyExpr = entry.expr;
      } else {
        throw new Error(`Invalid js_custom_functions entry for ${fname}`);
      }
      for (const v of vars) _assertSafeIdentifier(v, 'custom function argument');
      cfDefs.push({ fname, vars, bodyExpr });
    }
    for (const { fname } of cfDefs) {
      customFns[fname] = null;
    }
    for (const { fname, vars, bodyExpr } of cfDefs) {
      const compiledBody = _compileMathExpr(bodyExpr, customFns);
      customFns[fname] = (parentEnv, callArgs) => {
        const localEnv = Object.create(parentEnv);
        for (let i = 0; i < vars.length; i++) {
          localEnv[vars[i]] = callArgs[i];
        }
        return compiledBody(localEnv);
      };
    }
  }

  const compiledEqs = {};
  const rawExprs = {};
  for (const name of stateVars) {
    const jsExpr = jsEqs[name];
    rawExprs[name] = (spec.equations && spec.equations[name]) || jsExpr || '0';
    if (jsExpr === undefined || jsExpr === null) {
      compiledEqs[name] = () => 0;
      continue;
    }
    if (typeof jsExpr !== 'string') {
      throw new Error(`Invalid js_equations entry for ${name}`);
    }
    try {
      const evalFn = _compileMathExpr(jsExpr, customFns);
      compiledEqs[name] = (...vals) => {
        const env = Object.create(null);
        for (let i = 0; i < allArgNames.length; i++) {
          env[allArgNames[i]] = vals[i];
        }
        return evalFn(env);
      };
    } catch (e) {
      throw new Error(`Cannot compile JS equation for ${name}: ${e.message}`);
    }
  }
  return { compiledEqs, rawExprs };
}

function _extractSimpleReturnExpr(body) {
  const retPrefix = /^return(?:\s+|(?=\())/.exec(body);
  if (!retPrefix) return null;
  let expr = body.slice(retPrefix[0].length).trim();
  if (expr.endsWith(';')) {
    expr = expr.slice(0, -1).trim();
  }
  return expr || null;
}

/** Lower a custom spec's equations via Nerdamer into spec.js_equations for worker transfer. */
function lowerSpecToJsEquations(spec) {
  if (!spec || typeof spec !== 'object' || _isTvbWasmSpec(spec)) return spec;
  if (spec.js_equations && Object.keys(spec.js_equations).length > 0) return spec;
  if (typeof nerdamer === 'undefined') return spec;
  const compiled = compileModelSpec(spec);
  const js_equations = {};
  for (const name of compiled.stateVars) {
    const fn = compiled._compiledEqs?.[name];
    if (typeof fn !== 'function') {
      js_equations[name] = '0';
      continue;
    }
    const src = fn.toString();
    const openBrace = src.indexOf('{');
    const closeBrace = src.lastIndexOf('}');
    const body = openBrace >= 0 && closeBrace > openBrace
      ? src.slice(openBrace + 1, closeBrace).trim()
      : 'return 0;';
    const simpleExpr = _extractSimpleReturnExpr(body);
    js_equations[name] = simpleExpr !== null ? simpleExpr : `(() => { ${body} })()`;
  }
  return { ...spec, js_equations };
}

/** Compile a model_spec dict into a MODELS-compatible entry.
 *
 *  @param {Object} spec - model_spec dict from Python or custom editor
 *  @returns {Object} modelEntry with same shape as MODELS entries
 */
function compileModelSpec(spec) {
  if (_isTvbWasmSpec(spec)) {
    return compileTvbWasmSpec(spec);
  }
  const hasEqs = Boolean(spec && spec.equations && Object.keys(spec.equations).length > 0);
  const hasJsEqs = Boolean(spec && spec.js_equations && Object.keys(spec.js_equations).length > 0);
  if (!spec || (!hasEqs && !hasJsEqs)) {
    throw new Error('compileModelSpec: invalid or empty spec: ' + JSON.stringify(spec));
  }

  const { stateVars, paramNames } = _validateCustomSpecIdentifiers(spec);
  const dim = stateVars.length;
  const allArgNames = [...stateVars, ...paramNames];

  let compiledEqs;
  let rawExprs;
  if (typeof nerdamer === 'undefined' || (!hasEqs && hasJsEqs)) {
    ({ compiledEqs, rawExprs } = _compileJsEquations(spec, stateVars, allArgNames));
  } else {
    registerCustomFunctions(spec.custom_functions);
    compiledEqs = {};
    rawExprs = {};
    for (const name of stateVars) {
      const exprStr = spec.equations[name];
      rawExprs[name] = exprStr || '0';
      if (exprStr === undefined || exprStr === null) {
        compiledEqs[name] = () => 0;
        continue;
      }
      try {
        compiledEqs[name] = nerdamer(exprStr).buildFunction(allArgNames);
      } catch (e) {
        throw new Error(`Cannot compile equation for ${name}: ${e.message}`);
      }
    }
  }

  // Full N-dimensional RHS
  function f(t, state, params) {
    const args = [];
    for (let i = 0; i < dim; i++) args.push(state[i]);
    for (const pn of paramNames) args.push(params[pn] !== undefined ? params[pn] : 0);
    const result = [];
    for (const name of stateVars) result.push(compiledEqs[name](...args));
    return result;
  }

  const display = spec.display || [0, Math.min(1, dim - 1)];
  const defaultParams = {};
  const paramInfo = {};
  if (spec.parameters) {
    for (const [name, info] of Object.entries(spec.parameters)) {
      defaultParams[name] = info.default;
      const range = Array.isArray(info.range) && info.range.length === 2
        ? info.range
        : [Number(info.default ?? 0) - 1, Number(info.default ?? 0) + 1];
      paramInfo[name] = [range[0], range[1], info.default, info.doc || ('Parameter ' + name)];
    }
  }

  const defaultLims = stateVars.map((name) => {
    const sv = spec.state_vars[name];
    return sv && sv.range ? [...sv.range] : [-5, 5];
  });
  const bounds = stateVars.map((name) => {
    const b = spec.state_vars[name]?.bounds ?? spec.bounds?.[name];
    return Array.isArray(b) && b.length === 2 ? [b[0], b[1]] : null;
  });
  const hasBounds = bounds.some((b) => b !== null);
  const defaultXlim = defaultLims[display[0]] || [-5, 5];
  const defaultYlim = display.length > 1 ? (defaultLims[display[1]] || [-5, 5]) : [-5, 5];

  return {
    dim,
    stateNames: stateVars,
    stateVars,
    display,
    defaultParams,
    paramInfo,
    defaultXlim: [...defaultXlim],
    defaultYlim: [...defaultYlim],
    defaultLims: defaultLims.map((l) => [...l]),
    bounds: hasBounds ? bounds : null,
    isTvbWasm: false,
    f,
    _compiledEqs: compiledEqs,
    _rawExprs: rawExprs,
    _allArgNames: allArgNames,
    _paramNames: paramNames,
  };
}

/** Resolve a model key or custom/TVB model spec to a model definition entry.
 *
 *  @param {string} modelName - key in MODELS, TVB model class name, or 'custom'
 *  @param {Object} [spec] - model_spec dict when using a TVB WASM or custom ODE model
 *  @returns {Object} model definition entry
 */
function resolveModel(modelName, spec) {
  if (_isTvbWasmSpec(spec)) return compileTvbWasmSpec(spec);
  if (modelName === 'custom') return compileModelSpec(spec);
  const hasCustomEqs = Boolean(
    (spec?.equations && Object.keys(spec.equations).length > 0) ||
    (spec?.js_equations && Object.keys(spec.js_equations).length > 0)
  );
  if (hasCustomEqs && !(modelName in MODELS)) {
    return compileModelSpec(spec);
  }
  const def = MODELS[modelName];
  if (!def) throw new Error('Unknown model: ' + modelName);
  return def;
}
