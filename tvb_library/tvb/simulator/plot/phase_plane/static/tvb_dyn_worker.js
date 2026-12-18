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
async function Module(moduleArg={}){var Module=moduleArg;var ENVIRONMENT_IS_WEB=!!globalThis.window;var ENVIRONMENT_IS_WORKER=!!globalThis.WorkerGlobalScope;var ENVIRONMENT_IS_NODE=globalThis.process?.versions?.node&&globalThis.process?.type!="renderer";if(ENVIRONMENT_IS_NODE){const{createRequire}=await(import("node:module"));var require=createRequire((typeof self !== "undefined" && self.location && self.location.href ? self.location.href : "file:///"))}var quit_=(status,toThrow)=>{throw toThrow};var _scriptName=(typeof self !== "undefined" && self.location && self.location.href ? self.location.href : "file:///");var scriptDirectory="";function locateFile(path){if(Module["locateFile"])return Module["locateFile"](path,scriptDirectory);return scriptDirectory+path}var readAsync,readBinary;if(ENVIRONMENT_IS_NODE){var fs=require("node:fs");if(_scriptName.startsWith("file:"))scriptDirectory=require("node:path").dirname(require("node:url").fileURLToPath(_scriptName))+"/";readBinary=filename=>{filename=isFileURI(filename)?new URL(filename):filename;var ret=fs.readFileSync(filename);return ret};readAsync=async(filename,binary=true)=>{filename=isFileURI(filename)?new URL(filename):filename;var ret=fs.readFileSync(filename,binary?void 0:"utf8");return ret};if(process.argv.length>1)process.argv[1].replace(/\\/g,"/");process.argv.slice(2);quit_=(status,toThrow)=>{process.exitCode=status;throw toThrow}}else if(ENVIRONMENT_IS_WEB||ENVIRONMENT_IS_WORKER){try{scriptDirectory=new URL(".",_scriptName).href}catch{}if(ENVIRONMENT_IS_WORKER)readBinary=url=>{var xhr=new XMLHttpRequest;xhr.open("GET",url,false);xhr.responseType="arraybuffer";xhr.send(null);return new Uint8Array(xhr.response)};readAsync=async url=>{var response=await fetch(url,{credentials:"same-origin"});if(response.ok)return response.arrayBuffer();throw new Error(response.status+" : "+response.url)}}var out=console.log.bind(console);var err=console.error.bind(console);var ABORT=false;var isFileURI=filename=>filename.startsWith("file://");var runtimeInitialized=false;function getMemoryBuffer(){return wasmMemory.buffer}function updateMemoryViews(){if(HEAP8?.buffer?.resizable)return;var b=getMemoryBuffer();HEAP8=new Int8Array(b);HEAP16=new Int16Array(b);HEAPU8=new Uint8Array(b);Module["HEAP32"]=HEAP32=new Int32Array(b);HEAPU32=new Uint32Array(b);Module["HEAPF64"]=new Float64Array(b);HEAP64=new BigInt64Array(b)}function preRun(){var preRun=Module["preRun"];if(preRun){if(typeof preRun==="function")preRun=[preRun];onPreRuns.push(...preRun)}callRuntimeCallbacks(onPreRuns)}function initRuntime(){runtimeInitialized=true;if(!Module["noFSInit"]&&!FS.initialized)FS.init();TTY.init();wasmExports["__wasm_call_ctors"]();FS.ignorePermissions=false}function postRun(){var postRun=Module["postRun"];if(postRun){if(typeof postRun==="function")postRun=[postRun];onPostRuns.push(...postRun)}callRuntimeCallbacks(onPostRuns)}function abort(what){Module["onAbort"]?.(what);what=`Aborted(${what})`;err(what);ABORT=true;what+=". Build with -sASSERTIONS for more info.";if(runtimeInitialized)___trap();throw new WebAssembly.RuntimeError(what)}var wasmBinaryFile;function findWasmBinary(){if(Module["locateFile"])return locateFile("tvb_dyn_core.wasm");return new URL("tvb_dyn_core.wasm",(typeof self !== "undefined" && self.location && self.location.href ? self.location.href : "file:///")).href}function getBinarySync(file){if(readBinary)return readBinary(file);throw"both async and sync fetching of the wasm failed"}async function getWasmBinary(binaryFile){if(true)try{return await readAsync(binaryFile)}catch{}return getBinarySync(binaryFile)}async function instantiateArrayBuffer(binaryFile,imports){try{var binary=await getWasmBinary(binaryFile);var instance=await WebAssembly.instantiate(binary,imports);return instance}catch(reason){err(`failed to asynchronously prepare wasm: ${reason}`);abort(reason)}}async function instantiateAsync(binary,binaryFile,imports){if(!binary&&!ENVIRONMENT_IS_NODE)try{var response=fetch(binaryFile,{credentials:"same-origin"});var instantiationResult=await WebAssembly.instantiateStreaming(response,imports);return instantiationResult}catch(reason){err(`wasm streaming compile failed: ${reason}`);err("falling back to ArrayBuffer instantiation")}return instantiateArrayBuffer(binaryFile,imports)}function getWasmImports(){var imports={env:wasmImports,wasi_snapshot_preview1:wasmImports};return imports}class ExitStatus{name="ExitStatus";constructor(status){this.message=`Program terminated with exit(${status})`;this.status=status}}var HEAP8;var callRuntimeCallbacks=callbacks=>{while(callbacks.length>0)callbacks.shift()(Module)};var onPostRuns=[];var onPreRuns=[];var noExitRuntime=true;var FS_createDataFile=(...args)=>FS.createDataFile(...args);var preloadPlugins=[];var FS_handledByPreloadPlugin=async(byteArray,fullname)=>{if(typeof Browser!=="undefined")Browser.init();for(var plugin of preloadPlugins)if(plugin["canHandle"](fullname))return plugin["handle"](byteArray,fullname);return byteArray};var PATH={isAbs:path=>path.charAt(0)==="/",splitPath:filename=>/^(\/?|)([\s\S]*?)((?:\.{1,2}|[^\/]+?|)(\.[^.\/]*|))(?:[\/]*)$/.exec(filename).slice(1),normalizeArray:(parts,allowAboveRoot)=>{var up=0;for(var i=parts.length-1;i>=0;i--){var last=parts[i];if(last===".")parts.splice(i,1);else if(last===".."){parts.splice(i,1);up++}else if(up){parts.splice(i,1);up--}}if(allowAboveRoot)for(;up;up--)parts.unshift("..");return parts},normalize:path=>{var isAbsolute=PATH.isAbs(path),trailingSlash=path.slice(-1)==="/";path=PATH.normalizeArray(path.split("/").filter(p=>!!p),!isAbsolute).join("/");if(!path&&!isAbsolute)path=".";if(path&&trailingSlash)path+="/";return(isAbsolute?"/":"")+path},dirname:path=>{var result=PATH.splitPath(path),root=result[0],dir=result[1];if(!root&&!dir)return".";if(dir)dir=dir.slice(0,-1);return root+dir},basename:path=>path&&path.match(/([^\/]+|\/)\/*$/)[1],join:(...paths)=>PATH.normalize(paths.join("/")),join2:(l,r)=>PATH.normalize(l+"/"+r)};var PATH_FS={resolve:(...args)=>{var resolvedPath="",resolvedAbsolute=false;for(var i=args.length-1;i>=-1&&!resolvedAbsolute;i--){var path=i>=0?args[i]:FS.cwd();if(typeof path!=="string")throw new TypeError("Arguments to path.resolve must be strings");else if(!path)return"";resolvedPath=path+"/"+resolvedPath;resolvedAbsolute=PATH.isAbs(path)}resolvedPath=PATH.normalizeArray(resolvedPath.split("/").filter(p=>!!p),!resolvedAbsolute).join("/");return(resolvedAbsolute?"/":"")+resolvedPath||"."},relative:(from,to)=>{from=PATH_FS.resolve(from).slice(1);to=PATH_FS.resolve(to).slice(1);function trim(arr){var start=0;for(;start<arr.length;start++)if(arr[start]!=="")break;var end=arr.length-1;for(;end>=0;end--)if(arr[end]!=="")break;if(start>end)return[];return arr.slice(start,end-start+1)}var fromParts=trim(from.split("/"));var toParts=trim(to.split("/"));var length=Math.min(fromParts.length,toParts.length);var samePartsLength=length;for(var i=0;i<length;i++)if(fromParts[i]!==toParts[i]){samePartsLength=i;break}var outputParts=[];for(i=samePartsLength;i<fromParts.length;i++)outputParts.push("..");outputParts=outputParts.concat(toParts.slice(samePartsLength));return outputParts.join("/")}};var dependenciesPromise=null;var dependenciesPromiseResolve=null;var resolveRunDependencies=async()=>dependenciesPromise;var runDependencies=0;var removeRunDependency=()=>{runDependencies--;Module["monitorRunDependencies"]?.(runDependencies);if(!runDependencies)dependenciesPromiseResolve()};var addRunDependency=()=>{if(!runDependencies)dependenciesPromise=new Promise(resolve=>dependenciesPromiseResolve=resolve);runDependencies++;Module["monitorRunDependencies"]?.(runDependencies)};var asyncLoad=async url=>{var arrayBuffer=await readAsync(url);return new Uint8Array(arrayBuffer)};var getUniqueRunDependency=id=>id;var FS_preloadFile=async(parent,name,url,canRead,canWrite,dontCreateFile,canOwn,preFinish)=>{var fullname=name?PATH_FS.resolve(PATH.join2(parent,name)):parent;getUniqueRunDependency(`cp ${fullname}`);addRunDependency();try{var byteArray=url;if(typeof url==="string")byteArray=await asyncLoad(url);byteArray=await FS_handledByPreloadPlugin(byteArray,fullname);preFinish?.();if(!dontCreateFile)FS_createDataFile(parent,name,byteArray,canRead,canWrite,canOwn)}finally{removeRunDependency()}};var lengthBytesUTF8=str=>{var len=0;for(var i=0;i<str.length;++i){var u=str.codePointAt(i);if(u<=127)len++;else if(u<=2047)len+=2;else if(u<=65535)len+=3;else{len+=4;i++}}return len};var stringToUTF8Array=(str,heap,outIdx,maxBytesToWrite)=>{if(!(maxBytesToWrite>0))return 0;var startIdx=outIdx;var endIdx=outIdx+maxBytesToWrite-1;for(var i=0;i<str.length;++i){var u=str.codePointAt(i);if(u<=127){if(outIdx>=endIdx)break;heap[outIdx++]=u}else if(u<=2047){if(outIdx+1>=endIdx)break;heap[outIdx++]=192|u>>6;heap[outIdx++]=128|u&63}else if(u<=65535){if(outIdx+2>=endIdx)break;heap[outIdx++]=224|u>>12;heap[outIdx++]=128|u>>6&63;heap[outIdx++]=128|u&63}else{if(outIdx+3>=endIdx)break;heap[outIdx++]=240|u>>18;heap[outIdx++]=128|u>>12&63;heap[outIdx++]=128|u>>6&63;heap[outIdx++]=128|u&63;i++}}heap[outIdx]=0;return outIdx-startIdx};var intArrayFromString=(stringy,dontAddNull,length)=>{var len=length>0?length:lengthBytesUTF8(stringy)+1;var u8array=new Array(len);var numBytesWritten=stringToUTF8Array(stringy,u8array,0,u8array.length);if(dontAddNull)u8array.length=numBytesWritten;return u8array};var FS_fileDataToTypedArray=data=>{if(typeof data==="string")data=intArrayFromString(data,true);if(!data.subarray)data=new Uint8Array(data);return data};var FS_getMode=(canRead,canWrite)=>{var mode=0;if(canRead)mode|=365;if(canWrite)mode|=146;return mode};var FS_modeStringToFlags=str=>{if(typeof str!=="string")return str;var flagModes={r:0,"r+":2,w:577,"w+":578,a:1089,"a+":1090};var flags=flagModes[str];if(typeof flags==="undefined")throw new Error(`Unknown file open mode: ${str}`);return flags};var mmapAlloc=()=>{abort()};var MEMFS={ops_table:null,mount(mount){return MEMFS.createNode(null,"/",16895,0)},createNode(parent,name,mode,dev){if(FS.isBlkdev(mode)||FS.isFIFO(mode))throw new FS.ErrnoError(63);MEMFS.ops_table||={dir:{node:{getattr:MEMFS.node_ops.getattr,setattr:MEMFS.node_ops.setattr,lookup:MEMFS.node_ops.lookup,mknod:MEMFS.node_ops.mknod,rename:MEMFS.node_ops.rename,unlink:MEMFS.node_ops.unlink,rmdir:MEMFS.node_ops.rmdir,readdir:MEMFS.node_ops.readdir,symlink:MEMFS.node_ops.symlink},stream:{llseek:MEMFS.stream_ops.llseek}},file:{node:{getattr:MEMFS.node_ops.getattr,setattr:MEMFS.node_ops.setattr},stream:{llseek:MEMFS.stream_ops.llseek,read:MEMFS.stream_ops.read,write:MEMFS.stream_ops.write,mmap:MEMFS.stream_ops.mmap,msync:MEMFS.stream_ops.msync}},link:{node:{getattr:MEMFS.node_ops.getattr,setattr:MEMFS.node_ops.setattr,readlink:MEMFS.node_ops.readlink},stream:{}},chrdev:{node:{getattr:MEMFS.node_ops.getattr,setattr:MEMFS.node_ops.setattr},stream:FS.chrdev_stream_ops}};var node=FS.createNode(parent,name,mode,dev);if(FS.isDir(node.mode)){node.node_ops=MEMFS.ops_table.dir.node;node.stream_ops=MEMFS.ops_table.dir.stream;node.contents={}}else if(FS.isFile(node.mode)){node.node_ops=MEMFS.ops_table.file.node;node.stream_ops=MEMFS.ops_table.file.stream;node.usedBytes=0;node.contents=MEMFS.emptyFileContents??=new Uint8Array(0)}else if(FS.isLink(node.mode)){node.node_ops=MEMFS.ops_table.link.node;node.stream_ops=MEMFS.ops_table.link.stream}else if(FS.isChrdev(node.mode)){node.node_ops=MEMFS.ops_table.chrdev.node;node.stream_ops=MEMFS.ops_table.chrdev.stream}node.atime=node.mtime=node.ctime=Date.now();if(parent){parent.contents[name]=node;parent.atime=parent.mtime=parent.ctime=node.atime}return node},getFileDataAsTypedArray(node){return node.contents.subarray(0,node.usedBytes)},expandFileStorage(node,newCapacity){var prevCapacity=node.contents.length;if(prevCapacity>=newCapacity)return;newCapacity=Math.max(newCapacity,prevCapacity*(prevCapacity<1048576?2:1.125)>>>0);if(prevCapacity)newCapacity=Math.max(newCapacity,256);var oldContents=MEMFS.getFileDataAsTypedArray(node);node.contents=new Uint8Array(newCapacity);node.contents.set(oldContents)},resizeFileStorage(node,newSize){if(node.usedBytes==newSize)return;var oldContents=node.contents;node.contents=new Uint8Array(newSize);node.contents.set(oldContents.subarray(0,Math.min(newSize,node.usedBytes)));node.usedBytes=newSize},node_ops:{getattr(node){var attr={};attr.dev=FS.isChrdev(node.mode)?node.id:1;attr.ino=node.id;attr.mode=node.mode;attr.nlink=1;attr.uid=0;attr.gid=0;attr.rdev=node.rdev;if(FS.isDir(node.mode))attr.size=4096;else if(FS.isFile(node.mode))attr.size=node.usedBytes;else if(FS.isLink(node.mode))attr.size=node.link.length;else attr.size=0;attr.atime=new Date(node.atime);attr.mtime=new Date(node.mtime);attr.ctime=new Date(node.ctime);attr.blksize=4096;attr.blocks=Math.ceil(attr.size/attr.blksize);return attr},setattr(node,attr){for(const key of["mode","atime","mtime","ctime"])if(attr[key]!=null)node[key]=attr[key];if(attr.size!==void 0)MEMFS.resizeFileStorage(node,attr.size)},lookup(parent,name){if(!MEMFS.doesNotExistError){MEMFS.doesNotExistError=new FS.ErrnoError(44);MEMFS.doesNotExistError.stack="<generic error, no stack>"}throw MEMFS.doesNotExistError},mknod(parent,name,mode,dev){return MEMFS.createNode(parent,name,mode,dev)},rename(old_node,new_dir,new_name){var new_node;try{new_node=FS.lookupNode(new_dir,new_name)}catch(e){}if(new_node&&FS.isDir(old_node.mode))for(var i in new_node.contents)throw new FS.ErrnoError(55);delete old_node.parent.contents[old_node.name];new_dir.contents[new_name]=old_node;old_node.name=new_name;new_dir.ctime=new_dir.mtime=old_node.parent.ctime=old_node.parent.mtime=Date.now()},unlink(parent,name){delete parent.contents[name];parent.ctime=parent.mtime=Date.now()},rmdir(parent,name){var node=FS.lookupNode(parent,name);for(var i in node.contents)throw new FS.ErrnoError(55);delete parent.contents[name];parent.ctime=parent.mtime=Date.now()},readdir(node){return[".","..",...Object.keys(node.contents)]},symlink(parent,newname,oldpath){var node=MEMFS.createNode(parent,newname,41471,0);node.link=oldpath;return node},readlink(node){if(!FS.isLink(node.mode))throw new FS.ErrnoError(28);return node.link}},stream_ops:{read(stream,buffer,offset,length,position){var contents=stream.node.contents;if(position>=stream.node.usedBytes)return 0;var size=Math.min(stream.node.usedBytes-position,length);buffer.set(contents.subarray(position,position+size),offset);return size},write(stream,buffer,offset,length,position,canOwn){if(buffer.buffer===HEAP8.buffer)canOwn=false;if(!length)return 0;var node=stream.node;node.mtime=node.ctime=Date.now();if(canOwn){node.contents=buffer.subarray(offset,offset+length);node.usedBytes=length}else if(!node.usedBytes&&!position){node.contents=buffer.slice(offset,offset+length);node.usedBytes=length}else{MEMFS.expandFileStorage(node,position+length);node.contents.set(buffer.subarray(offset,offset+length),position);node.usedBytes=Math.max(node.usedBytes,position+length)}return length},llseek(stream,offset,whence){var position=offset;if(whence===1)position+=stream.position;else if(whence===2)if(FS.isFile(stream.node.mode))position+=stream.node.usedBytes;if(position<0)throw new FS.ErrnoError(28);return position},mmap(stream,length,position,prot,flags){if(!FS.isFile(stream.node.mode))throw new FS.ErrnoError(43);var ptr;var allocated;var contents=stream.node.contents;if(!(flags&2)&&contents.buffer===HEAP8.buffer){allocated=false;ptr=contents.byteOffset}else{allocated=true;ptr=mmapAlloc();if(!ptr)throw new FS.ErrnoError(48);if(contents){if(position>0||position+length<contents.length)if(contents.subarray)contents=contents.subarray(position,position+length);else contents=contents.slice(position,position+length);HEAP8.set(contents,ptr)}}return{ptr,allocated}},msync(stream,buffer,offset,length,mmapFlags){MEMFS.stream_ops.write(stream,buffer,0,length,offset,false);return 0}}};var FS_stdin_getChar_buffer=[];var FS_stdin_getChar=()=>{if(!FS_stdin_getChar_buffer.length){var result=null;if(ENVIRONMENT_IS_NODE){var buf=Buffer.alloc(256);var bytesRead=0;try{bytesRead=fs.readSync(process.stdin.fd,buf,0,256)}catch(e){if(e.toString().includes("EOF"))bytesRead=0;else throw e}if(bytesRead>0)result=buf.toString("utf-8",0,bytesRead)}else if(globalThis.window?.prompt){result=window.prompt("Input: ");if(result!==null)result+="\n"}if(!result)return null;FS_stdin_getChar_buffer=intArrayFromString(result,true)}return FS_stdin_getChar_buffer.shift()};var UTF8Decoder=globalThis.TextDecoder&&new TextDecoder;var findStringEnd=(heapOrArray,idx,maxBytesToRead,ignoreNul)=>{var maxIdx=idx+maxBytesToRead;if(ignoreNul)return maxIdx;while(heapOrArray[idx]&&!(idx>=maxIdx))++idx;return idx};var UTF8ArrayToString=(heapOrArray,idx=0,maxBytesToRead,ignoreNul)=>{var endPtr=findStringEnd(heapOrArray,idx,maxBytesToRead,ignoreNul);if(endPtr-idx>16&&heapOrArray.buffer&&UTF8Decoder)return UTF8Decoder.decode(heapOrArray.subarray(idx,endPtr));var str="";while(idx<endPtr){var u0=heapOrArray[idx++];if(!(u0&128)){str+=String.fromCharCode(u0);continue}var u1=heapOrArray[idx++]&63;if((u0&224)==192){str+=String.fromCharCode((u0&31)<<6|u1);continue}var u2=heapOrArray[idx++]&63;if((u0&240)==224)u0=(u0&15)<<12|u1<<6|u2;else u0=(u0&7)<<18|u1<<12|u2<<6|heapOrArray[idx++]&63;if(u0<65536)str+=String.fromCharCode(u0);else{var ch=u0-65536;str+=String.fromCharCode(55296|ch>>10,56320|ch&1023)}}return str};var TTY={ttys:[],init(){},shutdown(){},register(dev,ops){TTY.ttys[dev]={input:[],output:[],ops};FS.registerDevice(dev,TTY.stream_ops)},stream_ops:{open(stream){var tty=TTY.ttys[stream.node.rdev];if(!tty)throw new FS.ErrnoError(43);stream.tty=tty;stream.seekable=false},close(stream){stream.tty.ops.fsync(stream.tty)},fsync(stream){stream.tty.ops.fsync(stream.tty)},read(stream,buffer,offset,length,pos){if(!stream.tty||!stream.tty.ops.get_char)throw new FS.ErrnoError(60);var bytesRead=0;for(var i=0;i<length;i++){var result;try{result=stream.tty.ops.get_char(stream.tty)}catch(e){throw new FS.ErrnoError(29)}if(result===void 0&&!bytesRead)throw new FS.ErrnoError(6);if(result===null||result===void 0)break;bytesRead++;buffer[offset+i]=result;if(result===10)break}if(bytesRead)stream.node.atime=Date.now();return bytesRead},write(stream,buffer,offset,length,pos){if(!stream.tty||!stream.tty.ops.put_char)throw new FS.ErrnoError(60);try{for(var i=0;i<length;i++)stream.tty.ops.put_char(stream.tty,buffer[offset+i])}catch(e){throw new FS.ErrnoError(29)}if(length)stream.node.mtime=stream.node.ctime=Date.now();return i}},default_tty_ops:{get_char(tty){return FS_stdin_getChar()},put_char(tty,val){if(val===null||val===10){out(UTF8ArrayToString(tty.output));tty.output=[]}else if(val!=0)tty.output.push(val)},fsync(tty){if(tty.output?.length>0){out(UTF8ArrayToString(tty.output));tty.output=[]}},ioctl_tcgets(tty){return{c_iflag:25856,c_oflag:5,c_cflag:191,c_lflag:35387,c_cc:[3,28,127,21,4,0,1,0,17,19,26,0,18,15,23,22,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}},ioctl_tcsets(tty,optional_actions,data){return 0},ioctl_tiocgwinsz(tty){return[24,80]}},default_tty1_ops:{put_char(tty,val){if(val===null||val===10){err(UTF8ArrayToString(tty.output));tty.output=[]}else if(val!=0)tty.output.push(val)},fsync(tty){if(tty.output?.length>0){err(UTF8ArrayToString(tty.output));tty.output=[]}}}};var initRandomFill=()=>{if(ENVIRONMENT_IS_NODE){var nodeCrypto=require("node:crypto");return view=>(nodeCrypto.randomFillSync(view),0)}return view=>(crypto.getRandomValues(view),0)};var randomFill=view=>(randomFill=initRandomFill())(view);var FS={root:null,mounts:[],devices:{},streams:[],nextInode:1,nameTable:[],currentPath:"/",initialized:false,ignorePermissions:true,syncFSRequests:0,ErrnoError:class{name="ErrnoError";constructor(errno){this.errno=errno}},FSStream:class{shared={};get object(){return this.node}set object(val){this.node=val}get isRead(){return(this.flags&2097155)!==1}get isWrite(){return(this.flags&2097155)!==0}get isAppend(){return this.flags&1024}get flags(){return this.shared.flags}set flags(val){this.shared.flags=val}get position(){return this.shared.position}set position(val){this.shared.position=val}},FSNode:class{node_ops={};stream_ops={};readMode=365;writeMode=146;mounted=null;constructor(parent,name,mode,rdev){if(!parent)parent=this;this.parent=parent;this.mount=parent.mount;this.id=FS.nextInode++;this.name=name;this.mode=mode;this.rdev=rdev;this.atime=this.mtime=this.ctime=Date.now()}get read(){return(this.mode&this.readMode)===this.readMode}set read(val){val?this.mode|=this.readMode:this.mode&=~this.readMode}get write(){return(this.mode&this.writeMode)===this.writeMode}set write(val){val?this.mode|=this.writeMode:this.mode&=~this.writeMode}get isFolder(){return FS.isDir(this.mode)}get isDevice(){return FS.isChrdev(this.mode)}addListener(cb,exclusive=false){var entry={cb,exclusive};var listeners=this.listeners??=new Set;listeners.add(entry);return{listeners,entry}}notifyListeners(flags){if(!this.listeners)return;var excl;for(var entry of this.listeners)if(entry.exclusive)(excl||=[]).push(entry);else entry.cb(flags);if(excl){var i=(this.exclTurn||0)%excl.length;this.exclTurn=i+1;excl[i].cb(flags)}}},lookupPath(path,opts={}){if(!path)throw new FS.ErrnoError(44);opts.follow_mount??=true;if(!PATH.isAbs(path))path=FS.cwd()+"/"+path;linkloop:for(var nlinks=0;nlinks<40;nlinks++){var parts=path.split("/").filter(p=>!!p);var current=FS.root;var current_path="/";for(var i=0;i<parts.length;i++){var islast=i===parts.length-1;if(islast&&opts.parent)break;if(parts[i]===".")continue;if(parts[i]===".."){current_path=PATH.dirname(current_path);if(FS.isRoot(current)){path=current_path+"/"+parts.slice(i+1).join("/");nlinks--;continue linkloop}else current=current.parent;continue}current_path=PATH.join2(current_path,parts[i]);try{current=FS.lookupNode(current,parts[i])}catch(e){if(e?.errno===44&&islast&&opts.noent_okay)return{path:current_path};throw e}if(FS.isMountpoint(current)&&(!islast||opts.follow_mount))current=current.mounted.root;if(FS.isLink(current.mode)&&(!islast||opts.follow)){if(!current.node_ops.readlink)throw new FS.ErrnoError(52);var link=current.node_ops.readlink(current);if(!PATH.isAbs(link))link=PATH.dirname(current_path)+"/"+link;path=link+"/"+parts.slice(i+1).join("/");continue linkloop}}return{path:current_path,node:current}}throw new FS.ErrnoError(32)},getPath(node){var path;while(true){if(FS.isRoot(node)){var mount=node.mount.mountpoint;if(!path)return mount;return mount[mount.length-1]!=="/"?`${mount}/${path}`:mount+path}path=path?`${node.name}/${path}`:node.name;node=node.parent}},hashName(parentid,name){var hash=0;for(var i=0;i<name.length;i++)hash=(hash<<5)-hash+name.charCodeAt(i)|0;return(parentid+hash>>>0)%FS.nameTable.length},hashAddNode(node){var hash=FS.hashName(node.parent.id,node.name);node.name_next=FS.nameTable[hash];FS.nameTable[hash]=node},hashRemoveNode(node){var hash=FS.hashName(node.parent.id,node.name);if(FS.nameTable[hash]===node)FS.nameTable[hash]=node.name_next;else{var current=FS.nameTable[hash];while(current){if(current.name_next===node){current.name_next=node.name_next;break}current=current.name_next}}},lookupNode(parent,name){var errCode=FS.mayLookup(parent);if(errCode)throw new FS.ErrnoError(errCode);var hash=FS.hashName(parent.id,name);for(var node=FS.nameTable[hash];node;node=node.name_next){var nodeName=node.name;if(node.parent.id===parent.id&&nodeName===name)return node}return FS.lookup(parent,name)},createNode(parent,name,mode,rdev){var node=new FS.FSNode(parent,name,mode,rdev);FS.hashAddNode(node);return node},destroyNode(node){FS.hashRemoveNode(node)},isRoot(node){return node===node.parent},isMountpoint(node){return!!node.mounted},isFile(mode){return(mode&61440)===32768},isDir(mode){return(mode&61440)===16384},isLink(mode){return(mode&61440)===40960},isChrdev(mode){return(mode&61440)===8192},isBlkdev(mode){return(mode&61440)===24576},isFIFO(mode){return(mode&61440)===4096},isSocket(mode){return(mode&49152)===49152},flagsToPermissionString(flag){var perms=["r","w","rw"][flag&3];if(flag&512)perms+="w";return perms},nodePermissions(node,perms){if(FS.ignorePermissions)return 0;if(perms.includes("r")&&!(node.mode&292))return 2;if(perms.includes("w")&&!(node.mode&146))return 2;if(perms.includes("x")&&!(node.mode&73))return 2;return 0},mayLookup(dir){if(!FS.isDir(dir.mode))return 54;var errCode=FS.nodePermissions(dir,"x");if(errCode)return errCode;if(!dir.node_ops.lookup)return 2;return 0},mayCreate(dir,name){if(!FS.isDir(dir.mode))return 54;try{FS.lookupNode(dir,name);return 20}catch(e){}return FS.nodePermissions(dir,"wx")},mayDelete(dir,name,isdir){var node;try{node=FS.lookupNode(dir,name)}catch(e){return e.errno}var errCode=FS.nodePermissions(dir,"wx");if(errCode)return errCode;if(isdir){if(!FS.isDir(node.mode))return 54;if(FS.isRoot(node)||FS.getPath(node)===FS.cwd())return 10}else if(FS.isDir(node.mode))return 31;return 0},mayOpen(node,flags){if(!node)return 44;if(FS.isLink(node.mode))return 32;var mode=FS.flagsToPermissionString(flags);if(FS.isDir(node.mode))if(mode!=="r"||flags&576)return 31;return FS.nodePermissions(node,mode)},checkOpExists(op,err){if(!op)throw new FS.ErrnoError(err);return op},nextfd(){for(var fd=0;fd<=4096;fd++)if(!FS.streams[fd])return fd;throw new FS.ErrnoError(33)},getStreamChecked(fd){var stream=FS.getStream(fd);if(!stream)throw new FS.ErrnoError(8);return stream},getStream:fd=>FS.streams[fd],createStream(stream,fd=-1){stream=Object.assign(new FS.FSStream,stream);if(fd==-1)fd=FS.nextfd();stream.fd=fd;FS.streams[fd]=stream;return stream},closeStream(fd){FS.streams[fd]=null},dupStream(origStream,fd=-1){var stream=FS.createStream(origStream,fd);stream.stream_ops?.dup?.(stream);return stream},doSetAttr(stream,node,attr){var setattr=stream?.stream_ops.setattr;var arg=setattr?stream:node;setattr??=node.node_ops.setattr;FS.checkOpExists(setattr,63);try{setattr(arg,attr)}catch(e){if(e instanceof RangeError)throw new FS.ErrnoError(22);throw e}},chrdev_stream_ops:{open(stream){var device=FS.getDevice(stream.node.rdev);stream.stream_ops=device.stream_ops;stream.stream_ops.open?.(stream)},llseek(){throw new FS.ErrnoError(70)}},major:dev=>dev>>8,minor:dev=>dev&255,makedev:(ma,mi)=>ma<<8|mi,registerDevice(dev,ops){FS.devices[dev]={stream_ops:ops}},getDevice:dev=>FS.devices[dev],getMounts(mount){var mounts=[];var check=[mount];while(check.length){var m=check.pop();mounts.push(m);check.push(...m.mounts)}return mounts},syncfs(populate,callback){if(typeof populate==="function"){callback=populate;populate=false}FS.syncFSRequests++;if(FS.syncFSRequests>1)err(`warning: ${FS.syncFSRequests} FS.syncfs operations in flight at once, probably just doing extra work`);var mounts=FS.getMounts(FS.root.mount);var completed=0;function doCallback(errCode){FS.syncFSRequests--;return callback(errCode)}function done(errCode){if(errCode){if(!done.errored){done.errored=true;return doCallback(errCode)}return}if(++completed>=mounts.length)doCallback(null)}for(var mount of mounts)if(mount.type.syncfs)mount.type.syncfs(mount,populate,done);else done(null)},mount(type,opts,mountpoint){var root=mountpoint==="/";var pseudo=!mountpoint;var node;if(root&&FS.root)throw new FS.ErrnoError(10);else if(!root&&!pseudo){var lookup=FS.lookupPath(mountpoint,{follow_mount:false});mountpoint=lookup.path;node=lookup.node;if(FS.isMountpoint(node))throw new FS.ErrnoError(10);if(!FS.isDir(node.mode))throw new FS.ErrnoError(54)}var mount={type,opts,mountpoint,mounts:[]};var mountRoot=type.mount(mount);mountRoot.mount=mount;mount.root=mountRoot;if(root)FS.root=mountRoot;else if(node){node.mounted=mount;if(node.mount)node.mount.mounts.push(mount)}return mountRoot},unmount(mountpoint){var lookup=FS.lookupPath(mountpoint,{follow_mount:false});if(!FS.isMountpoint(lookup.node))throw new FS.ErrnoError(28);var node=lookup.node;var mount=node.mounted;var mounts=FS.getMounts(mount);for(var[hash,current]of Object.entries(FS.nameTable))while(current){var next=current.name_next;if(mounts.includes(current.mount))FS.destroyNode(current);current=next}node.mounted=null;var idx=node.mount.mounts.indexOf(mount);node.mount.mounts.splice(idx,1)},lookup(parent,name){return parent.node_ops.lookup(parent,name)},mknod(path,mode,dev){var lookup=FS.lookupPath(path,{parent:true});var parent=lookup.node;var name=PATH.basename(path);if(!name)throw new FS.ErrnoError(28);if(name==="."||name==="..")throw new FS.ErrnoError(20);var errCode=FS.mayCreate(parent,name);if(errCode)throw new FS.ErrnoError(errCode);if(!parent.node_ops.mknod)throw new FS.ErrnoError(63);return parent.node_ops.mknod(parent,name,mode,dev)},statfs(path){return FS.statfsNode(FS.lookupPath(path,{follow:true}).node)},statfsStream(stream){return FS.statfsNode(stream.node)},statfsNode(node){var rtn={bsize:4096,frsize:4096,blocks:1e6,bfree:5e5,bavail:5e5,files:FS.nextInode,ffree:FS.nextInode-1,fsid:42,flags:2,namelen:255};if(node.node_ops.statfs)Object.assign(rtn,node.node_ops.statfs(node.mount.opts.root));return rtn},create(path,mode=438){mode&=4095;mode|=32768;return FS.mknod(path,mode,0)},mkdir(path,mode=511){mode&=1023;mode|=16384;return FS.mknod(path,mode,0)},mkdirTree(path,mode=511){var dirs=path.split("/");var d="";for(var dir of dirs){if(!dir)continue;if(d||PATH.isAbs(path))d+="/";d+=dir;try{FS.mkdir(d,mode)}catch(e){if(e.errno!=20)throw e}}},mkdev(path,mode,dev){if(typeof dev==="undefined"){dev=mode;mode=438}mode|=8192;return FS.mknod(path,mode,dev)},symlink(oldpath,newpath){if(!PATH_FS.resolve(oldpath))throw new FS.ErrnoError(44);var lookup=FS.lookupPath(newpath,{parent:true});var parent=lookup.node;if(!parent)throw new FS.ErrnoError(44);var newname=PATH.basename(newpath);var errCode=FS.mayCreate(parent,newname);if(errCode)throw new FS.ErrnoError(errCode);if(!parent.node_ops.symlink)throw new FS.ErrnoError(63);return parent.node_ops.symlink(parent,newname,oldpath)},link(oldpath,newpath,flags){var lookup=FS.lookupPath(newpath,{parent:true});var parent=lookup.node;if(!parent)throw new FS.ErrnoError(44);var newname=PATH.basename(newpath);var errCode=FS.mayCreate(parent,newname);if(errCode)throw new FS.ErrnoError(errCode);if(!parent.node_ops.link)throw new FS.ErrnoError(34);return parent.node_ops.link(parent,newname,oldpath,flags)},rename(old_path,new_path){var old_dirname=PATH.dirname(old_path);var new_dirname=PATH.dirname(new_path);var old_name=PATH.basename(old_path);var new_name=PATH.basename(new_path);var lookup,old_dir,new_dir;lookup=FS.lookupPath(old_path,{parent:true});old_dir=lookup.node;lookup=FS.lookupPath(new_path,{parent:true});new_dir=lookup.node;if(!old_dir||!new_dir)throw new FS.ErrnoError(44);if(old_dir.mount!==new_dir.mount)throw new FS.ErrnoError(75);var old_node=FS.lookupNode(old_dir,old_name);var relative=PATH_FS.relative(old_path,new_dirname);if(relative.charAt(0)!==".")throw new FS.ErrnoError(28);relative=PATH_FS.relative(new_path,old_dirname);if(relative.charAt(0)!==".")throw new FS.ErrnoError(55);var new_node;try{new_node=FS.lookupNode(new_dir,new_name)}catch(e){}if(old_node===new_node)return;var isdir=FS.isDir(old_node.mode);var errCode=FS.mayDelete(old_dir,old_name,isdir);if(errCode)throw new FS.ErrnoError(errCode);errCode=new_node?FS.mayDelete(new_dir,new_name,isdir):FS.mayCreate(new_dir,new_name);if(errCode)throw new FS.ErrnoError(errCode);if(!old_dir.node_ops.rename)throw new FS.ErrnoError(63);if(FS.isMountpoint(old_node)||new_node&&FS.isMountpoint(new_node))throw new FS.ErrnoError(10);if(new_dir!==old_dir){errCode=FS.nodePermissions(old_dir,"w");if(errCode)throw new FS.ErrnoError(errCode)}FS.hashRemoveNode(old_node);try{old_dir.node_ops.rename(old_node,new_dir,new_name);if(new_node)FS.hashRemoveNode(new_node);old_node.parent=new_dir}catch(e){throw e}finally{FS.hashAddNode(old_node)}},rmdir(path){var lookup=FS.lookupPath(path,{parent:true});var parent=lookup.node;var name=PATH.basename(path);var node=FS.lookupNode(parent,name);var errCode=FS.mayDelete(parent,name,true);if(errCode)throw new FS.ErrnoError(errCode);if(!parent.node_ops.rmdir)throw new FS.ErrnoError(63);if(FS.isMountpoint(node))throw new FS.ErrnoError(10);parent.node_ops.rmdir(parent,name);FS.destroyNode(node)},readdir(path){var lookup=FS.lookupPath(path,{follow:true});var node=lookup.node;var readdir=FS.checkOpExists(node.node_ops.readdir,54);return readdir(node)},unlink(path){var lookup=FS.lookupPath(path,{parent:true});var parent=lookup.node;if(!parent)throw new FS.ErrnoError(44);var name=PATH.basename(path);var node=FS.lookupNode(parent,name);var errCode=FS.mayDelete(parent,name,false);if(errCode)throw new FS.ErrnoError(errCode);if(!parent.node_ops.unlink)throw new FS.ErrnoError(63);if(FS.isMountpoint(node))throw new FS.ErrnoError(10);parent.node_ops.unlink(parent,name);FS.destroyNode(node)},readlink(path){var lookup=FS.lookupPath(path);var link=lookup.node;if(!link)throw new FS.ErrnoError(44);if(!link.node_ops.readlink)throw new FS.ErrnoError(28);return link.node_ops.readlink(link)},stat(path,dontFollow=false){var lookup=FS.lookupPath(path,{follow:!dontFollow});var node=lookup.node;var getattr=FS.checkOpExists(node.node_ops.getattr,63);return getattr(node)},fstat(fd){var stream=FS.getStreamChecked(fd);var node=stream.node;var getattr=stream.stream_ops.getattr;var arg=getattr?stream:node;getattr??=node.node_ops.getattr;FS.checkOpExists(getattr,63);return getattr(arg)},lstat(path){return FS.stat(path,true)},doChmod(stream,node,mode,dontFollow=false){FS.doSetAttr(stream,node,{mode:mode&4095|node.mode&-4096,ctime:Date.now(),dontFollow})},chmod(path,mode,dontFollow=false){var node;if(typeof path==="string"){var lookup=FS.lookupPath(path,{follow:!dontFollow});node=lookup.node}else node=path;FS.doChmod(null,node,mode,dontFollow)},lchmod(path,mode){FS.chmod(path,mode,true)},fchmod(fd,mode){var stream=FS.getStreamChecked(fd);FS.doChmod(stream,stream.node,mode,false)},doChown(stream,node,dontFollow=false){FS.doSetAttr(stream,node,{timestamp:Date.now(),dontFollow})},chown(path,uid,gid,dontFollow=false){var node;if(typeof path==="string"){var lookup=FS.lookupPath(path,{follow:!dontFollow});node=lookup.node}else node=path;FS.doChown(null,node,dontFollow)},lchown(path,uid,gid){FS.chown(path,uid,gid,true)},fchown(fd,uid,gid){var stream=FS.getStreamChecked(fd);FS.doChown(stream,stream.node,false)},doTruncate(stream,node,len){if(FS.isDir(node.mode))throw new FS.ErrnoError(31);if(!FS.isFile(node.mode))throw new FS.ErrnoError(28);var errCode=FS.nodePermissions(node,"w");if(errCode)throw new FS.ErrnoError(errCode);FS.doSetAttr(stream,node,{size:len,timestamp:Date.now()})},truncate(path,len){if(len<0)throw new FS.ErrnoError(28);var node;if(typeof path==="string"){var lookup=FS.lookupPath(path,{follow:true});node=lookup.node}else node=path;FS.doTruncate(null,node,len)},ftruncate(fd,len){var stream=FS.getStreamChecked(fd);if(len<0||(stream.flags&2097155)===0)throw new FS.ErrnoError(28);FS.doTruncate(stream,stream.node,len)},utime(path,atime,mtime,dontFollow=false){var lookup=FS.lookupPath(path,{follow:!dontFollow});FS.doSetAttr(null,lookup.node,{atime,mtime,dontFollow})},open(path,flags,mode=438){if(path==="")throw new FS.ErrnoError(44);flags=FS_modeStringToFlags(flags);if(flags&64)mode=mode&4095|32768;else mode=0;var node;var isDirPath;if(typeof path==="object")node=path;else{isDirPath=path.endsWith("/");var lookup=FS.lookupPath(path,{follow:!(flags&131072),noent_okay:true});node=lookup.node;path=lookup.path}var created=false;if(flags&64)if(node){if(flags&128)throw new FS.ErrnoError(20)}else if(isDirPath)throw new FS.ErrnoError(31);else{node=FS.mknod(path,mode|511,0);created=true}if(!node)throw new FS.ErrnoError(44);if(FS.isChrdev(node.mode))flags&=-513;if(flags&65536&&!FS.isDir(node.mode))throw new FS.ErrnoError(54);if(!created){var errCode=FS.mayOpen(node,flags);if(errCode)throw new FS.ErrnoError(errCode)}if(flags&512&&!created)FS.truncate(node,0);flags&=-131713;var stream=FS.createStream({node,path:FS.getPath(node),flags,seekable:true,position:0,stream_ops:node.stream_ops,ungotten:[],error:false});if(stream.stream_ops.open)stream.stream_ops.open(stream);if(created)FS.chmod(node,mode&511);return stream},close(stream){if(FS.isClosed(stream))throw new FS.ErrnoError(8);if(stream.getdents)stream.getdents=null;stream.node?.notifyListeners(32);try{if(stream.stream_ops.close)stream.stream_ops.close(stream)}catch(e){throw e}finally{FS.closeStream(stream.fd)}stream.fd=null},isClosed(stream){return stream.fd===null},llseek(stream,offset,whence){if(FS.isClosed(stream))throw new FS.ErrnoError(8);if(!stream.seekable||!stream.stream_ops.llseek)throw new FS.ErrnoError(70);if(whence!=0&&whence!=1&&whence!=2)throw new FS.ErrnoError(28);stream.position=stream.stream_ops.llseek(stream,offset,whence);stream.ungotten=[];return stream.position},read(stream,buffer,offset,length,position){if(length<0||position<0)throw new FS.ErrnoError(28);if(FS.isClosed(stream))throw new FS.ErrnoError(8);if((stream.flags&2097155)===1)throw new FS.ErrnoError(8);if(FS.isDir(stream.node.mode))throw new FS.ErrnoError(31);if(!stream.stream_ops.read)throw new FS.ErrnoError(28);var seeking=typeof position!=="undefined";if(!seeking)position=stream.position;else if(!stream.seekable)throw new FS.ErrnoError(70);var bytesRead=stream.stream_ops.read(stream,buffer,offset,length,position);if(!seeking)stream.position+=bytesRead;return bytesRead},write(stream,buffer,offset,length,position,canOwn){if(length<0||position<0)throw new FS.ErrnoError(28);if(FS.isClosed(stream))throw new FS.ErrnoError(8);if((stream.flags&2097155)===0)throw new FS.ErrnoError(8);if(FS.isDir(stream.node.mode))throw new FS.ErrnoError(31);if(!stream.stream_ops.write)throw new FS.ErrnoError(28);if(stream.seekable&&stream.flags&1024)FS.llseek(stream,0,2);var seeking=typeof position!=="undefined";if(!seeking)position=stream.position;else if(!stream.seekable)throw new FS.ErrnoError(70);var bytesWritten=stream.stream_ops.write(stream,buffer,offset,length,position,canOwn);if(!seeking)stream.position+=bytesWritten;return bytesWritten},mmap(stream,length,position,prot,flags){if(prot&2&&!(flags&2)&&(stream.flags&2097155)!==2)throw new FS.ErrnoError(2);if((stream.flags&2097155)===1)throw new FS.ErrnoError(2);if(!stream.stream_ops.mmap)throw new FS.ErrnoError(43);if(!length)throw new FS.ErrnoError(28);return stream.stream_ops.mmap(stream,length,position,prot,flags)},msync(stream,buffer,offset,length,mmapFlags){if(!stream.stream_ops.msync)return 0;return stream.stream_ops.msync(stream,buffer,offset,length,mmapFlags)},ioctl(stream,cmd,arg){if(!stream.stream_ops.ioctl)throw new FS.ErrnoError(59);return stream.stream_ops.ioctl(stream,cmd,arg)},readFile(path,opts={}){opts.flags??=0;opts.encoding??="binary";if(opts.encoding!=="utf8"&&opts.encoding!=="binary")abort(`Invalid encoding type "${opts.encoding}"`);var stream=FS.open(path,opts.flags);var stat=FS.stat(path);var length=stat.size;var buf=new Uint8Array(length);FS.read(stream,buf,0,length,0);if(opts.encoding==="utf8")buf=UTF8ArrayToString(buf);FS.close(stream);return buf},writeFile(path,data,opts={}){opts.flags??=577;var stream=FS.open(path,opts.flags,opts.mode);data=FS_fileDataToTypedArray(data);FS.write(stream,data,0,data.byteLength,void 0,opts.canOwn);FS.close(stream)},cwd:()=>FS.currentPath,chdir(path){var lookup=FS.lookupPath(path,{follow:true});if(lookup.node===null)throw new FS.ErrnoError(44);if(!FS.isDir(lookup.node.mode))throw new FS.ErrnoError(54);var errCode=FS.nodePermissions(lookup.node,"x");if(errCode)throw new FS.ErrnoError(errCode);FS.currentPath=lookup.path},createDefaultDirectories(){FS.mkdir("/tmp");FS.mkdir("/home");FS.mkdir("/home/web_user")},createDefaultDevices(){FS.mkdir("/dev");FS.registerDevice(FS.makedev(1,3),{read:()=>0,write:(stream,buffer,offset,length)=>length,llseek:()=>0});FS.mkdev("/dev/null",FS.makedev(1,3));TTY.register(FS.makedev(5,0),TTY.default_tty_ops);TTY.register(FS.makedev(6,0),TTY.default_tty1_ops);FS.mkdev("/dev/tty",FS.makedev(5,0));FS.mkdev("/dev/tty1",FS.makedev(6,0));var randomBuffer=new Uint8Array(1024),randomLeft=0;var randomByte=()=>{if(!randomLeft){randomFill(randomBuffer);randomLeft=randomBuffer.byteLength}return randomBuffer[--randomLeft]};FS.createDevice("/dev","random",randomByte);FS.createDevice("/dev","urandom",randomByte);FS.mkdir("/dev/shm");FS.mkdir("/dev/shm/tmp")},createSpecialDirectories(){FS.mkdir("/proc");var proc_self=FS.mkdir("/proc/self");FS.mkdir("/proc/self/fd");FS.mount({mount(){var node=FS.createNode(proc_self,"fd",16895,73);node.stream_ops={llseek:MEMFS.stream_ops.llseek};node.node_ops={lookup(parent,name){var fd=+name;var stream=FS.getStreamChecked(fd);var ret={parent:null,mount:{mountpoint:"fake"},node_ops:{readlink:()=>stream.path},id:fd+1};ret.parent=ret;return ret},readdir(){return Array.from(FS.streams.entries()).filter(([k,v])=>v).map(([k,v])=>k.toString())}};return node}},{},"/proc/self/fd")},createStandardStreams(input,output,error){if(input)FS.createDevice("/dev","stdin",input);else FS.symlink("/dev/tty","/dev/stdin");if(output)FS.createDevice("/dev","stdout",null,output);else FS.symlink("/dev/tty","/dev/stdout");if(error)FS.createDevice("/dev","stderr",null,error);else FS.symlink("/dev/tty1","/dev/stderr");FS.open("/dev/stdin",0);FS.open("/dev/stdout",1);FS.open("/dev/stderr",1)},staticInit(){FS.nameTable.length=4096;FS.mount(MEMFS,{},"/");FS.createDefaultDirectories();FS.createDefaultDevices();FS.createSpecialDirectories()},init(input,output,error){FS.initialized=true;input??=Module["stdin"];output??=Module["stdout"];error??=Module["stderr"];FS.createStandardStreams(input,output,error)},quit(){FS.initialized=false;for(var stream of FS.streams)if(stream)FS.close(stream)},analyzePath(path,dontResolveLastLink=false){try{var lookup=FS.lookupPath(path,{follow:!dontResolveLastLink});path=lookup.path}catch(e){}var ret={isRoot:false,exists:false,error:0,name:null,path:null,object:null,parentExists:false,parentPath:null,parentObject:null};try{lookup=FS.lookupPath(path,{parent:true});ret.parentExists=true;ret.parentPath=lookup.path;ret.parentObject=lookup.node;ret.name=PATH.basename(path);lookup=FS.lookupPath(path,{follow:!dontResolveLastLink});ret.exists=true;ret.path=lookup.path;ret.object=lookup.node;ret.name=lookup.node.name;ret.isRoot=lookup.path==="/"}catch(e){ret.error=e.errno}return ret},createPath(parent,path,canRead,canWrite){parent=typeof parent==="string"?parent:FS.getPath(parent);var parts=path.split("/").reverse();while(parts.length){var part=parts.pop();if(!part)continue;var current=PATH.join2(parent,part);try{FS.mkdir(current)}catch(e){if(e.errno!=20)throw e}parent=current}return current},createFile(parent,name,properties,canRead,canWrite){var path=PATH.join2(typeof parent==="string"?parent:FS.getPath(parent),name);var mode=FS_getMode(canRead,canWrite);return FS.create(path,mode)},createDataFile(parent,name,data,canRead,canWrite,canOwn){var path=name;if(parent){parent=typeof parent==="string"?parent:FS.getPath(parent);path=name?PATH.join2(parent,name):parent}var mode=FS_getMode(canRead,canWrite);var node=FS.create(path,mode);if(data){data=FS_fileDataToTypedArray(data);FS.chmod(node,mode|146);var stream=FS.open(node,577);FS.write(stream,data,0,data.length,0,canOwn);FS.close(stream);FS.chmod(node,mode)}},createDevice(parent,name,input,output){var path=PATH.join2(typeof parent==="string"?parent:FS.getPath(parent),name);var mode=FS_getMode(!!input,!!output);FS.createDevice.major??=64;var dev=FS.makedev(FS.createDevice.major++,0);FS.registerDevice(dev,{open(stream){stream.seekable=false},close(stream){if(output?.buffer?.length)output(10)},read(stream,buffer,offset,length,pos){var bytesRead=0;for(var i=0;i<length;i++){var result;try{result=input()}catch(e){throw new FS.ErrnoError(29)}if(result===void 0&&!bytesRead)throw new FS.ErrnoError(6);if(result===null||result===void 0)break;bytesRead++;buffer[offset+i]=result}if(bytesRead)stream.node.atime=Date.now();return bytesRead},write(stream,buffer,offset,length,pos){for(var i=0;i<length;i++)try{output(buffer[offset+i])}catch(e){throw new FS.ErrnoError(29)}if(length)stream.node.mtime=stream.node.ctime=Date.now();return i}});return FS.mkdev(path,mode,dev)},forceLoadFile(obj){if(obj.isDevice||obj.isFolder||obj.link||obj.contents)return true;if(globalThis.XMLHttpRequest)abort("Lazy loading should have been performed (contents set) in createLazyFile, but it was not. Lazy loading only works in web workers. Use --embed-file or --preload-file in emcc on the main thread.");else try{obj.contents=readBinary(obj.url)}catch(e){throw new FS.ErrnoError(29)}},createLazyFile(parent,name,url,canRead,canWrite){class LazyUint8Array{lengthKnown=false;chunks=[];get(idx){if(idx>this.length-1||idx<0)return;var chunkOffset=idx%this.chunkSize;var chunkNum=idx/this.chunkSize|0;return this.getter(chunkNum)[chunkOffset]}setDataGetter(getter){this.getter=getter}cacheLength(){var xhr=new XMLHttpRequest;xhr.open("HEAD",url,false);xhr.send(null);if(!(xhr.status>=200&&xhr.status<300||xhr.status===304))abort(`Couldn't load ${url}. Status: ${xhr.status}`);var datalength=Number(xhr.getResponseHeader("Content-length"));var header;var hasByteServing=(header=xhr.getResponseHeader("Accept-Ranges"))&&header==="bytes";var usesGzip=(header=xhr.getResponseHeader("Content-Encoding"))&&header==="gzip";var chunkSize=1048576;if(!hasByteServing)chunkSize=datalength;var doXHR=(from,to)=>{if(from>to)abort(`invalid range (${from}, ${to}) or no bytes requested!`);if(to>datalength-1)abort(`only ${datalength} bytes available! programmer error!`);var xhr=new XMLHttpRequest;xhr.open("GET",url,false);if(datalength!==chunkSize)xhr.setRequestHeader("Range",`bytes=${from}-${to}`);xhr.responseType="arraybuffer";if(xhr.overrideMimeType)xhr.overrideMimeType("text/plain; charset=x-user-defined");xhr.send(null);if(!(xhr.status>=200&&xhr.status<300||xhr.status===304))abort(`Couldn't load ${url}. Status: ${xhr.status}`);if(xhr.response!==void 0)return new Uint8Array(xhr.response||[]);return intArrayFromString(xhr.responseText??"",true)};var lazyArray=this;lazyArray.setDataGetter(chunkNum=>{var start=chunkNum*chunkSize;var end=(chunkNum+1)*chunkSize-1;end=Math.min(end,datalength-1);if(typeof lazyArray.chunks[chunkNum]==="undefined")lazyArray.chunks[chunkNum]=doXHR(start,end);if(typeof lazyArray.chunks[chunkNum]==="undefined")abort("doXHR failed!");return lazyArray.chunks[chunkNum]});if(usesGzip||!datalength){chunkSize=datalength=1;datalength=this.getter(0).length;chunkSize=datalength;out("LazyFiles on gzip forces download of the whole file when length is accessed")}this._length=datalength;this._chunkSize=chunkSize;this.lengthKnown=true}get length(){if(!this.lengthKnown)this.cacheLength();return this._length}get chunkSize(){if(!this.lengthKnown)this.cacheLength();return this._chunkSize}}if(globalThis.XMLHttpRequest){if(!ENVIRONMENT_IS_WORKER)abort("Cannot do synchronous binary XHRs outside webworkers in modern browsers. Use --embed-file or --preload-file in emcc");var lazyArray=new LazyUint8Array;var properties={isDevice:false,contents:lazyArray}}else properties={isDevice:false,url};var node=FS.createFile(parent,name,properties,canRead,canWrite);if(properties.contents)node.contents=properties.contents;else if(properties.url){node.contents=null;node.url=properties.url}Object.defineProperties(node,{usedBytes:{get:function(){return this.contents.length}}});var stream_ops={};for(const[key,fn]of Object.entries(node.stream_ops))stream_ops[key]=(...args)=>{FS.forceLoadFile(node);return fn(...args)};function writeChunks(stream,buffer,offset,length,position){var contents=stream.node.contents;if(position>=contents.length)return 0;var size=Math.min(contents.length-position,length);if(contents.slice)for(var i=0;i<size;i++)buffer[offset+i]=contents[position+i];else for(i=0;i<size;i++)buffer[offset+i]=contents.get(position+i);return size}stream_ops.read=(stream,buffer,offset,length,position)=>{FS.forceLoadFile(node);return writeChunks(stream,buffer,offset,length,position)};stream_ops.mmap=(stream,length,position)=>{FS.forceLoadFile(node);var ptr=mmapAlloc();if(!ptr)throw new FS.ErrnoError(48);writeChunks(stream,HEAP8,ptr,length,position);return{ptr,allocated:true}};node.stream_ops=stream_ops;return node}};var HEAP16;var HEAP32;var HEAP64;var HEAPU32;var HEAPU8;var UTF8ToString_cache={};var UTF8ToString=(ptr,maxBytesToRead,ignoreNul)=>{var useCache=maxBytesToRead==null&&ptr>=1024&&ptr<54461;if(useCache){var rtn=UTF8ToString_cache[ptr];if(rtn!=null)return rtn}rtn=ptr?UTF8ArrayToString(HEAPU8,ptr,maxBytesToRead,ignoreNul):"";if(useCache)UTF8ToString_cache[ptr]=rtn;return rtn};var SYSCALLS={currentUmask:18,calculateAt(dirfd,path,allowEmpty=false){if(PATH.isAbs(path))return path;var dir;if(dirfd===-100)dir=FS.cwd();else{var dirstream=SYSCALLS.getStreamFromFD(dirfd);dir=dirstream.path}if(path.length==0){if(!allowEmpty)throw new FS.ErrnoError(44);return dir}return dir+"/"+path},writeStat(buf,stat){HEAPU32[buf>>2]=stat.dev;HEAPU32[buf+4>>2]=stat.mode;HEAPU32[buf+8>>2]=stat.nlink;HEAPU32[buf+12>>2]=stat.uid;HEAPU32[buf+16>>2]=stat.gid;HEAPU32[buf+20>>2]=stat.rdev;HEAP64[buf+24>>3]=BigInt(stat.size);HEAP32[buf+32>>2]=4096;HEAP32[buf+36>>2]=stat.blocks;var atime=stat.atime.getTime();var mtime=stat.mtime.getTime();var ctime=stat.ctime.getTime();HEAP64[buf+40>>3]=BigInt(Math.floor(atime/1e3));HEAPU32[buf+48>>2]=atime%1e3*1e3*1e3;HEAP64[buf+56>>3]=BigInt(Math.floor(mtime/1e3));HEAPU32[buf+64>>2]=mtime%1e3*1e3*1e3;HEAP64[buf+72>>3]=BigInt(Math.floor(ctime/1e3));HEAPU32[buf+80>>2]=ctime%1e3*1e3*1e3;HEAP64[buf+88>>3]=BigInt(stat.ino);return 0},writeStatFs(buf,stats){HEAPU32[buf+4>>2]=stats.bsize;HEAPU32[buf+60>>2]=stats.bsize;HEAP64[buf+8>>3]=BigInt(stats.blocks);HEAP64[buf+16>>3]=BigInt(stats.bfree);HEAP64[buf+24>>3]=BigInt(stats.bavail);HEAP64[buf+32>>3]=BigInt(stats.files);HEAP64[buf+40>>3]=BigInt(stats.ffree);HEAPU32[buf+48>>2]=stats.fsid;HEAPU32[buf+64>>2]=stats.flags;HEAPU32[buf+56>>2]=stats.namelen},doMsync(addr,stream,len,flags,offset){if(!FS.isFile(stream.node.mode))throw new FS.ErrnoError(43);if(flags&2)return 0;var buffer=HEAPU8.subarray(addr,addr+len);FS.msync(stream,buffer,offset,len,flags)},getStreamFromFD(fd){var stream=FS.getStreamChecked(fd);return stream},varargs:void 0,getStr(ptr){var ret=UTF8ToString(ptr);return ret}};var syscallGetVarargI=()=>{var ret=HEAP32[+SYSCALLS.varargs>>2];SYSCALLS.varargs+=4;return ret};var alignMemory=(size,alignment)=>Math.ceil(size/alignment)*alignment;var getHeapMax=()=>2147483648;var growMemory=size=>{var oldHeapSize=wasmMemory.buffer.byteLength;var pages=(size-oldHeapSize+65535)/65536|0;try{wasmMemory.grow(pages);updateMemoryViews();return 1}catch(e){}};var keepRuntimeAlive=()=>noExitRuntime||0>0;var _proc_exit=code=>{0;if(!keepRuntimeAlive()){Module["onExit"]?.(code);ABORT=true}quit_(code,new ExitStatus(code))};var doReadv=(stream,iov,iovcnt,offset)=>{var ret=0;for(var i=0;i<iovcnt;i++){var ptr=HEAPU32[iov>>2];var len=HEAPU32[iov+4>>2];iov+=8;try{var curr=FS.read(stream,HEAP8,ptr,len,offset)}catch(e){if(ret>0&&e instanceof FS.ErrnoError&&(e.errno==6||e.errno==6))break;throw e}if(curr<0)return-1;ret+=curr;if(curr<len)break;if(typeof offset!=="undefined")offset+=curr}return ret};var bigintToI53Checked=num=>num<-9007199254740992||num>9007199254740992?NaN:Number(num);var doWritev=(stream,iov,iovcnt,offset)=>{if(iovcnt==1)return FS.write(stream,HEAP8,HEAPU32[iov>>2],HEAPU32[iov+4>>2],offset);var total=0;for(var i=0,p=iov;i<iovcnt;i++,p+=8)total+=HEAPU32[p+4>>2];var view=new Uint8Array(total);var voff=0;for(i=0;i<iovcnt;i++,iov+=8){var ptr=HEAPU32[iov>>2];var len=HEAPU32[iov+4>>2];view.set(HEAPU8.subarray(ptr,ptr+len),voff);voff+=len}return FS.write(stream,view,0,total,offset)};var stringToUTF8=(str,outPtr,maxBytesToWrite)=>stringToUTF8Array(str,HEAPU8,outPtr,maxBytesToWrite);var syscallGetVarargP=syscallGetVarargI;var _exit=status=>{0;_proc_exit(status)};FS.createPreloadedFile=(parent,name,url,canRead,canWrite,onload,onerror,dontCreateFile,canOwn,preFinish)=>{FS_preloadFile(parent,name,url,canRead,canWrite,dontCreateFile,canOwn,preFinish).then(onload).catch(onerror)};FS.preloadFile=FS_preloadFile;FS.staticInit();if(Module["noExitRuntime"])noExitRuntime=Module["noExitRuntime"];if(Module["print"])out=Module["print"];if(Module["printErr"])err=Module["printErr"];if(Module["arguments"])Module["arguments"];if(Module["thisProgram"])Module["thisProgram"];var preInit=Module["preInit"];if(preInit){if(typeof preInit==="function")Module["preInit"]=preInit=[preInit];while(preInit.length>0)preInit.shift()()}Module["UTF8ToString"]=UTF8ToString;Module["stringToUTF8"]=stringToUTF8;Module["lengthBytesUTF8"]=lengthBytesUTF8;var _malloc,___trap,wasmMemory;function assignWasmExports(wasmExports){Module["_free"]=wasmExports["free"];_malloc=Module["_malloc"]=wasmExports["malloc"];Module["_tvb_dyn_free_str"]=wasmExports["tvb_dyn_free_str"];Module["_tvb_dyn_set_neural_ode_json"]=wasmExports["tvb_dyn_set_neural_ode_json"];Module["_tvb_dyn_list_models_json"]=wasmExports["tvb_dyn_list_models_json"];Module["_tvb_dyn_eval_f"]=wasmExports["tvb_dyn_eval_f"];Module["_tvb_dyn_vector_field_2d"]=wasmExports["tvb_dyn_vector_field_2d"];Module["_tvb_dyn_nullclines_2d"]=wasmExports["tvb_dyn_nullclines_2d"];Module["_tvb_dyn_integrate"]=wasmExports["tvb_dyn_integrate"];Module["_tvb_dyn_find_equilibria_json"]=wasmExports["tvb_dyn_find_equilibria_json"];Module["_tvb_dyn_find_fixed_points_2d_json"]=wasmExports["tvb_dyn_find_fixed_points_2d_json"];Module["_tvb_dyn_continue_node_json"]=wasmExports["tvb_dyn_continue_node_json"];Module["_tvb_dyn_continue_custom_json"]=wasmExports["tvb_dyn_continue_custom_json"];___trap=wasmExports["__trap"];wasmExports["_emscripten_stack_alloc"];wasmMemory=wasmExports["memory"];wasmExports["__indirect_function_table"]}var wasmImports={__syscall_fcntl64:function(fd,cmd,varargs){SYSCALLS.varargs=varargs;try{var stream=SYSCALLS.getStreamFromFD(fd);switch(cmd){case 0:var arg=syscallGetVarargI();if(arg<0)return-28;while(FS.streams[arg])arg++;var newStream;newStream=FS.dupStream(stream,arg);return newStream.fd;case 1:case 2:return 0;case 3:return stream.flags;case 4:arg=syscallGetVarargI();stream.flags=stream.flags&-289793|arg&289792;return 0;case 12:arg=syscallGetVarargP();HEAP16[arg+0>>1]=2;return 0;case 13:case 14:return 0}return-28}catch(e){if(typeof FS==="undefined"||!(e.name==="ErrnoError"))throw e;return-e.errno}},__syscall_ioctl:function(fd,op,varargs){SYSCALLS.varargs=varargs;try{var stream=SYSCALLS.getStreamFromFD(fd);switch(op){case 21509:if(!stream.tty)return-59;return 0;case 21505:if(!stream.tty)return-59;if(stream.tty.ops.ioctl_tcgets){var termios=stream.tty.ops.ioctl_tcgets(stream);var argp=syscallGetVarargP();HEAP32[argp>>2]=termios.c_iflag||0;HEAP32[argp+4>>2]=termios.c_oflag||0;HEAP32[argp+8>>2]=termios.c_cflag||0;HEAP32[argp+12>>2]=termios.c_lflag||0;for(var i=0;i<32;i++)HEAP8[argp+i+17]=termios.c_cc[i]||0;return 0}return 0;case 21510:case 21511:case 21512:if(!stream.tty)return-59;return 0;case 21506:case 21507:case 21508:if(!stream.tty)return-59;if(stream.tty.ops.ioctl_tcsets){argp=syscallGetVarargP();var c_iflag=HEAP32[argp>>2];var c_oflag=HEAP32[argp+4>>2];var c_cflag=HEAP32[argp+8>>2];var c_lflag=HEAP32[argp+12>>2];var c_cc=[];for(i=0;i<32;i++)c_cc.push(HEAP8[argp+i+17]);return stream.tty.ops.ioctl_tcsets(stream.tty,op,{c_iflag,c_oflag,c_cflag,c_lflag,c_cc})}return 0;case 21519:if(!stream.tty)return-59;argp=syscallGetVarargP();HEAP32[argp>>2]=0;return 0;case 21520:if(!stream.tty)return-59;return-28;case 21537:case 21531:argp=syscallGetVarargP();return FS.ioctl(stream,op,argp);case 21523:if(!stream.tty)return-59;if(stream.tty.ops.ioctl_tiocgwinsz){var winsize=stream.tty.ops.ioctl_tiocgwinsz(stream.tty);argp=syscallGetVarargP();HEAP16[argp>>1]=winsize[0];HEAP16[argp+2>>1]=winsize[1]}return 0;case 21524:if(!stream.tty)return-59;return 0;case 21515:if(!stream.tty)return-59;return 0;default:return-28}}catch(e){if(typeof FS==="undefined"||!(e.name==="ErrnoError"))throw e;return-e.errno}},__syscall_openat:function(dirfd,path,flags,varargs){SYSCALLS.varargs=varargs;try{path=SYSCALLS.getStr(path);path=SYSCALLS.calculateAt(dirfd,path);var mode=varargs?syscallGetVarargI():0;if(flags&64)mode&=~SYSCALLS.currentUmask;return FS.open(path,flags,mode).fd}catch(e){if(typeof FS==="undefined"||!(e.name==="ErrnoError"))throw e;return-e.errno}},_abort_js:()=>abort(""),emscripten_resize_heap:requestedSize=>{var oldSize=HEAPU8.length;requestedSize>>>=0;var maxHeapSize=getHeapMax();if(requestedSize>maxHeapSize)return false;for(var cutDown=1;cutDown<=4;cutDown*=2){var overGrownHeapSize=oldSize*(1+.2/cutDown);overGrownHeapSize=Math.min(overGrownHeapSize,requestedSize+100663296);var newSize=Math.min(maxHeapSize,alignMemory(Math.max(requestedSize,overGrownHeapSize),65536));var replacement=growMemory(newSize);if(replacement)return true}return false},exit:_exit,fd_close:function(fd){try{var stream=SYSCALLS.getStreamFromFD(fd);FS.close(stream);return 0}catch(e){if(typeof FS==="undefined"||!(e.name==="ErrnoError"))throw e;return e.errno}},fd_read:function(fd,iov,iovcnt,pnum){try{var stream=SYSCALLS.getStreamFromFD(fd);var num=doReadv(stream,iov,iovcnt);HEAPU32[pnum>>2]=num;return 0}catch(e){if(typeof FS==="undefined"||!(e.name==="ErrnoError"))throw e;return e.errno}},fd_seek:function(fd,offset,whence,newOffset){offset=bigintToI53Checked(offset);try{if(isNaN(offset))return 22;var stream=SYSCALLS.getStreamFromFD(fd);FS.llseek(stream,offset,whence);HEAP64[newOffset>>3]=BigInt(stream.position);if(stream.getdents&&!offset&&whence===0)stream.getdents=null;return 0}catch(e){if(typeof FS==="undefined"||!(e.name==="ErrnoError"))throw e;return e.errno}},fd_write:function(fd,iov,iovcnt,pnum){try{var stream=SYSCALLS.getStreamFromFD(fd);var num=doWritev(stream,iov,iovcnt);HEAPU32[pnum>>2]=num;return 0}catch(e){if(typeof FS==="undefined"||!(e.name==="ErrnoError"))throw e;return e.errno}},js_tvb_dyn_custom_func:function(ndim,u_ptr,par_ptr,f_ptr){const fn=Module._customFunc;if(typeof fn!=="function"){Module._lastCustomError="Module._customFunc is not a function";return-1}try{fn(ndim,u_ptr,par_ptr,f_ptr);return 0}catch(e){Module._lastCustomError=e&&e.message?String(e.message):String(e);return-2}},js_tvb_dyn_take_last_custom_error:function(){const msg=Module._lastCustomError||"Error in Module._customFunc";Module._lastCustomError="";const len=lengthBytesUTF8(msg)+1;const ptr=_malloc(len);if(ptr)stringToUTF8(msg,ptr,len);return ptr}};var wasmExports;wasmExports=await async function(){function receiveInstance(instance){wasmExports=instance.exports;assignWasmExports(wasmExports);updateMemoryViews();return wasmExports}var info=getWasmImports();var instantiateWasm=Module["instantiateWasm"];if(instantiateWasm)return new Promise(resolve=>{instantiateWasm(info,inst=>resolve(receiveInstance(inst)))});wasmBinaryFile??=findWasmBinary();var result=await instantiateAsync(void 0,wasmBinaryFile,info);var exports=function(result){return receiveInstance(result["instance"])}(result);return exports}();await async function(){preRun();if(runDependencies)await resolveRunDependencies();var setStatus=Module["setStatus"];if(setStatus){setStatus("Running...");await new Promise(resolve=>setTimeout(resolve,1));setTimeout(setStatus,1,"")}if(ABORT)return;initRuntime();Module["onRuntimeInitialized"]?.();postRun()}();
;return Module}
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
