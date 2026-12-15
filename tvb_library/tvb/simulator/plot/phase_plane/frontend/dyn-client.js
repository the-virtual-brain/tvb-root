// Unified TVB WASM dynamics + AUTO2000 asset resolver, UI-thread singleton,
// and lazy Web Worker client (`tvb_dyn_core.wasm` + `tvb_dyn_core.mjs` + `tvb_dyn_worker.js`).

const _UI_WASM_KEY = '__TVB_DYN_UI_WASM__';
const _UI_WASM_PROMISE_KEY = '__TVB_DYN_UI_WASM_PROMISE__';
const _ASSETS_CACHE_KEY = '__TVB_DYN_ASSETS_CACHE__';
const _ASSETS_PENDING_KEY = '__TVB_DYN_ASSETS_PENDING__';
const _WASM_MODULE_PROMISE_KEY = '__TVB_DYN_WASM_MODULE_PROMISE__';
const _BLOB_URLS_KEY = '__TVB_DYN_BLOB_URLS__';
const _CROSS_ORIGIN_WORKER_URLS_KEY = '__TVB_DYN_CROSS_ORIGIN_WORKER_URLS__';

function _toUint8Array(buf) {
  if (buf instanceof Uint8Array) return buf;
  if (buf instanceof ArrayBuffer) return new Uint8Array(buf);
  if (ArrayBuffer.isView(buf)) return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  return new Uint8Array(buf);
}

function _decodeBase64ToBytes(b64) {
  if (typeof Buffer !== 'undefined' && typeof atob !== 'function') {
    return new Uint8Array(Buffer.from(b64, 'base64'));
  }
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.codePointAt(i);
  }
  return bytes;
}

function _decodeUtf8(bytes) {
  if (typeof TextDecoder !== 'undefined') {
    return new TextDecoder('utf-8').decode(bytes);
  }
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes).toString('utf8');
  }
  let out = '';
  for (let i = 0; i < bytes.length; i++) out += String.fromCodePoint(bytes[i]);
  return out;
}

function _isTvbWasmModelSpec(spec) {
  return Boolean(spec && typeof spec === 'object' && typeof spec.tvb_model_id === 'number' && spec.tvb_model_id >= 0);
}

/** True only when ``model`` is backed by a live Jupyter widget comm (not a static/mock proxy). */
export function hasLiveJupyterComm(model) {
  return Boolean(
    model &&
    !model._isMock &&
    typeof model.send === 'function' &&
    typeof model.on === 'function' &&
    (model.widget_manager || model.comm || model._comm)
  );
}

function _makeWorkerBlobUrl(workerSourceOrBytes) {
  if (typeof Blob === 'undefined' || typeof URL === 'undefined' || typeof URL.createObjectURL !== 'function') {
    return null;
  }
  const blob = new Blob([workerSourceOrBytes], { type: 'application/javascript' });
  const url = URL.createObjectURL(blob);
  const tracked = (globalThis[_BLOB_URLS_KEY] ||= new Set());
  tracked.add(url);
  return url;
}

/** Revoke all tracked worker Blob URLs and clear cached asset/WASM module promises. */
export function revokeDynAssetUrls() {
  const tracked = globalThis[_BLOB_URLS_KEY];
  if (tracked && typeof URL !== 'undefined' && typeof URL.revokeObjectURL === 'function') {
    for (const url of tracked) {
      try {
        URL.revokeObjectURL(url);
      } catch (_) {
        // Ignore already-revoked URLs
      }
    }
    tracked.clear();
  }
  const crossOriginMap = globalThis[_CROSS_ORIGIN_WORKER_URLS_KEY];
  if (crossOriginMap) crossOriginMap.clear();
  delete globalThis[_ASSETS_CACHE_KEY];
  delete globalThis[_ASSETS_PENDING_KEY];
  const modCache = globalThis[_WASM_MODULE_PROMISE_KEY];
  if (modCache) modCache.clear();
  const embedded = globalThis.__TVB_DYN_ASSETS__ || globalThis.__PPW_AUTO_ASSETS__;
  if (embedded && embedded._resolved) {
    delete embedded._resolved;
  }
}

/** Abort a pending Tier-3 Jupyter comm asset request owned by ``model`` (e.g. on widget release). */
export function abortPendingDynAssetRequest(model = null) {
  const pending = globalThis[_ASSETS_PENDING_KEY];
  if (pending && (!model || pending.model === model)) {
    pending.abort();
  }
}

function _requestDynAssetsFromKernel(model, timeoutMs = 15000) {
  if (globalThis[_ASSETS_CACHE_KEY]) {
    return globalThis[_ASSETS_CACHE_KEY];
  }
  let abortFn = null;
  const promise = new Promise((resolve, reject) => {
    let settled = false;
    const cleanup = () => {
      clearTimeout(timer);
      model.off?.('msg:custom', onCustomMsg);
      if (globalThis[_ASSETS_PENDING_KEY]?.promise === promise) {
        delete globalThis[_ASSETS_PENDING_KEY];
      }
    };

    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      if (globalThis[_ASSETS_CACHE_KEY] === promise) delete globalThis[_ASSETS_CACHE_KEY];
      reject(new Error('Timed out waiting for TVB dynamics WASM assets from Jupyter kernel.'));
    }, timeoutMs);

    abortFn = () => {
      if (settled) return;
      settled = true;
      cleanup();
      if (globalThis[_ASSETS_CACHE_KEY] === promise) delete globalThis[_ASSETS_CACHE_KEY];
      const err = new Error('TVB dynamics WASM asset request aborted because widget was released.');
      err.isAborted = true;
      reject(err);
    };

    const onCustomMsg = (content, buffers) => {
      if (content?.type !== 'dyn_assets' && content?.type !== 'auto_assets') return;
      if (settled) return;
      settled = true;
      cleanup();
      if (!Array.isArray(buffers) || buffers.length < 2) {
        if (globalThis[_ASSETS_CACHE_KEY] === promise) delete globalThis[_ASSETS_CACHE_KEY];
        reject(new Error('Kernel dyn_assets response missing required binary buffers.'));
        return;
      }
      const wasmBytes = _toUint8Array(buffers[0]);
      if (buffers.length >= 3) {
        const coreMjsBytes = _toUint8Array(buffers[1]);
        const workerBytes = _toUint8Array(buffers[2]);
        const coreMjsSource = _decodeUtf8(coreMjsBytes);
        const workerSource = _decodeUtf8(workerBytes);
        const workerUrl = _makeWorkerBlobUrl(workerBytes);
        resolve({ wasmBytes, coreMjsSource, workerSource, workerUrl });
      } else {
        // Legacy 2-buffer [wasm, worker] payload
        const workerBytes = _toUint8Array(buffers[1]);
        const workerSource = _decodeUtf8(workerBytes);
        const workerUrl = _makeWorkerBlobUrl(workerBytes);
        resolve({ wasmBytes, workerSource, workerUrl });
      }
    };

    model.on('msg:custom', onCustomMsg);
    model.send({ type: 'request_dyn_assets' });
  });
  globalThis[_ASSETS_CACHE_KEY] = promise;
  globalThis[_ASSETS_PENDING_KEY] = { model, promise, abort: abortFn };
  return promise;
}

export async function resolveDynAssets(model) {
  const wasmUrl = model?.get?.('wasm_url') || model?.get?.('auto_wasm_url') || '';
  const workerUrl = model?.get?.('worker_url') || model?.get?.('auto_worker_url') || '';
  const coreMjsUrl = model?.get?.('core_mjs_url') || '';

  // 1. Explicit URL traits (HTTP-cached on static sites like tvb-docs)
  if (wasmUrl || workerUrl || coreMjsUrl) {
    const base = globalThis.location?.href || 'http://localhost/';
    const anchorUrl = new URL(wasmUrl || workerUrl || coreMjsUrl, base);
    const resolvedWasmUrl = wasmUrl
      ? new URL(wasmUrl, base).href
      : new URL('tvb_dyn_core.wasm', anchorUrl).href;
    const resolvedWorkerUrl = workerUrl
      ? new URL(workerUrl, base).href
      : new URL('tvb_dyn_worker.js', anchorUrl).href;
    const resolvedCoreMjsUrl = coreMjsUrl
      ? new URL(coreMjsUrl, base).href
      : new URL('tvb_dyn_core.mjs', anchorUrl).href;
    return {
      wasmUrl: resolvedWasmUrl,
      workerUrl: resolvedWorkerUrl,
      coreMjsUrl: resolvedCoreMjsUrl,
    };
  }

  // 1b. Static sibling fallback via globalThis.__TVB_DYN_BASE_URL__
  const globalBase = typeof globalThis.__TVB_DYN_BASE_URL__ === 'string'
    ? globalThis.__TVB_DYN_BASE_URL__.trim()
    : '';
  if (globalBase) {
    const base = globalThis.location?.href || 'http://localhost/';
    const normalizedBase = globalBase.endsWith('/') ? globalBase : `${globalBase}/`;
    const anchorUrl = new URL(normalizedBase, base);
    return {
      wasmUrl: new URL('tvb_dyn_core.wasm', anchorUrl).href,
      workerUrl: new URL('tvb_dyn_worker.js', anchorUrl).href,
      coreMjsUrl: new URL('tvb_dyn_core.mjs', anchorUrl).href,
    };
  }

  // 2. Standalone HTML embedded assets (zero server / offline HTML)
  const embedded = globalThis.__TVB_DYN_ASSETS__ || globalThis.__PPW_AUTO_ASSETS__;
  if (embedded && (embedded.wasmBase64 || embedded.wasmBytes)) {
    if (!embedded._resolved) {
      const wasmBytes = embedded.wasmBytes
        ? _toUint8Array(embedded.wasmBytes)
        : _decodeBase64ToBytes(embedded.wasmBase64);
      const workerSource = embedded.workerSource || '';
      const coreMjsSource = embedded.coreMjsSource || '';
      const workerUrl = workerSource ? _makeWorkerBlobUrl(workerSource) : null;
      embedded._resolved = {
        wasmBytes,
        coreMjsSource,
        workerSource,
        workerUrl,
      };
    }
    return embedded._resolved;
  }

  // 3. Page-session-cached Jupyter comm handshake (only on live widget comms)
  if (hasLiveJupyterComm(model)) {
    const existingOwner = globalThis[_ASSETS_PENDING_KEY]?.model;
    try {
      return await _requestDynAssetsFromKernel(model);
    } catch (err) {
      // If another widget owned the shared in-flight request and was released before reply,
      // re-request cleanly on this widget's own live comm.
      if (err?.isAborted && existingOwner && existingOwner !== model && hasLiveJupyterComm(model)) {
        return _requestDynAssetsFromKernel(model);
      }
      throw err;
    }
  }

  // 4. Static/lightweight export without bundled WASM assets or live kernel
  throw new Error(
    'TVB dynamics WASM assets are unavailable (no wasm_url/worker_url, embedded __TVB_DYN_ASSETS__, or live Jupyter kernel comm).'
  );
}

// Backward-compatible alias
export const resolveAutoAssets = resolveDynAssets;

/** Synchronous getter for the cached UI-thread tvb_dyn_core WASM instance. */
export function getUiWasm() {
  return globalThis[_UI_WASM_KEY] || null;
}

/** Explicitly inject a pre-initialized tvb_dyn_core WASM instance (for tests or custom hosts). */
export function setUiWasmModule(mod) {
  globalThis[_UI_WASM_KEY] = mod || null;
  if (!mod) {
    delete globalThis[_UI_WASM_PROMISE_KEY];
  } else {
    globalThis[_UI_WASM_PROMISE_KEY] = Promise.resolve(mod);
  }
}

function _wasmModuleCacheKey(assets) {
  if (assets.wasmUrl) return `url:${assets.wasmUrl}`;
  if (assets.wasmBytes) {
    const b = assets.wasmBytes;
    let hash = b.byteLength >>> 0;
    const step = Math.max(1, Math.trunc(b.byteLength / 64));
    for (let i = 0; i < b.byteLength; i += step) {
      hash = (Math.imul(hash, 31) + b[i]) >>> 0;
    }
    return `bytes:${b.byteLength}:${hash}`;
  }
  return null;
}

/** Deduplicate WebAssembly.compile / compileStreaming across UI thread, workers, and multi-card mounts. */
async function _getCompiledWasmModule(assets) {
  if (assets.wasmModule instanceof WebAssembly.Module) {
    return assets.wasmModule;
  }
  if (typeof WebAssembly === 'undefined' || typeof WebAssembly.compile !== 'function') {
    return null;
  }
  const key = _wasmModuleCacheKey(assets);
  if (!key) return null;

  const cache = (globalThis[_WASM_MODULE_PROMISE_KEY] ||= new Map());
  let modPromise = cache.get(key);
  if (!modPromise) {
    modPromise = (async () => {
      if (assets.wasmBytes) {
        return WebAssembly.compile(assets.wasmBytes);
      }
      if (assets.wasmUrl && typeof fetch === 'function') {
        if (typeof WebAssembly.compileStreaming === 'function') {
          try {
            const resp = fetch(assets.wasmUrl, { credentials: 'same-origin' });
            return await WebAssembly.compileStreaming(resp);
          } catch (_) {
            // Fallback when MIME type is not application/wasm or streaming fails
          }
        }
        const resp = await fetch(assets.wasmUrl, { credentials: 'same-origin' });
        if (!resp.ok) {
          throw new Error(`Failed to fetch WASM (${resp.status}): ${assets.wasmUrl}`);
        }
        const buf = await resp.arrayBuffer();
        return WebAssembly.compile(buf);
      }
      return null;
    })().catch(() => {
      cache.delete(key);
      return null;
    });
    cache.set(key, modPromise);
  }
  const mod = await modPromise;
  if (mod instanceof WebAssembly.Module) {
    assets.wasmModule = mod;
    return mod;
  }
  cache.delete(key);
  return null;
}

async function _loadCoreFactoryFromSource(source, baseUrl = '') {
  const isNode = typeof process === 'object' && Boolean(process?.versions?.node);
  const fallbackUrl = isNode ? 'file:///tvb_dyn_core.mjs' : (globalThis.location?.href || 'http://localhost/');
  const effectiveUrl = baseUrl && (!isNode || baseUrl.startsWith('file://')) ? baseUrl : fallbackUrl;
  const patched = source.replace(/\bimport\.meta\.url\b/g, JSON.stringify(effectiveUrl));

  // In browsers, load via Blob ESM URL (zero eval / unsafe-eval).
  if (
    !isNode &&
    typeof Blob !== 'undefined' &&
    typeof URL !== 'undefined' &&
    typeof URL.createObjectURL === 'function'
  ) {
    const blobUrl = URL.createObjectURL(new Blob([patched], { type: 'text/javascript' }));
    try {
      const mod = await import(/* @vite-ignore */ blobUrl);
      const factory = mod?.default || mod;
      if (typeof factory === 'function') return factory;
    } finally {
      URL.revokeObjectURL(blobUrl);
    }
  }

  // In Node.js (or environments without Blob URLs), import via data: ESM URL.
  let b64;
  if (typeof Buffer !== 'undefined' && typeof Buffer.from === 'function') {
    b64 = Buffer.from(patched, 'utf8').toString('base64');
  } else if (typeof btoa === 'function' && typeof TextEncoder !== 'undefined') {
    const bytes = new TextEncoder().encode(patched);
    let bin = '';
    for (let i = 0; i < bytes.length; i += 0x8000) {
      bin += String.fromCodePoint(...bytes.subarray(i, i + 0x8000));
    }
    b64 = btoa(bin);
  } else {
    throw new Error('Unable to load embedded tvb_dyn_core.mjs without Blob or base64 support.');
  }
  const mod = await import(/* @vite-ignore */ `data:text/javascript;base64,${b64}`);
  return mod?.default || mod;
}

async function _instantiateUiWasmFromAssets(assets) {
  let factory = null;
  if (assets.coreMjsSource) {
    factory = await _loadCoreFactoryFromSource(assets.coreMjsSource, assets.wasmUrl || '');
  } else if (assets.coreMjsUrl) {
    const mod = await import(/* @vite-ignore */ assets.coreMjsUrl);
    factory = mod?.default || mod;
  }
  if (typeof factory !== 'function') {
    throw new Error('tvb_dyn_core.mjs factory is unavailable for UI-thread WASM initialization.');
  }

  const opts = {
    print: () => {},
    printErr: () => {},
  };
  let hasInstantiateFailed = false;
  let instantiateFailed = null;
  let rejectInstantiate = null;
  if (assets.wasmModule instanceof WebAssembly.Module) {
    hasInstantiateFailed = true;
    instantiateFailed = new Promise((_, reject) => { rejectInstantiate = reject; });
    opts.instantiateWasm = (imports, successCallback) => {
      WebAssembly.instantiate(assets.wasmModule, imports).then(
        (inst) => {
          successCallback(inst, assets.wasmModule);
        },
        (err) => {
          rejectInstantiate?.(err instanceof Error ? err : new Error(String(err)));
        },
      );
      return {};
    };
  } else if (assets.wasmBytes) {
    opts.wasmBinary = assets.wasmBytes;
  } else if (assets.wasmUrl) {
    opts.locateFile = (path) => (path.endsWith('.wasm') ? assets.wasmUrl : path);
  }
  const initPromise = factory(opts);
  return hasInstantiateFailed ? Promise.race([initPromise, instantiateFailed]) : initPromise;
}

/** Ensure ONE UI-thread tvb_dyn_core.wasm instance is instantiated and cached on globalThis. */
export async function ensureUiWasm(model) {
  if (globalThis[_UI_WASM_KEY]) {
    return globalThis[_UI_WASM_KEY];
  }
  if (globalThis[_UI_WASM_PROMISE_KEY]) {
    return globalThis[_UI_WASM_PROMISE_KEY];
  }
  const promise = (async () => {
    const assets = await resolveDynAssets(model);
    await _getCompiledWasmModule(assets);
    const instance = await _instantiateUiWasmFromAssets(assets);
    globalThis[_UI_WASM_KEY] = instance;
    return instance;
  })().catch((err) => {
    delete globalThis[_UI_WASM_PROMISE_KEY];
    throw err;
  });
  globalThis[_UI_WASM_PROMISE_KEY] = promise;
  return promise;
}

async function _spawnWorker(workerUrl) {
  const crossOriginMap = (globalThis[_CROSS_ORIGIN_WORKER_URLS_KEY] ||= new Map());
  const effectiveUrl = crossOriginMap.get(workerUrl) || workerUrl;
  try {
    return new Worker(effectiveUrl);
  } catch (err) {
    const isSecurityErr =
      err?.name === 'SecurityError' ||
      /cross-origin|origin|SecurityError/i.test(String(err?.message || err));
    if (!isSecurityErr || typeof fetch !== 'function' || effectiveUrl !== workerUrl) {
      throw err;
    }
    const resp = await fetch(workerUrl);
    if (!resp.ok) {
      throw new Error(`Failed to fetch cross-origin worker (${resp.status}): ${workerUrl}`);
    }
    const src = await resp.text();
    const blobUrl = _makeWorkerBlobUrl(src);
    if (!blobUrl) throw err;
    crossOriginMap.set(workerUrl, blobUrl);
    return new Worker(blobUrl);
  }
}

export function createDynWorkerClient(model) {
  let worker = null;
  let readyPromise = null;
  let assetsPromise = null;
  let pendingJob = null;
  let rejectStartup = null;
  let nextJobId = 1;
  let runEpoch = 0;

  function _clearWorker() {
    if (rejectStartup) {
      const fn = rejectStartup;
      rejectStartup = null;
      fn(new Error('AUTO2000 continuation cancelled'));
    }
    if (worker) {
      worker.terminate();
      worker = null;
    }
    readyPromise = null;
  }

  function _rejectPending(err) {
    if (!pendingJob) return;
    const job = pendingJob;
    pendingJob = null;
    if (job.timer) clearTimeout(job.timer);
    job.reject(err);
  }

  async function _ensureWorkerReady() {
    if (readyPromise) return readyPromise;
    const startEpoch = runEpoch;
    const p = (async () => {
      if (!assetsPromise) {
        assetsPromise = resolveDynAssets(model).catch((err) => {
          assetsPromise = null;
          throw err;
        });
      }
      const assets = await assetsPromise;
      if (startEpoch !== runEpoch) {
        throw new Error('AUTO2000 continuation cancelled');
      }
      if (!assets.workerUrl) {
        throw new Error('Worker URL is unavailable in this runtime environment.');
      }
      const wasmModule = await _getCompiledWasmModule(assets);
      if (startEpoch !== runEpoch) {
        throw new Error('AUTO2000 continuation cancelled');
      }

      const w = await _spawnWorker(assets.workerUrl);
      if (startEpoch !== runEpoch) {
        w.terminate();
        throw new Error('AUTO2000 continuation cancelled');
      }
      worker = w;

      try {
        await new Promise((resolve, reject) => {
          const cleanup = () => {
            w.removeEventListener('message', onMessage);
            w.removeEventListener('error', onError);
            if (rejectStartup === onCancel) rejectStartup = null;
          };
          const onCancel = (err) => {
            cleanup();
            reject(err);
          };
          const onMessage = (event) => {
            const data = event.data || {};
            if (data.type === 'ready') {
              cleanup();
              resolve();
            } else if (data.type === 'error' && data.jobId === undefined) {
              cleanup();
              reject(new Error(data.message || 'TVB dynamics worker initialization failed'));
            }
          };
          const onError = (err) => {
            cleanup();
            reject(new Error(err?.message || 'TVB dynamics worker failed to load'));
          };
          rejectStartup = onCancel;
          w.addEventListener('message', onMessage);
          w.addEventListener('error', onError);
          w.postMessage({
            type: 'init',
            wasmModule: wasmModule || null,
            wasmBytes: assets.wasmBytes || null,
            wasmUrl: assets.wasmUrl || null,
          });
        });
      } catch (err) {
        w.terminate();
        if (worker === w) worker = null;
        throw err;
      }

      if (startEpoch !== runEpoch) {
        w.terminate();
        if (worker === w) worker = null;
        throw new Error('AUTO2000 continuation cancelled');
      }

      w.addEventListener('message', (event) => {
        if (worker !== w) return;
        const data = event.data || {};
        if (!pendingJob || data.jobId !== pendingJob.jobId) return;
        const job = pendingJob;
        pendingJob = null;
        if (job.timer) clearTimeout(job.timer);
        if (data.type === 'result') {
          job.resolve({
            branch: data.branch,
            specialPoints: data.specialPoints,
            restartHandles: data.restartHandles,
            elapsedMs: data.elapsedMs,
          });
        } else if (data.type === 'error') {
          job.reject(new Error(data.message || 'AUTO2000 continuation failed'));
        }
      });

      w.addEventListener('error', (err) => {
        if (worker !== w) return;
        _clearWorker();
        _rejectPending(new Error(err?.message || 'TVB dynamics worker crashed'));
      });
    })().catch((err) => {
      if (readyPromise === p) {
        readyPromise = null;
      }
      if (startEpoch === runEpoch) {
        _clearWorker();
      }
      throw err;
    });

    readyPromise = p;
    return p;
  }

  function cancel() {
    runEpoch++;
    _clearWorker();
    _rejectPending(new Error('AUTO2000 continuation cancelled'));
  }

  async function run(payload, { timeoutMs = 30000 } = {}) {
    if (pendingJob) {
      _rejectPending(new Error('AUTO2000 continuation superseded by a new run'));
    }
    const myEpoch = runEpoch;
    await _ensureWorkerReady();
    if (myEpoch !== runEpoch || !worker) {
      throw new Error('AUTO2000 continuation cancelled');
    }
    const jobId = nextJobId++;
    return new Promise((resolve, reject) => {
      let timer = null;
      if (timeoutMs > 0) {
        timer = setTimeout(() => {
          if (pendingJob && pendingJob.jobId === jobId) {
            _clearWorker();
            _rejectPending(new Error(`AUTO2000 continuation timed out after ${timeoutMs}ms`));
          }
        }, timeoutMs);
      }
      pendingJob = { jobId, resolve, reject, timer };
      worker.postMessage({ type: 'run', jobId, ...payload });
    });
  }

  return { run, cancel };
}

// Backward-compatible alias for code expecting createAutoClient
export const createAutoClient = createDynWorkerClient;
