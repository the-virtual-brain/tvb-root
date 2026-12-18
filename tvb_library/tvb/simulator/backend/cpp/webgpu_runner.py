# -*- coding: utf-8 -*-
"""Synchronous browser WebGPU compute executor for TVB WGSL parameter sweeps.

Runs compute passes in a pre-spawned dedicated Web Worker (``tvb-sync-webgpu-worker.js``)
and bridges synchronous C++ / Python execution via ``SharedArrayBuffer`` +
``Atomics.wait`` / ``Atomics.notify`` (one RPC per batch, single-shot per chunk).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

_SHADER_DIR = Path(__file__).resolve().parent / "shaders_wgsl"
_NUM_SWEEP_PIPELINES = 52
_NUM_DL_PIPELINES = 20
_UBO_BYTES = 128
_PC_COMPACT_WORDS = 16
_PC_STRIDE_WORDS = 64  # 256-byte dynamic uniform buffer stride
_SWEEP_META_STRIDE = 4  # [pid, wg_x, cmd_idx, flags]
_INCLUDE_RE = re.compile(r'^\s*//\s*@include\s+"([^"]+)"\s*$')

_MANIFEST_CACHE: Dict[Path, Dict[str, str]] = {}
_WGSL_CACHE: Dict[Tuple[Path, str], str] = {}
_PROBE_CACHE: Optional[Dict[str, Any]] = None
_COMPILED_SWEEP_PIDS: set[int] = set()
_COMPILED_DL_HASHES: Dict[int, str] = {}

_RUNNER_JS = r"""
if (!globalThis.__tvbWebGpuRunner) {
  class TvbWebGpuRunner {
    constructor() {
      this.ready = false;
      this.initPromise = null;
      this.adapter = null;
      this.device = null;
      this.adapterInfo = {};
      this.bgl = null;
      this.pipelineLayout = null;
      this.sweepPipelines = Object.create(null);
      this.dlPipelines = Object.create(null);
      this.activeProgram = "sweep";
      this.bindGroup = null;
      this.staticBuf = null;
      this.simBuf = null;
      this.mfBuf = null;
      this.outBuf = null;
      this.flagsBuf = null;
      this.uboBuf = null;
      this.pcBuf = null;
      this.outStage = null;
      this.flagsStage = null;
      this.mfStage = null;
      this.caps = {
        static: 0,
        sim: 0,
        mf: 0,
        out: 0,
        flags: 0,
        pc: 0,
        outStage: 0,
        flagsStage: 0,
        mfStage: 0,
      };
      this._pcScratch = null;
      this._curMeta = new Uint32Array(0);
      this._curMetaStride = 4;
      this.lastErrors = [];
    }

    _toU32View(arr) {
      if (!arr || arr.byteLength === 0) {
        return new Uint32Array(0);
      }
      if ((arr.byteOffset & 3) === 0 && (arr.byteLength & 3) === 0) {
        return new Uint32Array(arr.buffer, arr.byteOffset, arr.byteLength >>> 2);
      }
      const nBytes = arr.byteLength;
      const aligned = new Uint8Array((nBytes + 3) & ~3);
      aligned.set(new Uint8Array(arr.buffer, arr.byteOffset, nBytes));
      return new Uint32Array(aligned.buffer);
    }

    async ensureReady() {
      if (this.ready) return this.info();
      if (this.initPromise) return await this.initPromise;
      this.initPromise = this._init();
      try {
        return await this.initPromise;
      } catch (err) {
        this.initPromise = null;
        throw err;
      }
    }

    async _init() {
      if (typeof navigator === "undefined" || !navigator.gpu) {
        throw new Error("navigator.gpu is unavailable in this browser/worker context");
      }
      let adapter = await navigator.gpu.requestAdapter({
        powerPreference: "high-performance",
      });
      if (!adapter) {
        adapter = await navigator.gpu.requestAdapter();
      }
      if (!adapter) {
        throw new Error("navigator.gpu.requestAdapter() returned null (no GPU adapter)");
      }
      this.adapter = adapter;

      let rawInfo = {};
      try {
        if (adapter.info) {
          rawInfo = adapter.info;
        } else if (typeof adapter.requestAdapterInfo === "function") {
          rawInfo = await adapter.requestAdapterInfo();
        }
      } catch (_e) {
        rawInfo = {};
      }
      const vendor = String(rawInfo.vendor || "");
      const architecture = String(rawInfo.architecture || "");
      const devStr = String(rawInfo.device || "");
      const description = String(rawInfo.description || "");
      const isFallback = Boolean(
        rawInfo.isFallbackAdapter !== undefined
          ? rawInfo.isFallbackAdapter
          : adapter.isFallbackAdapter
      );
      const joined = (description + " " + devStr + " " + architecture + " " + vendor).toLowerCase();
      const isSw =
        isFallback ||
        joined.includes("swiftshader") ||
        joined.includes("llvmpipe") ||
        joined.includes("lavapipe") ||
        joined.includes("software") ||
        joined.includes("microsoft basic render") ||
        joined.includes("warp");

      const displayName =
        description ||
        [vendor, architecture, devStr].filter(Boolean).join(" ") ||
        "WebGPU Adapter";

      this.adapterInfo = {
        name: displayName,
        vendor,
        architecture,
        device: devStr,
        description,
        isFallbackAdapter: isFallback,
        isSoftwareRasterizer: isSw,
      };

      const wantMaxBinding = Math.min(
        Number(adapter.limits.maxStorageBufferBindingSize || (128 * 1024 * 1024)),
        1024 * 1024 * 1024
      );
      const wantMaxBuffer = Math.min(
        Number(adapter.limits.maxBufferSize || (256 * 1024 * 1024)),
        2 * 1024 * 1024 * 1024 - 4
      );
      let device = null;
      try {
        device = await adapter.requestDevice({
          requiredLimits: {
            maxStorageBufferBindingSize: wantMaxBinding,
            maxBufferSize: wantMaxBuffer,
          },
        });
      } catch (_e) {
        device = await adapter.requestDevice();
      }
      this.device = device;
      device.addEventListener("uncapturederror", (ev) => {
        const msg = ev && ev.error ? ev.error.message : String(ev);
        this.lastErrors.push(msg);
      });

      this.bgl = device.createBindGroupLayout({
        label: "tvb_arena_bgl",
        entries: [
          { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
          { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
          { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
          { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
        ],
      });
      this.pipelineLayout = device.createPipelineLayout({
        label: "tvb_arena_layout",
        bindGroupLayouts: [this.bgl],
      });

      this.uboBuf = device.createBuffer({
        label: "tvb_ubo",
        size: 128,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.ready = true;
      return this.info();
    }

    async ensurePipelines(program, shaderPids, shaderCodes, forceReplace = false) {
      if (!shaderPids || shaderPids.length === 0) return;
      const dev = this.device;
      const target = program === "dl" ? this.dlPipelines : this.sweepPipelines;
      for (let idx = 0; idx < shaderPids.length; idx++) {
        const pidKey = String(shaderPids[idx]);
        const code = String(shaderCodes[idx]);
        if (!forceReplace && target[pidKey]) {
          continue;
        }
        dev.pushErrorScope("validation");
        let popped = false;
        try {
          const mod = dev.createShaderModule({
            label: "tvb_" + program + "_" + pidKey,
            code,
          });
          const compInfo = await mod.getCompilationInfo();
          const errs = (compInfo.messages || []).filter((m) => m.type === "error");
          if (errs.length > 0) {
            throw new Error(
              "WGSL compile error in " + program + " shader " + pidKey + ": " +
              errs.map((m) => "L" + m.lineNum + ":" + m.linePos + " " + m.message).join("; ")
            );
          }
          const pipe = await dev.createComputePipelineAsync({
            label: "tvb_" + program + "_pipe_" + pidKey,
            layout: this.pipelineLayout,
            compute: { module: mod, entryPoint: "main" },
          });
          const valErr = await dev.popErrorScope();
          popped = true;
          if (valErr) {
            throw new Error(
              "Pipeline validation error in " + program + " shader " + pidKey + ": " + valErr.message
            );
          }
          target[pidKey] = pipe;
        } finally {
          if (!popped) {
            await dev.popErrorScope().catch(() => null);
          }
        }
      }
    }

    clearCache() {
      this.sweepPipelines = Object.create(null);
      this.dlPipelines = Object.create(null);
    }

    setProgram(name) {
      this.activeProgram = name === "dl" ? "dl" : "sweep";
    }

    info() {
      if (!this.device) {
        return { available: false };
      }
      return {
        available: true,
        adapter: this.adapterInfo,
        limits: {
          maxStorageBufferBindingSize: Number(this.device.limits.maxStorageBufferBindingSize),
          maxBufferSize: Number(this.device.limits.maxBufferSize),
          maxComputeWorkgroupsPerDimension: Number(
            this.device.limits.maxComputeWorkgroupsPerDimension || 65535
          ),
          maxComputeWorkgroupStorageSize: Number(
            this.device.limits.maxComputeWorkgroupStorageSize || 16384
          ),
          minUniformBufferOffsetAlignment: Number(
            this.device.limits.minUniformBufferOffsetAlignment || 256
          ),
        },
      };
    }

    _ensureBuffers(
      staticBytes,
      simBytes,
      mfBytes,
      outBytes,
      flagsBytes,
      pcBytes,
      needMfReadback
    ) {
      const dev = this.device;
      let rebind = !this.bindGroup;
      const align4 = (n) => Math.max(64, (n + 3) & ~3);
      const maxBinding = Number(dev.limits.maxStorageBufferBindingSize || (128 * 1024 * 1024));
      const maxBuffer = Number(dev.limits.maxBufferSize || (256 * 1024 * 1024));
      const storageLimit = Math.min(maxBinding, maxBuffer);
      const checkStorage = (name, need) => {
        if (need > storageLimit) {
          throw new RangeError(
            "WebGPU buffer '" + name + "' requires " + need +
            " bytes, exceeding device limit " + storageLimit + " bytes"
          );
        }
      };
      const growCap = (need, cur, limit) => {
        if (need <= cur) return cur;
        if (need >= limit) return need;
        return Math.min(limit, Math.max(need, cur * 2));
      };

      const sNeed = align4(staticBytes);
      checkStorage("tvb_static", sNeed);
      if (sNeed > this.caps.static) {
        if (this.staticBuf) this.staticBuf.destroy();
        this.caps.static = growCap(sNeed, this.caps.static, storageLimit);
        this.staticBuf = dev.createBuffer({
          label: "tvb_static",
          size: this.caps.static,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      const simNeed = align4(simBytes);
      checkStorage("tvb_sim", simNeed);
      if (simNeed > this.caps.sim) {
        if (this.simBuf) this.simBuf.destroy();
        this.caps.sim = simNeed;
        this.simBuf = dev.createBuffer({
          label: "tvb_sim",
          size: this.caps.sim,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      const mfNeed = align4(mfBytes);
      checkStorage("tvb_mf", mfNeed);
      if (mfNeed > this.caps.mf) {
        if (this.mfBuf) this.mfBuf.destroy();
        this.caps.mf = mfNeed;
        this.mfBuf = dev.createBuffer({
          label: "tvb_mf",
          size: this.caps.mf,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }
      if (needMfReadback && mfNeed > this.caps.mfStage) {
        if (this.mfStage) this.mfStage.destroy();
        this.caps.mfStage = mfNeed;
        this.mfStage = dev.createBuffer({
          label: "tvb_mf_stage",
          size: this.caps.mfStage,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }

      const outNeed = align4(outBytes);
      checkStorage("tvb_out", outNeed);
      if (outNeed > this.caps.out) {
        if (this.outBuf) this.outBuf.destroy();
        this.caps.out = outNeed;
        this.outBuf = dev.createBuffer({
          label: "tvb_out",
          size: this.caps.out,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }
      if (outNeed > this.caps.outStage) {
        if (this.outStage) this.outStage.destroy();
        this.caps.outStage = outNeed;
        this.outStage = dev.createBuffer({
          label: "tvb_out_stage",
          size: this.caps.outStage,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }

      const flgNeed = align4(flagsBytes);
      checkStorage("tvb_flags", flgNeed);
      if (flgNeed > this.caps.flags) {
        if (this.flagsBuf) this.flagsBuf.destroy();
        this.caps.flags = growCap(flgNeed, this.caps.flags, storageLimit);
        this.flagsBuf = dev.createBuffer({
          label: "tvb_flags",
          size: this.caps.flags,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }
      if (this.caps.flags > this.caps.flagsStage) {
        if (this.flagsStage) this.flagsStage.destroy();
        this.caps.flagsStage = this.caps.flags;
        this.flagsStage = dev.createBuffer({
          label: "tvb_flags_stage",
          size: this.caps.flagsStage,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
      }

      const pcNeed = Math.max(256, align4(pcBytes));
      if (pcNeed > maxBuffer) {
        throw new RangeError(
          "WebGPU buffer 'tvb_pc' requires " + pcNeed +
          " bytes, exceeding maxBufferSize " + maxBuffer + " bytes"
        );
      }
      if (pcNeed > this.caps.pc) {
        if (this.pcBuf) this.pcBuf.destroy();
        this.caps.pc = growCap(pcNeed, this.caps.pc, maxBuffer);
        this.pcBuf = dev.createBuffer({
          label: "tvb_pc",
          size: this.caps.pc,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        rebind = true;
      }

      if (rebind) {
        this.bindGroup = dev.createBindGroup({
          label: "tvb_arena_bg",
          layout: this.bgl,
          entries: [
            { binding: 0, resource: { buffer: this.staticBuf, offset: 0, size: this.caps.static } },
            { binding: 1, resource: { buffer: this.simBuf, offset: 0, size: this.caps.sim } },
            { binding: 2, resource: { buffer: this.mfBuf, offset: 0, size: this.caps.mf } },
            { binding: 3, resource: { buffer: this.outBuf, offset: 0, size: this.caps.out } },
            { binding: 4, resource: { buffer: this.flagsBuf, offset: 0, size: this.caps.flags } },
            { binding: 5, resource: { buffer: this.uboBuf, offset: 0, size: 128 } },
            { binding: 6, resource: { buffer: this.pcBuf, offset: 0, size: 64 } },
          ],
        });
      }
    }

    uploadInputs(
      staticArr,
      simInitArr,
      mfInitArr,
      uboArr,
      simTotalWords,
      mfTotalWords,
      outTotalWords,
      flagsTotalWords,
      maxPcSlots,
      needMfReadback
    ) {
      const staticU32 = this._toU32View(staticArr);
      const simInitU32 = this._toU32View(simInitArr);
      const mfInitU32 = this._toU32View(mfInitArr);
      const uboU32 = this._toU32View(uboArr);

      const simTotalBytes = Math.max(simInitU32.byteLength, simTotalWords * 4);
      const mfTotalBytes = Math.max(mfInitU32.byteLength, mfTotalWords * 4);
      const outTotalBytes = outTotalWords * 4;
      const flagsTotalBytes = flagsTotalWords * 4;
      const maxPcBytes = Math.max(256, maxPcSlots * 256);

      this._ensureBuffers(
        staticU32.byteLength,
        simTotalBytes,
        mfTotalBytes,
        outTotalBytes,
        flagsTotalBytes,
        maxPcBytes,
        Boolean(needMfReadback)
      );
      this.lastErrors.length = 0;
      const q = this.device.queue;
      if (staticU32.byteLength > 0) q.writeBuffer(this.staticBuf, 0, staticU32);
      if (simInitU32.byteLength > 0) q.writeBuffer(this.simBuf, 0, simInitU32);
      if (mfInitU32.byteLength > 0) q.writeBuffer(this.mfBuf, 0, mfInitU32);
      if (uboU32.byteLength > 0) q.writeBuffer(this.uboBuf, 0, uboU32);

      const enc = this.device.createCommandEncoder();
      if (simTotalBytes > simInitU32.byteLength) {
        enc.clearBuffer(
          this.simBuf,
          simInitU32.byteLength,
          simTotalBytes - simInitU32.byteLength
        );
      }
      if (mfTotalBytes > mfInitU32.byteLength) {
        enc.clearBuffer(
          this.mfBuf,
          mfInitU32.byteLength,
          mfTotalBytes - mfInitU32.byteLength
        );
      }
      if (outTotalBytes > 0) {
        enc.clearBuffer(this.outBuf, 0, outTotalBytes);
      }
      if (flagsTotalBytes > 0) {
        enc.clearBuffer(this.flagsBuf, 0, flagsTotalBytes);
      }
      q.submit([enc.finish()]);
    }

    uploadChunk(metaArr, pcArr, metaStride, pcWordsPerCmd) {
      const metaU32 = this._toU32View(metaArr);
      const pcU32 = this._toU32View(pcArr);
      const stride = metaStride || 4;
      const nCmds = (metaU32.length / stride) | 0;
      this._curMeta = new Uint32Array(metaU32);
      this._curMetaStride = stride;

      if (nCmds === 0) return;

      const pcW = pcWordsPerCmd || 16;
      if (pcW === 64) {
        this.device.queue.writeBuffer(this.pcBuf, 0, pcU32, 0, nCmds * 64);
        return;
      }

      const needWords = nCmds * 64;
      if (!this._pcScratch || this._pcScratch.length < needWords) {
        this._pcScratch = new Uint32Array(needWords);
      }
      const scratch = this._pcScratch;
      for (let i = 0; i < nCmds; i++) {
        const srcOff = i * pcW;
        const dstOff = i * 64;
        const copyLen = Math.min(16, pcW);
        for (let k = 0; k < copyLen; k++) {
          scratch[dstOff + k] = pcU32[srcOff + k];
        }
      }
      this.device.queue.writeBuffer(this.pcBuf, 0, scratch, 0, needWords);
    }

    async dispatchChunk(
      isLast,
      outTotalWords,
      flagsTotalWords,
      mfTotalWords,
      needMfReadback,
      waitWorkDone
    ) {
      const dev = this.device;
      const meta = this._curMeta;
      const stride = this._curMetaStride;
      const nCmds = (meta.length / stride) | 0;
      const pipeMap = this.activeProgram === "dl" ? this.dlPipelines : this.sweepPipelines;
      const maxWgX = Number(dev.limits.maxComputeWorkgroupsPerDimension || 65535);

      const enc = dev.createCommandEncoder();
      if (nCmds > 0) {
        const pass = enc.beginComputePass();
        let lastPipe = -1;
        for (let i = 0; i < nCmds; i++) {
          const pid = meta[i * stride + 0];
          let wgX = meta[i * stride + 1];
          const rawOff = meta[i * stride + 2];
          const pcOff = stride === 4 ? (rawOff * 256) : rawOff;
          if (wgX === 0) continue;
          if (wgX > maxWgX) {
            if (this.activeProgram === "dl") {
              wgX = maxWgX;
            } else {
              throw new RangeError(
                "WebGPU sweep pid " + pid + " requested wgX=" + wgX +
                " > maxComputeWorkgroupsPerDimension=" + maxWgX
              );
            }
          }
          if (pid !== lastPipe) {
            const pipe = pipeMap[String(pid)];
            if (!pipe) {
              throw new Error(
                "Missing WebGPU compute pipeline for pid " + pid + " (" + this.activeProgram + ")"
              );
            }
            pass.setPipeline(pipe);
            lastPipe = pid;
          }
          pass.setBindGroup(0, this.bindGroup, [pcOff]);
          pass.dispatchWorkgroups(wgX, 1, 1);
        }
        pass.end();
      }

      if (isLast) {
        if (outTotalWords > 0) {
          enc.copyBufferToBuffer(this.outBuf, 0, this.outStage, 0, outTotalWords * 4);
        }
        if (flagsTotalWords > 0) {
          enc.copyBufferToBuffer(this.flagsBuf, 0, this.flagsStage, 0, flagsTotalWords * 4);
        }
        if (needMfReadback && mfTotalWords > 0) {
          enc.copyBufferToBuffer(this.mfBuf, 0, this.mfStage, 0, mfTotalWords * 4);
        }
      }
      dev.queue.submit([enc.finish()]);

      if (waitWorkDone && !isLast) {
        await dev.queue.onSubmittedWorkDone();
      }
      if (isLast) {
        const maps = [];
        if (outTotalWords > 0) {
          maps.push(this.outStage.mapAsync(GPUMapMode.READ, 0, outTotalWords * 4));
        }
        if (flagsTotalWords > 0) {
          maps.push(this.flagsStage.mapAsync(GPUMapMode.READ, 0, flagsTotalWords * 4));
        }
        if (needMfReadback && mfTotalWords > 0) {
          maps.push(this.mfStage.mapAsync(GPUMapMode.READ, 0, mfTotalWords * 4));
        }
        if (maps.length > 0) {
          await Promise.all(maps);
        }
      }
      if (this.lastErrors.length > 0) {
        throw new Error("WebGPU uncaptured error: " + this.lastErrors.join("; "));
      }
    }

    unmapAllStaging() {
      for (const st of [this.outStage, this.flagsStage, this.mfStage]) {
        if (st) {
          try {
            st.unmap();
          } catch (_e) {}
        }
      }
    }

    readMappedAndUnmap(
      outDstArr,
      flagsDstArr,
      mfDstArr,
      outTotalWords,
      flagsTotalWords,
      mfTotalWords,
      needMfReadback
    ) {
      if (outTotalWords > 0) {
        const outDst = this._toU32View(outDstArr);
        const outMapped = new Uint32Array(
          this.outStage.getMappedRange(0, outTotalWords * 4)
        );
        outDst.set(outMapped);
        this.outStage.unmap();
      }
      if (flagsTotalWords > 0) {
        const flagsDst = this._toU32View(flagsDstArr);
        const flagsMapped = new Uint32Array(
          this.flagsStage.getMappedRange(0, flagsTotalWords * 4)
        );
        flagsDst.set(flagsMapped);
        this.flagsStage.unmap();
      }
      if (needMfReadback && mfTotalWords > 0) {
        const mfDst = this._toU32View(mfDstArr);
        const mfMapped = new Uint32Array(
          this.mfStage.getMappedRange(0, mfTotalWords * 4)
        );
        mfDst.set(mfMapped);
        this.mfStage.unmap();
      }
    }
  }
  globalThis.__tvbWebGpuRunner = new TvbWebGpuRunner();
}
return globalThis.__tvbWebGpuRunner;
"""

_SYNC_WORKER_BODY_JS = r"""
"use strict";
const runner = (new Function(__RUNNER_JS_JSON__))();
const enc = new TextEncoder();
function reply(ctrlSab, metaSab, status, obj, reqId) {
  const ctrl = new Int32Array(ctrlSab);
  if (reqId !== undefined && Atomics.load(ctrl, 2) !== reqId) {
    return;
  }
  const meta = new Uint8Array(metaSab);
  let bytes = enc.encode(JSON.stringify(obj));
  if (bytes.length > meta.length) {
    const errText = obj && obj.error ? String(obj.error) : "WebGPU worker reply exceeded meta buffer";
    const truncated = { error: errText.slice(0, Math.max(64, meta.length - 64)) };
    bytes = enc.encode(JSON.stringify(truncated));
  }
  const n = Math.min(bytes.length, meta.length);
  meta.set(bytes.subarray(0, n), 0);
  Atomics.store(ctrl, 1, n);
  Atomics.store(ctrl, 0, status);
  Atomics.notify(ctrl, 0, 1);
}
async function executeTape(m, program) {
  await runner.ensureReady();
  if (m.shaderPids && m.shaderPids.length > 0) {
    await runner.ensurePipelines(
      program,
      m.shaderPids,
      m.shaderCodes || [],
      Boolean(m.forceReplaceShaders)
    );
  }
  runner.setProgram(program);
  try {
    const needMf = Boolean(m.needMfReadback);
    runner.uploadInputs(
      new Uint32Array(m.staticBuf),
      new Uint32Array(m.simInitBuf),
      new Uint32Array(m.mfInitBuf),
      new Uint32Array(m.uboBuf),
      m.simTotal,
      m.mfTotal,
      m.outTotal,
      m.flagsTotal,
      m.maxPcSlots,
      needMf
    );
    const nChunks = m.chunkMetas.length;
    const metaStride = m.metaStride || 4;
    const pcWordsPerCmd = m.pcWordsPerCmd || 16;
    if (nChunks === 0) {
      await runner.dispatchChunk(
        true,
        m.outTotal,
        m.flagsTotal,
        m.mfTotal,
        needMf,
        false
      );
    } else {
      for (let i = 0; i < nChunks; i++) {
        runner.uploadChunk(
          new Uint32Array(m.chunkMetas[i]),
          new Uint32Array(m.chunkPcs[i]),
          metaStride,
          pcWordsPerCmd
        );
        await runner.dispatchChunk(
          i === nChunks - 1,
          m.outTotal,
          m.flagsTotal,
          m.mfTotal,
          needMf,
          Boolean(m.syncPerChunk)
        );
      }
    }
    const outView = new Uint32Array(m.outSab, 0, m.outTotal);
    const flagsView = new Uint32Array(m.outSab, m.outTotal * 4, m.flagsTotal);
    const mfView = needMf
      ? new Uint32Array(m.outSab, (m.outTotal + m.flagsTotal) * 4, m.mfTotal)
      : null;
    runner.readMappedAndUnmap(
      outView,
      flagsView,
      mfView,
      m.outTotal,
      m.flagsTotal,
      m.mfTotal,
      needMf
    );
  } finally {
    runner.unmapAllStaging();
    runner.setProgram("sweep");
  }
}
self.onmessage = async (ev) => {
  const m = ev.data;
  try {
    if (m.op === "init") {
      const info = await runner.ensureReady();
      reply(m.ctrlSab, m.metaSab, 1, info, m.reqId);
    } else if (m.op === "ensurePipelines") {
      await runner.ensureReady();
      await runner.ensurePipelines(
        m.program || "sweep",
        m.shaderPids || [],
        m.shaderCodes || [],
        Boolean(m.forceReplaceShaders)
      );
      reply(m.ctrlSab, m.metaSab, 1, { ok: true }, m.reqId);
    } else if (m.op === "clearCache") {
      runner.clearCache();
      reply(m.ctrlSab, m.metaSab, 1, { ok: true }, m.reqId);
    } else if (m.op === "runBatch") {
      await executeTape(m, m.program || "sweep");
      reply(m.ctrlSab, m.metaSab, 1, { ok: true }, m.reqId);
    } else if (m.op === "dl_tape") {
      await executeTape(m, "dl");
      reply(m.ctrlSab, m.metaSab, 1, { ok: true }, m.reqId);
    } else {
      throw new Error("Unknown sync WebGPU worker op: " + m.op);
    }
  } catch (err) {
    const msg = err && err.stack ? String(err.stack) : String(err);
    reply(m.ctrlSab, m.metaSab, -1, { error: msg }, m.reqId);
  }
};
"""

_SYNC_BRIDGE_JS = r"""
if (!globalThis.__tvbSyncWebGpuBridge) {
  const WORKER_SRC = __WORKER_SRC_JSON__;

  class TvbSyncWebGpuBridge {
    constructor() {
      this.worker = null;
      this.ready = false;
      this.cachedInfo = null;
      this.ctrlSab = null;
      this.metaSab = null;
      this.outSab = null;
      this.dec = new TextDecoder();
      this._pendingMetas = [];
      this._pendingPcs = [];
      this.reqId = 0;
    }

    beginChunks() {
      this._pendingMetas = [];
      this._pendingPcs = [];
    }

    pushChunk(metaArr, pcArr) {
      this._pendingMetas.push(this._copyBuf(metaArr));
      this._pendingPcs.push(this._copyBuf(pcArr));
    }

    canSync() {
      return (
        typeof SharedArrayBuffer !== "undefined" &&
        typeof Atomics !== "undefined" &&
        typeof Atomics.wait === "function" &&
        typeof Worker !== "undefined" &&
        typeof URL !== "undefined" &&
        typeof URL.createObjectURL === "function" &&
        typeof self !== "undefined" &&
        typeof self.document === "undefined"
      );
    }

    _ensureWorker() {
      if (this.worker) return;
      if (!this.canSync()) {
        throw new Error(
          "Sync WebGPU requires crossOriginIsolated Worker context (SharedArrayBuffer + Atomics.wait)"
        );
      }
      this.ctrlSab = new SharedArrayBuffer(64);
      this.metaSab = new SharedArrayBuffer(65536);
      this.outSab = new SharedArrayBuffer(4096);
      const g = typeof globalThis !== "undefined" ? globalThis : self;
      const preWorker = g.__tvbSyncWebGpuWorker || (typeof self !== "undefined" ? self.__tvbSyncWebGpuWorker : null);
      if (preWorker) {
        this.worker = preWorker;
      } else {
        const blob = new Blob([WORKER_SRC], { type: "application/javascript" });
        const url = URL.createObjectURL(blob);
        try {
          this.worker = new Worker(url);
        } finally {
          if (typeof URL.revokeObjectURL === "function") {
            URL.revokeObjectURL(url);
          }
        }
      }
      this.worker.onerror = (ev) => {
        const ctrl = new Int32Array(this.ctrlSab);
        const meta = new Uint8Array(this.metaSab);
        const bytes = new TextEncoder().encode(
          JSON.stringify({
            error: "WebGPU worker error: " + (ev && ev.message ? ev.message : String(ev)),
          })
        );
        const n = Math.min(bytes.length, meta.length);
        meta.set(bytes.subarray(0, n), 0);
        Atomics.store(ctrl, 1, n);
        Atomics.store(ctrl, 0, -1);
        Atomics.notify(ctrl, 0, 1);
      };
    }

    _rpc(msg, transfers, timeoutMs = 300000) {
      this._ensureWorker();
      const reqId = (this.reqId + 1) | 0;
      this.reqId = reqId;
      const ctrl = new Int32Array(this.ctrlSab);
      Atomics.store(ctrl, 2, reqId);
      Atomics.store(ctrl, 0, 0);
      Atomics.store(ctrl, 1, 0);
      msg.ctrlSab = this.ctrlSab;
      msg.metaSab = this.metaSab;
      msg.reqId = reqId;
      this.worker.postMessage(msg, transfers || []);
      const res = Atomics.wait(ctrl, 0, 0, timeoutMs);
      if (res === "timed-out") {
        Atomics.store(ctrl, 2, 0);
        try {
          if (this.worker && typeof this.worker.terminate === "function") {
            this.worker.terminate();
          }
        } catch (_e) {}
        this.worker = null;
        this.ready = false;
        this.cachedInfo = null;
        throw new Error("Sync WebGPU worker timed out after " + timeoutMs + " ms");
      }
      const status = Atomics.load(ctrl, 0);
      const n = Atomics.load(ctrl, 1);
      const copy = new Uint8Array(n);
      copy.set(new Uint8Array(this.metaSab, 0, n));
      const payload = n > 0 ? JSON.parse(this.dec.decode(copy)) : {};
      if (status !== 1) {
        throw new Error(payload.error || "Sync WebGPU worker call failed");
      }
      return payload;
    }

    _copyBuf(arr) {
      if (!arr || arr.byteLength === 0) {
        return new ArrayBuffer(0);
      }
      if ((arr.byteOffset & 3) === 0 && (arr.byteLength & 3) === 0) {
        const view = new Uint32Array(arr.buffer, arr.byteOffset, arr.byteLength >>> 2);
        const out = new Uint32Array(view.length);
        out.set(view);
        return out.buffer;
      }
      const outBytes = new Uint8Array((arr.byteLength + 3) & ~3);
      outBytes.set(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
      return outBytes.buffer;
    }

    _writeFromSab(dstArr, sabWordOffset, wordCount) {
      if (!(wordCount > 0 && dstArr)) return;
      if ((dstArr.byteOffset & 3) === 0 && (dstArr.byteLength & 3) === 0) {
        const dstU32 = new Uint32Array(dstArr.buffer, dstArr.byteOffset, dstArr.byteLength >>> 2);
        dstU32.set(new Uint32Array(this.outSab, sabWordOffset * 4, wordCount));
      } else {
        const nBytes = Math.min(dstArr.byteLength, wordCount * 4);
        new Uint8Array(dstArr.buffer, dstArr.byteOffset, nBytes).set(
          new Uint8Array(this.outSab, sabWordOffset * 4, nBytes)
        );
      }
    }

    ensureReadySync() {
      if (this.ready && this.cachedInfo) return this.cachedInfo;
      const info = this._rpc({ op: "init" });
      this.ready = Boolean(info && info.available);
      this.cachedInfo = info;
      return info;
    }

    clearCacheSync() {
      this.ready = false;
      this.cachedInfo = null;
      if (this.worker) {
        this._rpc({ op: "clearCache" });
      }
    }

    runTapeSync(
      opName,
      program,
      shaderPids,
      shaderCodes,
      forceReplaceShaders,
      staticArr,
      simInitArr,
      mfInitArr,
      uboArr,
      simTotal,
      mfTotal,
      outTotal,
      flagsTotal,
      maxPcSlots,
      metaStride,
      pcWordsPerCmd,
      syncPerChunk,
      needMfReadback,
      outDstArr,
      flagsDstArr,
      mfDstArr
    ) {
      const needWords = outTotal + flagsTotal + (needMfReadback ? mfTotal : 0);
      const needBytes = Math.max(4096, needWords * 4);
      if (!this.outSab || this.outSab.byteLength < needBytes) {
        this.outSab = new SharedArrayBuffer(Math.max(needBytes, Math.ceil(needBytes * 1.25)));
      }
      const staticBuf = this._copyBuf(staticArr);
      const simInitBuf = this._copyBuf(simInitArr);
      const mfInitBuf = this._copyBuf(mfInitArr);
      const uboBuf = this._copyBuf(uboArr);
      const chunkMetas = this._pendingMetas;
      const chunkPcs = this._pendingPcs;
      this._pendingMetas = [];
      this._pendingPcs = [];
      const transfers = [
        staticBuf,
        simInitBuf,
        mfInitBuf,
        uboBuf,
        ...chunkMetas,
        ...chunkPcs,
      ];
      this._rpc(
        {
          op: opName || "runBatch",
          program: program || "sweep",
          shaderPids: shaderPids ? Array.from(shaderPids) : [],
          shaderCodes: shaderCodes ? Array.from(shaderCodes) : [],
          forceReplaceShaders: Boolean(forceReplaceShaders),
          staticBuf,
          simInitBuf,
          mfInitBuf,
          uboBuf,
          simTotal,
          mfTotal,
          outTotal,
          flagsTotal,
          maxPcSlots,
          metaStride,
          pcWordsPerCmd,
          syncPerChunk: Boolean(syncPerChunk),
          needMfReadback: Boolean(needMfReadback),
          chunkMetas,
          chunkPcs,
          outSab: this.outSab,
        },
        transfers
      );
      this._writeFromSab(outDstArr, 0, outTotal);
      this._writeFromSab(flagsDstArr, outTotal, flagsTotal);
      if (needMfReadback) {
        this._writeFromSab(mfDstArr, outTotal + flagsTotal, mfTotal);
      }
    }
  }
  globalThis.__tvbSyncWebGpuBridge = new TvbSyncWebGpuBridge();
}
return globalThis.__tvbSyncWebGpuBridge;
"""


def render_sync_worker_js() -> str:
    """Render standalone JS for pre-spawning the sync WebGPU helper worker at boot."""
    return _SYNC_WORKER_BODY_JS.replace("__RUNNER_JS_JSON__", json.dumps(_RUNNER_JS))


def _load_manifest(shader_dir: Optional[Path] = None) -> Dict[str, str]:
    root = Path(shader_dir).resolve() if shader_dir is not None else _SHADER_DIR.resolve()
    cached = _MANIFEST_CACHE.get(root)
    if cached is not None:
        return cached
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"WGSL shader manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid WGSL manifest format in {manifest_path}")
    manifest = {str(k): str(v) for k, v in data.items()}
    _MANIFEST_CACHE[root] = manifest
    return manifest


def _resolve_wgsl_includes(
    src_path: Path,
    shader_root: Path,
    seen: Optional[set[Path]] = None,
    active: Optional[set[Path]] = None,
) -> str:
    """Recursively expand ``// @include "..."`` once per dependency in topological order."""
    if seen is None:
        seen = set()
    if active is None:
        active = set()

    resolved = src_path.resolve()
    if resolved in active:
        raise RuntimeError(f"Cyclic WGSL @include detected at {src_path}")
    if resolved in seen:
        return ""

    active.add(resolved)
    chunks: List[str] = []
    body_lines: List[str] = []
    raw_text = src_path.read_text(encoding="utf-8")
    for line in raw_text.splitlines():
        m = _INCLUDE_RE.match(line)
        if m:
            inc_rel = m.group(1)
            inc_path = shader_root / inc_rel
            if not inc_path.is_file():
                alt = src_path.parent / inc_rel
                if alt.is_file():
                    inc_path = alt
                else:
                    raise FileNotFoundError(
                        f"Missing WGSL @include target {inc_rel!r} referenced from {src_path}"
                    )
            inc_text = _resolve_wgsl_includes(inc_path, shader_root, seen, active)
            if inc_text:
                chunks.append(inc_text)
        else:
            body_lines.append(line)

    active.remove(resolved)
    seen.add(resolved)

    try:
        rel_label = resolved.relative_to(shader_root.resolve()).as_posix()
    except ValueError:
        rel_label = src_path.name
    body = "\n".join(body_lines).rstrip()
    if body:
        chunks.append(f"// --- {rel_label} ---\n{body}\n")
    return "\n".join(chunks)


def resolve_wgsl_source(
    pid_or_path: Union[int, str, Path],
    shader_dir: Optional[Path] = None,
) -> str:
    """Resolve a sweep pipeline ID (0..51) or modular WGSL path into self-contained WGSL."""
    if isinstance(pid_or_path, bool):
        raise TypeError("pid_or_path must be an int pipeline id or path, not bool")

    root = Path(shader_dir).resolve() if shader_dir is not None else _SHADER_DIR.resolve()
    is_pid = False
    pid_val = -1
    if isinstance(pid_or_path, (int, np.integer)):
        is_pid = True
        pid_val = int(pid_or_path)
    elif isinstance(pid_or_path, str):
        stripped = pid_or_path.strip()
        if stripped.isdigit():
            is_pid = True
            pid_val = int(stripped)

    if is_pid:
        manifest = _load_manifest(root)
        key = str(pid_val)
        if key not in manifest:
            raise ValueError(f"Unknown sweep WGSL pipeline id {pid_val!r}")
        cache_key = (root, f"pid:{pid_val}")
        if cache_key in _WGSL_CACHE:
            return _WGSL_CACHE[cache_key]
        entry_path = root / manifest[key]
        if not entry_path.is_file():
            raise FileNotFoundError(
                f"Missing WGSL shader file for pid {pid_val}: {entry_path}"
            )
        resolved = _resolve_wgsl_includes(entry_path, root)
        _WGSL_CACHE[cache_key] = resolved
        return resolved

    p = Path(pid_or_path)
    cand = p if p.is_absolute() else (root / p)
    if not cand.is_file() and not p.is_absolute() and p.is_file():
        cand = p
    if not cand.is_file():
        raise FileNotFoundError(f"WGSL shader file not found: {pid_or_path!r}")
    cache_key = (root, f"path:{cand.resolve().as_posix()}")
    if cache_key in _WGSL_CACHE:
        return _WGSL_CACHE[cache_key]
    resolved = _resolve_wgsl_includes(cand, root)
    _WGSL_CACHE[cache_key] = resolved
    return resolved


def resolve_dl_wgsl_source(
    dl_pid: int,
    shader_dir: Optional[Path] = None,
) -> str:
    """Resolve a DL pipeline ID (0..19) into self-contained WGSL source."""
    if isinstance(dl_pid, bool) or not isinstance(dl_pid, (int, np.integer)):
        raise TypeError("dl_pid must be an integer pipeline id in [0, 19]")
    pid_val = int(dl_pid)
    if pid_val < 0 or pid_val >= _NUM_DL_PIPELINES:
        raise ValueError(f"Unknown DL WGSL pipeline id {pid_val!r}")

    root = Path(shader_dir).resolve() if shader_dir is not None else _SHADER_DIR.resolve()
    cache_key = (root, f"dl_pid:{pid_val}")
    if cache_key in _WGSL_CACHE:
        return _WGSL_CACHE[cache_key]

    manifest = _load_manifest(root)
    key = f"dl_{pid_val}"
    if key not in manifest:
        raise ValueError(f"Missing manifest entry {key!r} for DL WGSL pipeline id {pid_val}")
    entry_path = root / manifest[key]
    if not entry_path.is_file():
        raise FileNotFoundError(
            f"Missing DL WGSL shader file for pid {pid_val}: {entry_path}"
        )
    resolved = _resolve_wgsl_includes(entry_path, root)
    _WGSL_CACHE[cache_key] = resolved
    return resolved


def _js_global(pyjs: Any) -> Any:
    return getattr(pyjs.js, "globalThis", pyjs.js)


def _get_sync_bridge() -> Tuple[Any, Any]:
    import pyjs

    g = _js_global(pyjs)
    has_bridge = False
    try:
        has_bridge = bool(pyjs.to_py(pyjs.js.Reflect.has(g, "__tvbSyncWebGpuBridge")))
    except Exception:
        has_bridge = getattr(g, "__tvbSyncWebGpuBridge", None) is not None

    if has_bridge:
        bridge = getattr(g, "__tvbSyncWebGpuBridge", None)
        if bridge is not None:
            return bridge, pyjs

    src = _SYNC_BRIDGE_JS.replace("__WORKER_SRC_JSON__", json.dumps(render_sync_worker_js()))
    fn_ctor = getattr(pyjs.js, "Function", None)
    if fn_ctor is not None:
        bridge = fn_ctor(src)()
    else:
        bridge = pyjs.js.eval(f"(function(){{\n{src}\n}})()")
    return bridge, pyjs


def _has_navigator_gpu(pyjs: Any) -> bool:
    g = _js_global(pyjs)
    if not bool(pyjs.to_py(pyjs.js.Reflect.has(g, "navigator"))):
        return False
    nav = g.navigator
    if nav is None:
        return False
    return bool(pyjs.to_py(pyjs.js.Reflect.has(nav, "gpu")))


def clear_cache() -> None:
    """Clear resolved WGSL sources, probe results, and cached GPU pipelines."""
    global _PROBE_CACHE
    _MANIFEST_CACHE.clear()
    _WGSL_CACHE.clear()
    _PROBE_CACHE = None
    _COMPILED_SWEEP_PIDS.clear()
    _COMPILED_DL_HASHES.clear()

    if sys.platform == "emscripten":
        try:
            import pyjs

            g = _js_global(pyjs)
            if bool(pyjs.to_py(pyjs.js.Reflect.has(g, "__tvbSyncWebGpuBridge"))):
                bridge = g.__tvbSyncWebGpuBridge
                if bridge is not None:
                    bridge.clearCacheSync()
        except Exception:
            pass


def probe_status() -> Dict[str, Any]:
    """Return cached WebGPU probe result ``{'devices': [...], 'diagnostic': str}``."""
    global _PROBE_CACHE
    if _PROBE_CACHE is not None:
        return _PROBE_CACHE

    if sys.platform != "emscripten":
        _PROBE_CACHE = {
            "devices": [],
            "diagnostic": "WebGPU is only available inside an Emscripten browser runtime",
        }
        return _PROBE_CACHE

    try:
        bridge, pyjs = _get_sync_bridge()
    except Exception as exc:
        _PROBE_CACHE = {"devices": [], "diagnostic": str(exc)}
        return _PROBE_CACHE

    if not bool(pyjs.to_py(bridge.canSync())):
        _PROBE_CACHE = {
            "devices": [],
            "diagnostic": "Sync WebGPU requires crossOriginIsolated Worker (SharedArrayBuffer + Atomics.wait)",
        }
        return _PROBE_CACHE

    if not _has_navigator_gpu(pyjs):
        _PROBE_CACHE = {"devices": [], "diagnostic": "navigator.gpu missing"}
        return _PROBE_CACHE

    try:
        info = pyjs.to_py(bridge.ensureReadySync())
    except Exception as exc:
        _PROBE_CACHE = {"devices": [], "diagnostic": str(exc)}
        return _PROBE_CACHE

    if not isinstance(info, dict) or not info.get("available"):
        reason = info.get("reason", "WebGPU device unavailable") if isinstance(info, dict) else "WebGPU unavailable"
        _PROBE_CACHE = {"devices": [], "diagnostic": str(reason)}
        return _PROBE_CACHE

    adapter = info.get("adapter") or {}
    limits = info.get("limits") or {}
    max_bind = int(limits.get("maxStorageBufferBindingSize") or 0)
    max_buf = int(limits.get("maxBufferSize") or 0)
    max_wg_x = int(limits.get("maxComputeWorkgroupsPerDimension") or 65535)
    is_sw = bool(adapter.get("isSoftwareRasterizer", False))
    name = str(adapter.get("name") or "WebGPU Adapter")
    diag = "fallback software adapter" if is_sw else ""

    dev = {
        "ordinal": 0,
        "name": name,
        "max_storage_buffer_binding_size": max_bind,
        "max_buffer_size": max_buf,
        "max_workgroup_count_x": max_wg_x,
        "is_software_rasterizer": is_sw,
        "diagnostic": diag,
    }
    _PROBE_CACHE = {"devices": [dev], "diagnostic": diag}
    return _PROBE_CACHE


def probe_devices() -> List[Dict[str, Any]]:
    """Return available synchronous browser WebGPU devices (empty list outside browser)."""
    return list(probe_status()["devices"])


def _as_u32_1d(buf: Any, name: str) -> np.ndarray:
    """Validate and view a buffer-like object as a contiguous 1-D uint32 ndarray."""
    if buf is None:
        return np.empty(0, dtype=np.uint32)
    if isinstance(buf, np.ndarray):
        if buf.size == 0:
            return np.empty(0, dtype=np.uint32)
        arr = buf if (buf.dtype == np.uint32 and buf.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(buf)
        if arr.nbytes % 4 != 0:
            raise ValueError(f"{name}: byte size {arr.nbytes} must be a multiple of 4")
        return arr.reshape(-1) if arr.dtype == np.uint32 else np.frombuffer(arr.data, dtype=np.uint32)
    mv = memoryview(buf)
    if mv.nbytes == 0:
        return np.empty(0, dtype=np.uint32)
    if mv.nbytes % 4 != 0:
        raise ValueError(f"{name}: byte size {mv.nbytes} must be a multiple of 4")
    if mv.c_contiguous:
        return np.frombuffer(mv, dtype=np.uint32)
    return np.frombuffer(mv.tobytes(), dtype=np.uint32)


def _buf_to_js_or_null(pyjs: Any, arr: np.ndarray) -> Any:
    if arr.size == 0:
        return None
    return pyjs.buffer_to_js_typed_array(arr, view=True)


def _validate_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < 0:
        raise ValueError(f"{name} must be >= 0, got {iv}")
    return iv


def validate_sweep_batch_payload(
    *,
    ubo_bytes: Any,
    static_words: Any,
    sim_init_words: Any,
    mf_init_words: Any,
    sim_total_words: int,
    mf_total_words: int,
    out_total_words: int,
    flags_total_words: int,
    b_stride: int,
    used_pids_mask: int,
    need_hybrid_host_mf_readback: bool,
    chunks: Sequence[Union[Tuple[Any, Any], Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Validate and normalize a sweep batch payload (pure Python, testable natively)."""
    ubo_u32 = _as_u32_1d(ubo_bytes, "ubo_bytes")
    if ubo_u32.nbytes != _UBO_BYTES:
        raise ValueError(f"ubo_bytes must be {_UBO_BYTES} bytes, got {ubo_u32.nbytes}")

    static_u32 = _as_u32_1d(static_words, "static_words")
    sim_init_u32 = _as_u32_1d(sim_init_words, "sim_init_words")
    mf_init_u32 = _as_u32_1d(mf_init_words, "mf_init_words")

    sim_total = _validate_nonneg_int(sim_total_words, "sim_total_words")
    mf_total = _validate_nonneg_int(mf_total_words, "mf_total_words")
    out_total = _validate_nonneg_int(out_total_words, "out_total_words")
    flags_total = _validate_nonneg_int(flags_total_words, "flags_total_words")
    stride_b = _validate_nonneg_int(b_stride, "b_stride")
    pids_mask = _validate_nonneg_int(used_pids_mask, "used_pids_mask")

    if sim_total < sim_init_u32.size:
        raise ValueError(
            f"sim_total_words ({sim_total}) < sim_init_words length ({sim_init_u32.size})"
        )
    if mf_total < mf_init_u32.size:
        raise ValueError(
            f"mf_total_words ({mf_total}) < mf_init_words length ({mf_init_u32.size})"
        )

    norm_chunks: List[Tuple[np.ndarray, np.ndarray]] = []
    max_pc_slots = 1
    inferred_pids_mask = 0
    for idx, ch in enumerate(chunks):
        if isinstance(ch, Mapping):
            raw_meta = ch["cmd_meta"]
            raw_pc = ch["pc_words"]
        else:
            raw_meta, raw_pc = ch
        meta_u32 = _as_u32_1d(raw_meta, f"chunks[{idx}].cmd_meta")
        pc_u32 = _as_u32_1d(raw_pc, f"chunks[{idx}].pc_words")
        if meta_u32.size % _SWEEP_META_STRIDE != 0:
            raise ValueError(
                f"chunks[{idx}].cmd_meta length ({meta_u32.size}) must be divisible by {_SWEEP_META_STRIDE}"
            )
        n_cmds = meta_u32.size // _SWEEP_META_STRIDE
        if pc_u32.size != n_cmds * _PC_COMPACT_WORDS:
            raise ValueError(
                f"chunks[{idx}].pc_words length ({pc_u32.size}) != n_cmds * {_PC_COMPACT_WORDS} ({n_cmds * _PC_COMPACT_WORDS})"
            )
        if n_cmds > 0:
            pids = meta_u32[0::_SWEEP_META_STRIDE]
            bad = pids[pids >= _NUM_SWEEP_PIPELINES]
            if bad.size > 0:
                raise ValueError(
                    f"chunks[{idx}].cmd_meta contains out-of-range pid {int(bad[0])}"
                )
            for p in np.unique(pids):
                inferred_pids_mask |= 1 << int(p)
            slots = meta_u32[2::_SWEEP_META_STRIDE]
            max_slot = int(np.max(slots)) + 1
            if max_slot > max_pc_slots:
                max_pc_slots = max_slot
        norm_chunks.append((meta_u32, pc_u32))

    eff_mask = pids_mask | inferred_pids_mask
    required_pids = [pid for pid in range(_NUM_SWEEP_PIPELINES) if (eff_mask >> pid) & 1]

    return {
        "ubo_u32": ubo_u32,
        "static_u32": static_u32,
        "sim_init_u32": sim_init_u32,
        "mf_init_u32": mf_init_u32,
        "sim_total_words": sim_total,
        "mf_total_words": mf_total,
        "out_total_words": out_total,
        "flags_total_words": flags_total,
        "b_stride": stride_b,
        "need_hybrid_host_mf_readback": bool(need_hybrid_host_mf_readback),
        "chunks": norm_chunks,
        "max_pc_slots": max_pc_slots,
        "required_pids": required_pids,
    }


def run_sweep_batch(
    *,
    ubo_bytes: Any,
    static_words: Any,
    sim_init_words: Any,
    mf_init_words: Any,
    sim_total_words: int,
    mf_total_words: int,
    out_total_words: int,
    flags_total_words: int,
    b_stride: int,
    used_pids_mask: int,
    need_hybrid_host_mf_readback: bool,
    chunks: Sequence[Union[Tuple[Any, Any], Mapping[str, Any]]],
    sync_per_chunk: bool = True,
) -> Dict[str, Optional[np.ndarray]]:
    """Execute one prepared sweep batch synchronously on browser WebGPU."""
    norm = validate_sweep_batch_payload(
        ubo_bytes=ubo_bytes,
        static_words=static_words,
        sim_init_words=sim_init_words,
        mf_init_words=mf_init_words,
        sim_total_words=sim_total_words,
        mf_total_words=mf_total_words,
        out_total_words=out_total_words,
        flags_total_words=flags_total_words,
        b_stride=b_stride,
        used_pids_mask=used_pids_mask,
        need_hybrid_host_mf_readback=need_hybrid_host_mf_readback,
        chunks=chunks,
    )

    out_n = norm["out_total_words"]
    flags_n = norm["flags_total_words"]
    mf_n = norm["mf_total_words"]
    need_mf = norm["need_hybrid_host_mf_readback"]

    if not norm["chunks"]:
        return {
            "out_words": np.zeros(out_n, dtype=np.uint32),
            "flags_words": np.zeros(flags_n, dtype=np.uint32),
            "mf_words": np.zeros(mf_n, dtype=np.uint32) if need_mf else None,
        }

    if sys.platform != "emscripten":
        raise RuntimeError(
            "WebGPU sweep backend is only available inside an Emscripten browser runtime"
        )

    bridge, pyjs = _get_sync_bridge()
    info = pyjs.to_py(bridge.ensureReadySync())
    if not isinstance(info, dict) or not info.get("available"):
        raise RuntimeError("WebGPU device unavailable for sweep execution")

    missing_pids: List[str] = []
    missing_codes: List[str] = []
    new_pids: List[int] = []
    for pid in norm["required_pids"]:
        if pid not in _COMPILED_SWEEP_PIDS:
            missing_pids.append(str(pid))
            missing_codes.append(resolve_wgsl_source(pid))
            new_pids.append(pid)

    out_words = np.empty(out_n, dtype=np.uint32)
    flags_words = np.empty(flags_n, dtype=np.uint32)
    mf_words = np.empty(mf_n, dtype=np.uint32) if need_mf else None

    bridge.beginChunks()
    for meta_u32, pc_u32 in norm["chunks"]:
        bridge.pushChunk(
            _buf_to_js_or_null(pyjs, meta_u32),
            _buf_to_js_or_null(pyjs, pc_u32),
        )

    bridge.runTapeSync(
        "runBatch",
        "sweep",
        pyjs.to_js(missing_pids) if missing_pids else None,
        pyjs.to_js(missing_codes) if missing_codes else None,
        False,
        _buf_to_js_or_null(pyjs, norm["static_u32"]),
        _buf_to_js_or_null(pyjs, norm["sim_init_u32"]),
        _buf_to_js_or_null(pyjs, norm["mf_init_u32"]),
        _buf_to_js_or_null(pyjs, norm["ubo_u32"]),
        norm["sim_total_words"],
        mf_n,
        out_n,
        flags_n,
        norm["max_pc_slots"],
        _SWEEP_META_STRIDE,
        _PC_COMPACT_WORDS,
        bool(sync_per_chunk),
        need_mf,
        _buf_to_js_or_null(pyjs, out_words),
        _buf_to_js_or_null(pyjs, flags_words),
        _buf_to_js_or_null(pyjs, mf_words) if mf_words is not None else None,
    )
    _COMPILED_SWEEP_PIDS.update(new_pids)

    return {
        "out_words": out_words,
        "flags_words": flags_words,
        "mf_words": mf_words,
    }


def run_dl_tape_batch(
    *,
    shaders: Optional[Union[Sequence[str], Mapping[Union[int, str], str]]] = None,
    static_words: Any,
    sim_init_words: Any,
    mf_init_words: Any = None,
    ubo_bytes: Any = None,
    sim_total_words: int,
    mf_total_words: int,
    out_total_words: int,
    flags_total_words: int = 1,
    chunks: Sequence[Union[Tuple[Any, Any], Mapping[str, Any]]],
    meta_stride: int = 4,
    pc_words_per_cmd: int = _PC_COMPACT_WORDS,
    need_mf_readback: bool = False,
    sync_per_chunk: bool = False,
) -> Dict[str, Optional[np.ndarray]]:
    """Synchronous ``dl_tape`` RPC entrypoint for WebGPU DL training/AD tapes."""
    if meta_stride not in (3, 4):
        raise ValueError(f"meta_stride must be 3 or 4, got {meta_stride}")
    if pc_words_per_cmd not in (_PC_COMPACT_WORDS, _PC_STRIDE_WORDS):
        raise ValueError(
            f"pc_words_per_cmd must be {_PC_COMPACT_WORDS} or {_PC_STRIDE_WORDS}, got {pc_words_per_cmd}"
        )

    static_u32 = _as_u32_1d(static_words, "static_words")
    sim_init_u32 = _as_u32_1d(sim_init_words, "sim_init_words")
    mf_init_u32 = _as_u32_1d(mf_init_words, "mf_init_words")
    if ubo_bytes is None:
        ubo_u32 = np.zeros(_UBO_BYTES // 4, dtype=np.uint32)
    else:
        ubo_u32 = _as_u32_1d(ubo_bytes, "ubo_bytes")
        if ubo_u32.nbytes != _UBO_BYTES:
            raise ValueError(f"ubo_bytes must be {_UBO_BYTES} bytes, got {ubo_u32.nbytes}")

    sim_total = _validate_nonneg_int(sim_total_words, "sim_total_words")
    mf_total = _validate_nonneg_int(mf_total_words, "mf_total_words")
    out_total = _validate_nonneg_int(out_total_words, "out_total_words")
    flags_total = _validate_nonneg_int(flags_total_words, "flags_total_words")

    norm_chunks: List[Tuple[np.ndarray, np.ndarray]] = []
    max_pc_slots = 1
    used_pids: set[int] = set()
    for idx, ch in enumerate(chunks):
        if isinstance(ch, Mapping):
            raw_meta = ch["cmd_meta"]
            raw_pc = ch["pc_words"]
        else:
            raw_meta, raw_pc = ch
        meta_u32 = _as_u32_1d(raw_meta, f"chunks[{idx}].cmd_meta")
        pc_u32 = _as_u32_1d(raw_pc, f"chunks[{idx}].pc_words")
        if meta_u32.size % meta_stride != 0:
            raise ValueError(
                f"chunks[{idx}].cmd_meta length ({meta_u32.size}) must be divisible by {meta_stride}"
            )
        n_cmds = meta_u32.size // meta_stride
        if pc_u32.size != n_cmds * pc_words_per_cmd:
            raise ValueError(
                f"chunks[{idx}].pc_words length ({pc_u32.size}) != n_cmds * {pc_words_per_cmd}"
            )
        if n_cmds > 0:
            pids_col = meta_u32[0::meta_stride]
            bad = pids_col[pids_col >= _NUM_DL_PIPELINES]
            if bad.size > 0:
                raise ValueError(
                    f"chunks[{idx}].cmd_meta contains unknown DL pid {int(bad[0])}"
                )
            used_pids.update(int(p) for p in np.unique(pids_col))
            if meta_stride == 4:
                max_slot = int(np.max(meta_u32[2::4])) + 1
            else:
                max_slot = int(np.max(meta_u32[2::3]) // 256) + 1
            if max_slot > max_pc_slots:
                max_pc_slots = max_slot
        norm_chunks.append((meta_u32, pc_u32))

    shader_map: Dict[int, str]
    if shaders is None:
        shader_map = {pid: resolve_dl_wgsl_source(pid) for pid in sorted(used_pids)}
    elif isinstance(shaders, Mapping):
        shader_map = {int(k): str(v) for k, v in shaders.items()}
    else:
        shader_map = {idx: str(src) for idx, src in enumerate(shaders)}
    missing_used = [pid for pid in sorted(used_pids) if pid not in shader_map]
    if missing_used:
        raise ValueError(f"Missing DL shader source for pids: {missing_used}")

    need_mf = bool(need_mf_readback)
    if not norm_chunks:
        return {
            "out_words": np.zeros(out_total, dtype=np.uint32),
            "flags_words": np.zeros(flags_total, dtype=np.uint32),
            "mf_words": np.zeros(mf_total, dtype=np.uint32) if need_mf else None,
        }

    if sys.platform != "emscripten":
        raise RuntimeError(
            "WebGPU dl_tape backend is only available inside an Emscripten browser runtime"
        )

    bridge, pyjs = _get_sync_bridge()
    info = pyjs.to_py(bridge.ensureReadySync())
    if not isinstance(info, dict) or not info.get("available"):
        raise RuntimeError("WebGPU device unavailable for dl_tape execution")

    missing_pids: List[str] = []
    missing_codes: List[str] = []
    new_hashes: Dict[int, str] = {}
    for pid, code in shader_map.items():
        digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
        if _COMPILED_DL_HASHES.get(pid) != digest:
            missing_pids.append(str(pid))
            missing_codes.append(code)
            new_hashes[pid] = digest

    out_words = np.empty(out_total, dtype=np.uint32)
    flags_words = np.empty(flags_total, dtype=np.uint32)
    mf_words = np.empty(mf_total, dtype=np.uint32) if need_mf else None

    bridge.beginChunks()
    for meta_u32, pc_u32 in norm_chunks:
        bridge.pushChunk(
            _buf_to_js_or_null(pyjs, meta_u32),
            _buf_to_js_or_null(pyjs, pc_u32),
        )

    bridge.runTapeSync(
        "dl_tape",
        "dl",
        pyjs.to_js(missing_pids) if missing_pids else None,
        pyjs.to_js(missing_codes) if missing_codes else None,
        bool(new_hashes),
        _buf_to_js_or_null(pyjs, static_u32),
        _buf_to_js_or_null(pyjs, sim_init_u32),
        _buf_to_js_or_null(pyjs, mf_init_u32),
        _buf_to_js_or_null(pyjs, ubo_u32),
        sim_total,
        mf_total,
        out_total,
        flags_total,
        max_pc_slots,
        meta_stride,
        pc_words_per_cmd,
        bool(sync_per_chunk),
        need_mf,
        _buf_to_js_or_null(pyjs, out_words),
        _buf_to_js_or_null(pyjs, flags_words),
        _buf_to_js_or_null(pyjs, mf_words) if mf_words is not None else None,
    )
    _COMPILED_DL_HASHES.update(new_hashes)

    return {
        "out_words": out_words,
        "flags_words": flags_words,
        "mf_words": mf_words,
    }


__all__ = [
    "clear_cache",
    "probe_devices",
    "probe_status",
    "render_sync_worker_js",
    "resolve_dl_wgsl_source",
    "resolve_wgsl_source",
    "run_dl_tape_batch",
    "run_sweep_batch",
    "validate_sweep_batch_payload",
]
