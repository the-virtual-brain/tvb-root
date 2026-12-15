#!/usr/bin/env node
"use strict";

const fs = require("fs");

const wasmPath = process.argv[2];
if (!wasmPath) {
  throw new Error("Usage: node verify_wasm_side_module.js <path-to-side-module.wasm>");
}

const bytes = fs.readFileSync(wasmPath);
if (!WebAssembly.validate(bytes)) {
  throw new Error("Invalid WebAssembly side-module binary");
}

const mod = new WebAssembly.Module(bytes);
const dylink = WebAssembly.Module.customSections(mod, "dylink.0");
if (dylink.length !== 1) {
  throw new Error("Expected dylink.0 side-module custom section, got " + dylink.length);
}

const exps = WebAssembly.Module.exports(mod).map((e) => e.name);
if (!exps.includes("tvb_wasm_side_smoke")) {
  throw new Error("Missing exported tvb_wasm_side_smoke symbol: " + exps.join(", "));
}

console.log(
  "WASM32 side-module (-sSIDE_MODULE=2 -msimd128) validated OK, bytes=" +
    bytes.length +
    ", exports=" +
    exps.length
);
