// Shared 7-binding ABI with atomic<u32> sim_words for deterministic/atomic
// float32 scatter in DL tape shaders (Vulkan 1.1, Metal 2.3, WebGPU).

struct PushConstants {
  v0: vec4<u32>,
  v1: vec4<u32>,
  v2: vec4<u32>,
  v3: vec4<u32>, // v3.x = total logical threads
};

@group(0) @binding(0) var<storage, read> static_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> sim_words: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> mf_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags_words: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> ubo: array<vec4<u32>, 8>;
@group(0) @binding(6) var<uniform> pc: PushConstants;

fn S(i: u32) -> f32 {
  return bitcast<f32>(atomicLoad(&sim_words[i]));
}

fn W(i: u32, v: f32) {
  atomicStore(&sim_words[i], bitcast<u32>(v));
}

fn W_acc(i: u32, v: f32, acc: bool) {
  if (acc) {
    atomicStore(&sim_words[i], bitcast<u32>(bitcast<f32>(atomicLoad(&sim_words[i])) + v));
  } else {
    atomicStore(&sim_words[i], bitcast<u32>(v));
  }
}

fn F(u: u32) -> f32 {
  return bitcast<f32>(u);
}

fn atomic_add_f32(idx: u32, val: f32) {
  if (val == 0.0) {
    return;
  }
  var old_u: u32 = atomicLoad(&sim_words[idx]);
  loop {
    let new_u = bitcast<u32>(bitcast<f32>(old_u) + val);
    let res = atomicCompareExchangeWeak(&sim_words[idx], old_u, new_u);
    if (res.exchanged) {
      break;
    }
    old_u = res.old_value;
  }
}
