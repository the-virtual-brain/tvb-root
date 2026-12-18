// Shared 7-binding ABI and math helpers for TVB DL tape shaders
// (Vulkan 1.1, Metal 2.3, WebGPU).

struct PushConstants {
  v0: vec4<u32>,
  v1: vec4<u32>,
  v2: vec4<u32>,
  v3: vec4<u32>, // v3.x = total logical threads
};

@group(0) @binding(0) var<storage, read> static_words: array<u32>;
@group(0) @binding(1) var<storage, read_write> sim_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> mf_words: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_words: array<u32>;
@group(0) @binding(4) var<storage, read_write> flags_words: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> ubo: array<vec4<u32>, 8>;
@group(0) @binding(6) var<uniform> pc: PushConstants;

fn S(i: u32) -> f32 {
  return bitcast<f32>(sim_words[i]);
}

fn W(i: u32, v: f32) {
  sim_words[i] = bitcast<u32>(v);
}

fn W_acc(i: u32, v: f32, acc: bool) {
  if (acc) {
    sim_words[i] = bitcast<u32>(bitcast<f32>(sim_words[i]) + v);
  } else {
    sim_words[i] = bitcast<u32>(v);
  }
}

fn F(u: u32) -> f32 {
  return bitcast<f32>(u);
}

const GELU_C: f32 = 0.7978845608028654;

fn gelu_f(x: f32) -> f32 {
  if (x != x) {
    return x;
  }
  let u = clamp(GELU_C * (x + 0.044715 * x * x * x), -15.0, 15.0);
  return 0.5 * x * (1.0 + tanh(u));
}

fn gelu_grad(x: f32) -> f32 {
  if (x != x) {
    return x;
  }
  let u = clamp(GELU_C * (x + 0.044715 * x * x * x), -15.0, 15.0);
  let t = tanh(u);
  return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * GELU_C * (1.0 + 3.0 * 0.044715 * x * x);
}

fn sig_f(x: f32) -> f32 {
  if (x != x) {
    return x;
  }
  return 1.0 / (1.0 + exp(-clamp(x, -60.0, 60.0)));
}

fn softplus_f(x: f32) -> f32 {
  if (x != x) {
    return x;
  }
  if (x > 20.0) {
    return x;
  }
  if (x < -15.0) {
    return select(0.0, exp(x), x > -80.0);
  }
  return select(x + log(1.0 + exp(-x)), log(1.0 + exp(x)), x < 0.0);
}
