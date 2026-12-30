// Function data between two frames: out = mix(slot0, slot1, w). Words equal in
// both frames (headers with bit-cast integers, masked elements) are copied as
// they are.

struct BlendParams {
  n: u32,
  stride: u32,
  pad0: u32,
  pad1: u32,
};

@group(0) @binding(0) var<storage> slot0 : array<u32>;
@group(0) @binding(1) var<storage> slot1 : array<u32>;
@group(0) @binding(2) var<storage, read_write> blended : array<u32>;
@group(0) @binding(3) var<uniform> u_weight : vec4f;
@group(0) @binding(4) var<uniform> u_params : BlendParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let w = u_weight.x;
  for (var i = gid.x; i < u_params.n; i += u_params.stride) {
    let a = slot0[i];
    let b = slot1[i];
    if (a == b) {
      blended[i] = a;
    } else {
      blended[i] = bitcast<u32>(mix(bitcast<f32>(a), bitcast<f32>(b), w));
    }
  }
}
