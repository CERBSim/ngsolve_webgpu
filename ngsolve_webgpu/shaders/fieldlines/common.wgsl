// Shared by the fieldline compute and render shaders. No storage bindings here:
// state and points are read_write in the compute shader, read-only in render.

struct FieldLineUniforms {
    n_lines: u32,
    max_points: u32,
    steps: u32,
    direction: i32,
    max_length: f32,
    tol: f32,
    ds_out: f32,
    c_el: f32,
    v_scale: f32,
    eps_v: f32,
    center: u32,
    n_vt: u32,
    diag: f32,
    padding0: f32,
    padding1: f32,
    padding2: f32,
};
@group(0) @binding(70) var<uniform> u_fl: FieldLineUniforms;

// one per half-line, 64 bytes, see FieldLines.read_lines
struct FieldLineState {
    lam: vec3f,
    tet: u32,
    h: f32,
    t: f32,
    s: f32,
    s_next: f32,
    npts: u32,
    status: u32,
    stall: u32,
    padding0: u32,
    padding1: vec4u,
};

// 8 floats per point
const FL_POINT_SIZE: u32 = 8u;

const FL_RUN: u32 = 0u;
const FL_LENGTH: u32 = 1u;
const FL_POINTS: u32 = 2u;
const FL_BOUNDARY: u32 = 3u;
const FL_STAGNATION: u32 = 4u;
const FL_NAN: u32 = 5u;
const FL_UNDEFINED: u32 = 6u;
const FL_WALK_FAIL: u32 = 7u;
const FL_INVALID: u32 = 8u;
