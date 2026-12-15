#import camera
#import light
#import colormap
#import clipping

// field lines of ngsolve.webgui.FieldLines: open cylinders per segment, colored by the value
@group(0) @binding(90) var<storage> u_segments: array<f32>;  // pstart, pend
@group(0) @binding(91) var<storage> u_values: array<f32>;
@group(0) @binding(92) var<storage> u_phases: array<f32>;  // phase the line was traced at
struct FieldLineUniform {
  phase: f32,
  max_phase_dist: f32,
  fade_dist: f32,
  thickness: f32,
  is_complex: u32,
  pad0: u32, pad1: u32, pad2: u32,
};
@group(0) @binding(93) var<uniform> u_fieldlines: FieldLineUniform;

const N_SIDES: u32 = 8u;
const PI: f32 = 3.14159265358979;

struct FieldLineOut {
  @builtin(position) position: vec4<f32>,
  @location(0) p: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) @interpolate(flat) value: f32,
};

fn smoothFade(t: f32) -> f32 {
  return 1.0 - clamp(t * t * t * (t * (t * 6.0 - 15.0) + 10.0), 0.0, 1.0);
}

@vertex
fn vertex_main(@builtin(vertex_index) vertId: u32,
               @builtin(instance_index) seg: u32) -> FieldLineOut
{
  var out: FieldLineOut;
  var thickness = u_fieldlines.thickness;
  if (u_fieldlines.is_complex == 1u) {
    let d = abs(u_phases[seg] - u_fieldlines.phase) % (2.0 * PI);
    let dist = min(d, 2.0 * PI - d);
    if (dist > u_fieldlines.max_phase_dist + 2.0 * u_fieldlines.fade_dist) {
      out.position = vec4<f32>(0.0, 0.0, 0.0, 0.0);
      return out;
    }
    if (u_fieldlines.fade_dist > 0.0 && dist > u_fieldlines.max_phase_dist) {
      thickness *= smoothFade((dist - u_fieldlines.max_phase_dist) / u_fieldlines.fade_dist);
    }
  }
  let p0 = vec3<f32>(u_segments[6u * seg], u_segments[6u * seg + 1u], u_segments[6u * seg + 2u]);
  let p1 = vec3<f32>(u_segments[6u * seg + 3u], u_segments[6u * seg + 4u], u_segments[6u * seg + 5u]);
  let axis = normalize(p1 - p0);
  var helper = vec3<f32>(1.0, 0.0, 0.0);
  if (abs(axis.x) > 0.9) { helper = vec3<f32>(0.0, 1.0, 0.0); }
  let e1 = normalize(cross(axis, helper));
  let e2 = cross(axis, e1);

  // two triangles per side: (k, 0), (k, 1), (k+1, 0), (k+1, 0), (k, 1), (k+1, 1)
  let side = vertId / 6u;
  let corner = vertId % 6u;
  let ks = array<u32, 6>(0u, 0u, 1u, 1u, 0u, 1u);
  let top = array<u32, 6>(0u, 1u, 0u, 0u, 1u, 1u);
  let angle = 2.0 * PI * f32(side + ks[corner]) / f32(N_SIDES);
  let n = cos(angle) * e1 + sin(angle) * e2;
  var p = p0;
  if (top[corner] == 1u) { p = p1; }
  p += thickness * n;

  out.position = cameraMapPoint(p);
  out.p = p;
  out.normal = n;
  out.value = u_values[seg];
  return out;
}

@fragment
fn fragment_main(input: FieldLineOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
  checkClipping(input.p);
  var n = normalize(input.normal);
  if (!front) { n = -n; }
  return lightCalcColor(input.p, n, getColor(input.value));
}
