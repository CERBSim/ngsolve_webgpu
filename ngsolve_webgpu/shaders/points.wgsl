#import camera

// flat discs of a fixed size in CSS pixels (webgui "points" objects)
@group(0) @binding(90) var<storage> u_points: array<f32>;
struct PointStyle { color: vec4<f32>, size_px: f32, pad0: f32, pad1: f32, pad2: f32 };
@group(0) @binding(91) var<uniform> u_style: PointStyle;

const POINT_DEPTH_OFFSET: f32 = 4.0e-4;

struct PointInput
{
  @builtin(position) position: vec4<f32>,
  @location(0) local: vec2<f32>,
};

@vertex
fn vertex_main(@builtin(vertex_index) vertId: u32,
               @builtin(instance_index) pointId: u32) -> PointInput
{
  let p = vec3<f32>(u_points[pointId * 3u], u_points[pointId * 3u + 1u], u_points[pointId * 3u + 2u]);
  var pos = cameraMapPoint(p);
  var local = vec2<f32>(-1.0, 1.0);
  if (vertId == 1u) { local = vec2<f32>(-1.0, -1.0); }
  else if (vertId == 2u) { local = vec2<f32>(1.0, 1.0); }
  else if (vertId == 3u) { local = vec2<f32>(1.0, -1.0); }
  // radius in NDC y: size/2 CSS px of a height of 2 NDC units
  let r = u_style.size_px * max(u_camera.dpr, 1.0) / f32(max(u_camera.height, 1u));
  pos.x += local.x * r * pos.w / u_camera.aspect;
  pos.y += local.y * r * pos.w;
  pos.z -= POINT_DEPTH_OFFSET * pos.w;
  return PointInput(pos, local);
}

@fragment
fn fragment_main(input: PointInput) -> @location(0) vec4<f32> {
  let r = length(input.local);
  let aa = max(fwidth(r), 1e-5);
  let coverage = 1.0 - smoothstep(1.0 - aa, 1.0 + aa, r);
  if (coverage <= 0.0) {
    discard;
  }
  let alpha = u_style.color.a * coverage;
  return vec4<f32>(u_style.color.rgb * alpha, alpha);
}
