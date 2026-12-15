#import camera
#import clipping
#ifdef SYMMETRY
#import ngsolve/symmetry
#endif SYMMETRY
#import ngsolve/highlight

@group(0) @binding(90) var<storage> u_vertices: array<f32>;
@group(0) @binding(91) var<storage> u_color: array<f32>;
// ndc: width in NDC y units, px / pick_px: width in CSS pixels (drawn / pick pass) if > 0
struct LineWidth { ndc: f32, px: f32, pick_px: f32, pad: f32 };
@group(0) @binding(92) var<uniform> u_width: LineWidth;
@group(0) @binding(93) var<storage> u_indices: array<u32>;
#ifdef WIDTH_SCALE
// drawn width factor per index
@group(0) @binding(94) var<storage> u_width_scale: array<f32>;
#endif WIDTH_SCALE
#ifdef DEFORMATION
// per segment displacement of both end points, scaled like the mesh deformation
@group(0) @binding(95) var<storage> u_displacement: array<f32>;
@group(0) @binding(96) var<uniform> u_displacement_scale: f32;
#endif DEFORMATION

const EDGE_DEPTH_OFFSET: f32 = 2.0e-4;

struct GeoEdgeInput
{
  @invariant @builtin(position) position: vec4<f32>,
  @location(0) p: vec3<f32>,
  @location(1) @interpolate(flat) index: u32,
  @location(2) @interpolate(flat) id: u32,
};


@vertex
fn vertex_main(@builtin(vertex_index) vertId: u32,
               @builtin(instance_index) instanceId_: u32) -> GeoEdgeInput
{
#ifdef SYMMETRY
  let instanceId = symGetElementIndex(instanceId_);
#else SYMMETRY
  let instanceId = instanceId_;
#endif SYMMETRY
  var p1 = vec3f(u_vertices[instanceId * 6],
                 u_vertices[instanceId * 6 + 1],
                 u_vertices[instanceId * 6 + 2]);
  var p2 = vec3f(u_vertices[instanceId * 6 + 3],
                 u_vertices[instanceId * 6 + 4],
                 u_vertices[instanceId * 6 + 5]);
#ifdef DEFORMATION
  p1 += u_displacement_scale * vec3f(u_displacement[instanceId * 6],
                                     u_displacement[instanceId * 6 + 1],
                                     u_displacement[instanceId * 6 + 2]);
  p2 += u_displacement_scale * vec3f(u_displacement[instanceId * 6 + 3],
                                     u_displacement[instanceId * 6 + 4],
                                     u_displacement[instanceId * 6 + 5]);
#endif DEFORMATION
#ifdef SYMMETRY
  p1 = symApplyPosition(p1, instanceId_);
  p2 = symApplyPosition(p2, instanceId_);
#endif SYMMETRY

  // thick lines in screen space, 
  // see https://www.iquilezles.org/www/articles/thicklines/thicklines.htm
  var tp1 = cameraMapPoint(p1);
  var tp2 = cameraMapPoint(p2);
  var p: vec3<f32>;

  var sp1 = tp1.xy/tp1.w;
  var sp2 = tp2.xy/tp2.w;
  sp1.x *= u_camera.aspect;
  sp2.x *= u_camera.aspect;
  let v = normalize(sp2 - sp1);
  let px2ndc = max(u_camera.dpr, 1.0) / f32(max(u_camera.height, 1u));
  var thickness = u_width.ndc * 0.5;
  if (u_width.px > 0.0) {
    thickness = u_width.px * px2ndc;
  }
#ifdef WIDTH_SCALE
  thickness *= u_width_scale[u_indices[instanceId]];
#endif WIDTH_SCALE
#ifdef SELECT_PIPELINE
  if (u_width.pick_px > 0.0) {
    thickness = u_width.pick_px * px2ndc;
  } else {
    thickness = 10 * thickness;
  }
#endif SELECT_PIPELINE
  var normal = vec2<f32>(-v.y, v.x) * thickness;
  normal.x = normal.x / u_camera.aspect;
  var pos : vec4<f32>;
  if(vertId == 0) {
    pos = tp1;
    p = p1;
    normal = -normal;
  }
  else if(vertId == 1) {
    pos = tp1;
    p = p1;
  }
  else if(vertId == 2) {
    pos = tp2;
    p = p2;
    normal = -normal;
  }
  else {
    p = p2;
    pos = tp2;
  }

  pos = vec4<f32>(pos.xy + normal*pos.w, pos.zw);
  pos.z -= EDGE_DEPTH_OFFSET * pos.w;

  return GeoEdgeInput(pos, p, u_indices[instanceId], instanceId);
}

@fragment
fn fragment_main(input: GeoEdgeInput) -> @location(0) vec4<f32> {
  checkClipping(input.p);
  if (u_color[input.index*4+3] == 0.0) {
    discard;
  }
  let a = u_color[input.index * 4 + 3];
  let color = vec4<f32>(u_color[input.index * 4] * a,
                   u_color[input.index * 4 + 1] * a,
                   u_color[input.index * 4 + 2] * a,
                   a);
  return applyHighlight(color, input.index, input.index);
}

#ifdef SELECT_PIPELINE
@fragment
fn fragmentQueryIndex(input: GeoEdgeInput) -> @location(0) vec4<u32> {
  checkClipping(input.p);
  if (u_color[input.index*4+3] == 0.0) {
    discard;
  }
  return vec4<u32>(@RENDER_OBJECT_ID@, bitcast<u32>(input.position.z), 1u, input.index);
}
#endif SELECT_PIPELINE
