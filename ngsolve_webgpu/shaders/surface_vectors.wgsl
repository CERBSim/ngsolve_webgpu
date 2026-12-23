#import ngsolve/eval/trig
#import ngsolve/mesh/utils
#import ngsolve/region_visibility
#import ngsolve/arrows

@group(0) @binding(21) var<storage, read_write> count_vectors: atomic<u32>;
@group(0) @binding(31) var<uniform> u_grid: vec2f;  // spacing, offset

@compute @workgroup_size(256)
fn compute_surface_vectors(@builtin(global_invocation_id) id: vec3<u32>) {
  let n_trigs = mesh.num_trigs + mesh.num_quads;
  for (var trigId = id.x; trigId<n_trigs; trigId+=256*1024) {
    let tri = loadTriangle(trigId);
#ifdef REGION_VISIBILITY
    if (regionAlphaSurf(tri.index) == 0.0) {
      continue;
    }
#endif REGION_VISIBILITY
    var p = tri.p;

    if ((mesh.is_curved & 1u) != 0u) {
      p[0] = evalTrigVec3(&mesh_geo.data, curvatureBlock2d(trigId), vec2f(1.0, 0.0), mesh_geo.offset_curvature_2d);
      p[1] = evalTrigVec3(&mesh_geo.data, curvatureBlock2d(trigId), vec2f(0.0, 1.0), mesh_geo.offset_curvature_2d);
      p[2] = evalTrigVec3(&mesh_geo.data, curvatureBlock2d(trigId), vec2f(0.0, 0.0), mesh_geo.offset_curvature_2d);
    }

    let gridsize = 2.0 * u_grid.x;

    var dir: u32 =0;
    var dir1: u32 =0;
    var dir2: u32 =0;

    let n = cross (p[1]-p[0], p[2]-p[0]);
    let na  = abs(n);
    if (na[0] > na[1] && na[0] > na[2]) {
      dir = 0;
    }
    else if (na[1] > na[2]) {
      dir = 1;
    }
    else  {
      dir = 2;
    }
    
    dir1 = (dir+1) % 3;
    dir2 = (dir1+1) % 3;

    var p2d: array<vec2f, 3>;

    for (var k: u32 = 0; k < 3; k++)
      {
        p2d[k] = vec2f(p[k][dir1], p[k][dir2]);
      }

    var min2d = min(min(p2d[0], p2d[1]), p2d[2]);
    var max2d = max(max(p2d[0], p2d[1]), p2d[2]);

    let m = mat2x2f(
      p2d[1] - p2d[0],
      p2d[2] - p2d[0]
    );
    let mdet = determinant(m);

    let minv = 1.0/mdet * mat2x2f( m[1][1], -m[0][1], -m[1][0], m[0][0] );

    let s_start = ceil(min2d.x / gridsize) * gridsize;
    let t_start = ceil(min2d.y / gridsize) * gridsize;

    for (var s = s_start; s <= max2d.x; s += gridsize) {
        for (var t = t_start; t <= max2d.y; t += gridsize) {
              let lam = minv * (vec2f(s, t) - p2d[0]);
              
              if (lam.x >= 0 && lam.y >= 0 && lam.x+lam.y <= 1)
                {
                  var cp = p[0] + lam.x * (p[1] - p[0]) + lam.y * (p[2] - p[0]);
                  // the first corner of a flat quad half is its lam = (0, 0), otherwise (1, 0)
                  let flat_quad = tri.npElement == 4 && (mesh.is_curved & 1u) == 0u;
                  let eval_lam = select(vec2f(1.0 - lam.x - lam.y, lam.x), lam, flat_quad);
                  var normal = n;
#ifdef MESH_DEFORMATION
                  // the grid lives on the undeformed surface, the arrows move with it
                  if (u_deformation_values_2d[0] != -1.) {
                    let d = u_deformation_scale * evalTrigVec3GradComplex(&u_deformation_values_2d, trigId, eval_lam, 0u);
                    cp += d[0];
                    let origin = select(2, 0, flat_quad);
                    normal = cross(p[(origin + 1) % 3] - p[origin] + d[1], p[(origin + 2) % 3] - p[origin] + d[2]);
                  }
#endif MESH_DEFORMATION
                  cp += u_grid.y * 0.5 * gridsize * normalize(normal);
                  
                  let v_ri = evalTrigVec3ReIm(&u_function_values_2d, trigId, eval_lam, 0u);
                  let val = sqrt(dot(v_ri.re, v_ri.re) + dot(v_ri.im, v_ri.im));

#ifdef SCALE_BY_VALUE
                  let dir_re = v_ri.re;
                  let dir_im = v_ri.im;
#else SCALE_BY_VALUE
                  let dir_re = v_ri.re / max(val, 1e-10);
                  let dir_im = v_ri.im / max(val, 1e-10);
#endif SCALE_BY_VALUE
                  let index = atomicAdd(&count_vectors, 1);
                  writeArrow(index, cp, val, dir_re, dir_im);
                }
        }
    }
  }
}
