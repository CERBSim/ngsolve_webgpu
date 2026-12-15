#import camera
#import light
#import colormap
#import clipping
#import ngsolve/fieldlines/common

@group(0) @binding(72) var<storage> fl_state: array<FieldLineState>;
@group(0) @binding(73) var<storage> fl_points: array<f32>;

struct FieldLineRenderUniforms {
    radius: f32,
    padding0: f32,
    padding1: f32,
    padding2: f32,
};
@group(0) @binding(75) var<uniform> u_flr: FieldLineRenderUniforms;

struct FieldLineVertexOut {
    @builtin(position) position: vec4f,
    @location(0) p: vec3f,
    @location(1) side: vec3f,
    @location(2) tocam: vec3f,
    @location(3) u: f32,
    @location(4) value: f32,
};

fn flPoint(line: u32, j: u32) -> vec3f {
    let i = (line * u_fl.max_points + j) * FL_POINT_SIZE;
    return vec3f(fl_points[i], fl_points[i + 1u], fl_points[i + 2u]);
}

// one triangle strip per line, two vertices per point, camera facing ribbon
@vertex fn fieldlines_vertex(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) line: u32,
) -> FieldLineVertexOut {
    var out: FieldLineVertexOut;
    let c = u_fl.center;
    let sf = fl_state[2u * line];
    let sb = fl_state[2u * line + 1u];
    var lo = c;
    var hi = c;
    if (sf.status != FL_INVALID) {
        hi = c + sf.npts;
    }
    if (sb.status != FL_INVALID) {
        lo = c - sb.npts;
    }
    if (line >= u_fl.n_lines || (sf.status == FL_INVALID && sb.status == FL_INVALID) || hi == lo) {
        out.position = vec4f(0.0, 0.0, 2.0, 1.0);
        return out;
    }
    let j = clamp(vid / 2u, lo, hi);
    let i = (line * u_fl.max_points + j) * FL_POINT_SIZE;
    let p = vec3f(fl_points[i], fl_points[i + 1u], fl_points[i + 2u]);
    let tangent = flPoint(line, min(j + 1u, hi)) - flPoint(line, max(j, lo + 1u) - 1u);

    let mv = u_camera.model_view;
    let R = transpose(mat3x3f(mv[0].xyz, mv[1].xyz, mv[2].xyz));
    let pv = (mv * vec4f(p, 1.0)).xyz;
    let tv = (mv * vec4f(tangent, 0.0)).xyz;
    var sidev = cross(tv, -pv);
    if (length(sidev) < 1e-20) {
        sidev = cross(vec3f(0.0, 0.0, 1.0), -pv);
    }
    out.side = normalize(R * sidev);
    out.tocam = normalize(R * (-pv));
    out.u = select(-1.0, 1.0, (vid & 1u) == 1u);
    out.p = p + u_flr.radius * out.u * out.side;
    out.position = cameraMapPoint(out.p);
    out.value = fl_points[i + 3u];
    return out;
}

@fragment fn fieldlines_fragment(input: FieldLineVertexOut) -> @location(0) vec4f {
    checkClipping(input.p);
    let u = clamp(input.u, -1.0, 1.0);
    let n = normalize(input.side * u + input.tocam * sqrt(max(1.0 - u * u, 0.0)));
    return lightCalcColor(input.p, n, getColor(input.value));
}
