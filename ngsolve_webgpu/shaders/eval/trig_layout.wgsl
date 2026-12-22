// Layout of 2D data: header [ncomp, order, is_complex, quad order, number of
// trigs (u32)], then the blocks of the trigs at order, then those of the quads
// as tensor product at the quad order, index ix + (order+1) iy.
// Block id: trigs first, then both halves of each quad.
const TRIG_VALUES_OFFSET: u32 = 5;
const N_DOFS_QUAD_1D_VEC3: u32 = @MAX_EVAL_ORDER_VEC3@ + 1;

struct TrigBlock {
    start: u32,
    order: i32,
    ndof: u32,
    // 0: trig, 1/2: first/second half of a quad
    quad: u32,
};

fn trigBlock(data: ptr<storage, array<f32>, read>, offset_: u32, id: u32, stride: u32) -> TrigBlock {
    let p = u32((*data)[offset_ + 1u]);
    let nt = bitcast<u32>((*data)[offset_ + 4u]);
    let ndof_p = (p + 1u) * (p + 2u) / 2u;
    var b: TrigBlock;
    if (id < nt) {
        b.start = offset_ + TRIG_VALUES_OFFSET + id * ndof_p * stride;
        b.order = i32(p);
        b.ndof = ndof_p;
        b.quad = 0u;
        return b;
    }
    let q = u32((*data)[offset_ + 3u]);
    let ndof_q = (q + 1u) * (q + 1u);
    let k = id - nt;
    b.start = offset_ + TRIG_VALUES_OFFSET + (nt * ndof_p + (k / 2u) * ndof_q) * stride;
    b.order = i32(q);
    b.ndof = ndof_q;
    b.quad = 1u + k % 2u;
    return b;
}

// Quad coordinates of the point lam of a quad half
fn quadCoord(b: TrigBlock, lam: vec2f) -> vec2f {
    if (b.quad == 2u) {
        return vec2f(1.0) - lam;
    }
    return lam;
}

// Bezier curve of order n: value and derivative
fn _bezierVec3(v_in: array<vec3f, N_DOFS_QUAD_1D_VEC3>, n: i32, t: f32) -> mat2x3f {
    var v = v_in;
    if (n == 0) {
        return mat2x3f(v[0], vec3f(0.0));
    }
    for (var m = n; m > 1; m--) {
        for (var i = 0; i < m; i++) {
            v[i] = mix(v[i], v[i + 1], t);
        }
    }
    return mat2x3f(mix(v[0], v[1], t), f32(n) * (v[1] - v[0]));
}

// vec3 at base, complex data interleaved [re, im] per component
fn _loadVec3(data: ptr<storage, array<f32>, read>, base: u32, is_complex: bool, im: bool) -> vec3f {
    if (!is_complex) {
        if (im) {
            return vec3f(0.0);
        }
        return vec3f((*data)[base], (*data)[base + 1u], (*data)[base + 2u]);
    }
    let o = base + select(0u, 1u, im);
    return vec3f((*data)[o], (*data)[o + 2u], (*data)[o + 4u]);
}

// Quad half of a vec3 field: value and derivatives by lam.x, lam.y
fn evalQuadVec3Grad(data: ptr<storage, array<f32>, read>, b: TrigBlock, stride: u32,
                    is_complex: bool, im: bool, lam: vec2f) -> mat3x3f {
    let xy = quadCoord(b, lam);
    let n = b.order;
    let n1 = u32(n + 1);
    var val: array<vec3f, N_DOFS_QUAD_1D_VEC3>;
    var dx: array<vec3f, N_DOFS_QUAD_1D_VEC3>;
    for (var iy = 0u; iy < n1; iy++) {
        var row: array<vec3f, N_DOFS_QUAD_1D_VEC3>;
        for (var ix = 0u; ix < n1; ix++) {
            row[ix] = _loadVec3(data, b.start + (ix + n1 * iy) * stride, is_complex, im);
        }
        let r = _bezierVec3(row, n, xy.x);
        val[iy] = r[0];
        dx[iy] = r[1];
    }
    let ry = _bezierVec3(val, n, xy.y);
    let s = select(1.0, -1.0, b.quad == 2u);
    return mat3x3f(ry[0], s * _bezierVec3(dx, n, xy.y)[0], s * ry[1]);
}
