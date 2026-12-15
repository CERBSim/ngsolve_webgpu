#import ngsolve/eval/true_map
#import ngsolve/nan
#import ngsolve/fieldlines/common

@group(0) @binding(130) var<storage> fl_links: array<u32>;
@group(0) @binding(71) var<storage> fl_seeds: array<vec4f>;
@group(0) @binding(72) var<storage, read_write> fl_state: array<FieldLineState>;
@group(0) @binding(73) var<storage, read_write> fl_points: array<f32>;

const P: u32 = @FL_ORDER@;
const ND: u32 = (P + 1u) * (P + 2u) * (P + 3u) / 6u;
const MULTI = array<f32, ND>(@FL_MULTINOMIALS@);

const LINK_BOUNDARY: u32 = 0xffffffffu;
const LINK_RECORD: u32 = 0x80000000u;
// barycentric tolerance for "on the face"
const EPS_SNAP: f32 = 1e-5;
// flow along a boundary face slides if its normal rate is below this fraction
const DELTA_T: f32 = 1e-3;
const SLIDE_LAYER: f32 = 1e-3;

var<private> g_c: array<vec3f, ND>;
var<private> g_T: u32;
var<private> g_tet: Tetrahedron;
var<private> g_links: vec4u;
var<private> g_bnd: u32;
var<private> g_P3: vec3f;
var<private> g_M: mat3x3f;
// gradients of lambda_0..2, lambda_3 = 1 - sum
var<private> g_G0: vec3f;
var<private> g_G1: vec3f;
var<private> g_G2: vec3f;
var<private> g_sigma: f32;
var<private> g_v: vec3f;
// true map of the parent element, -1 for straight elements
var<private> g_tm: i32;

fn lam4(lam: vec3f) -> vec4f {
    return vec4f(lam, 1.0 - lam.x - lam.y - lam.z);
}

fn rates4(w: vec3f) -> vec4f {
    return vec4f(w, -w.x - w.y - w.z);
}

fn grad(k: u32) -> vec3f {
    switch k {
        case 0u: { return g_G0; }
        case 1u: { return g_G1; }
        case 2u: { return g_G2; }
        default: { return -g_G0 - g_G1 - g_G2; }
    }
}

struct Geometry {
    P3: vec3f,
    M: mat3x3f,
    G0: vec3f,
    G1: vec3f,
    G2: vec3f,
    det: f32,
};

fn setInverse(g: ptr<function, Geometry>) {
    let c0 = cross((*g).M[1], (*g).M[2]);
    let c1 = cross((*g).M[2], (*g).M[0]);
    let c2 = cross((*g).M[0], (*g).M[1]);
    (*g).det = dot((*g).M[0], c0);
    let inv = 1.0 / (*g).det;
    (*g).G0 = c0 * inv;
    (*g).G1 = c1 * inv;
    (*g).G2 = c2 * inv;
}

// Jacobian d x / d lambda of the sub-tet with true map tm and position, M = J(xi(lam)) A
fn curvedGeometry(tet: Tetrahedron, tm: u32, lam: vec3f) -> Geometry {
    var g: Geometry;
    let r3 = nodeRef(tet.np, tet.pi[3]);
    let d0 = nodeRef(tet.np, tet.pi[0]) - r3;
    let d1 = nodeRef(tet.np, tet.pi[1]) - r3;
    let d2 = nodeRef(tet.np, tet.pi[2]) - r3;
    var xi = subTetRefCoord(tet, lam);
    if (tet.np == 5u) {
        // stage points can leave the element, keep away from the pyramid tip
        xi.z = min(xi.z, 1.0 - 1e-4);
    }
    let t = evalTrueMapGrad(tet.np, tm, xi);
    g.M = mat3x3f(t[1] * d0.x + t[2] * d0.y + t[3] * d0.z,
                  t[1] * d1.x + t[2] * d1.y + t[3] * d1.z,
                  t[1] * d2.x + t[2] * d2.y + t[3] * d2.z);
    // P3 such that x = P3 + M lam at this point
    g.P3 = t[0] - g.M * lam;
    setInverse(&g);
    return g;
}

fn tetGeometry(tet: Tetrahedron) -> Geometry {
    var g: Geometry;
    let P0 = getVertex(tet.p[0]);
    let P1 = getVertex(tet.p[1]);
    let P2 = getVertex(tet.p[2]);
    g.P3 = getVertex(tet.p[3]);
    g.M = mat3x3f(P0 - g.P3, P1 - g.P3, P2 - g.P3);
    setInverse(&g);
    return g;
}

fn setGeometry(g: Geometry) {
    g_P3 = g.P3;
    g_M = g.M;
    g_G0 = g.G0;
    g_G1 = g.G1;
    g_G2 = g.G2;
}

// geometry at lam, only changes for elements with a true map
fn updateGeometry(lam: vec3f) {
    if (g_tm >= 0) {
        setGeometry(curvedGeometry(g_tet, u32(g_tm), lam));
    }
}

// physical point of lam. The true map is only evaluated in updateGeometry, the general
// one is large and every call site adds to the compile time
fn position(lam: vec3f) -> vec3f {
    updateGeometry(lam);
    return g_P3 + g_M * lam;
}

fn loadGeometry(T: u32) {
    g_T = T;
    g_tet = getTetrahedron(T);
    g_tm = trueMapOffset(g_tet.id);
    setGeometry(tetGeometry(g_tet));
}

fn loadCell(T: u32) {
    loadGeometry(T);
    g_links = vec4u(fl_links[4u * T], fl_links[4u * T + 1u], fl_links[4u * T + 2u], fl_links[4u * T + 3u]);
    g_bnd = 0u;
    for (var k = 0u; k < 4u; k++) {
        if (g_links[k] == LINK_BOUNDARY) {
            g_bnd |= 1u << k;
        }
    }
    let ncomp = u32(u_function_values_3d[0]);
    let is_complex = u_function_values_3d[2] != 0.0;
    let stride = select(ncomp, 2u * ncomp, is_complex);
    let o = 3u + ND * T * stride;
    if (is_complex) {
        let c = cos(u_complex.phase);
        let s = sin(u_complex.phase);
        for (var j = 0u; j < ND; j++) {
            let b = o + j * stride;
            let re = vec3f(u_function_values_3d[b], u_function_values_3d[b + 2u], u_function_values_3d[b + 4u]);
            let im = vec3f(u_function_values_3d[b + 1u], u_function_values_3d[b + 3u], u_function_values_3d[b + 5u]);
            g_c[j] = re * c - im * s;
        }
    } else {
        for (var j = 0u; j < ND; j++) {
            let b = o + j * stride;
            g_c[j] = vec3f(u_function_values_3d[b], u_function_values_3d[b + 1u], u_function_values_3d[b + 2u]);
        }
    }
}

// Bernstein polynomial of the current cell, same dof order as evalTet
fn evalV(lam: vec3f) -> vec3f {
    let l = lam4(lam);
    var pw: array<vec4f, P + 1u>;
    pw[0] = vec4f(1.0);
    for (var i = 1u; i <= P; i++) {
        pw[i] = pw[i - 1u] * l;
    }
    var v = vec3f(0.0);
    var j = 0u;
    for (var d = 0u; d <= P; d++) {
        for (var c = 0u; c <= P - d; c++) {
            for (var b = 0u; b <= P - c - d; b++) {
                let a = P - b - c - d;
                v += (MULTI[j] * pw[a].x * pw[b].y * pw[c].z * pw[d].w) * g_c[j];
                j++;
            }
        }
    }
    return v;
}

// barycentric rates d lambda / dt, sets g_v to the (signed) physical velocity
fn rhs(lam: vec3f) -> vec3f {
    updateGeometry(lam);
    var v = g_sigma * evalV(lam);
    var w = vec3f(dot(g_G0, v), dot(g_G1, v), dot(g_G2, v));
    if (g_bnd != 0u) {
        let l = lam4(lam);
        for (var k = 0u; k < 4u; k++) {
            let w4 = rates4(w);
            let wmax = max(max(abs(w4.x), abs(w4.y)), max(abs(w4.z), abs(w4.w)));
            if (((g_bnd >> k) & 1u) == 1u && l[k] < SLIDE_LAYER && w4[k] < 0.0 && -w4[k] < DELTA_T * wmax) {
                let gk = grad(k);
                v -= (w4[k] / dot(gk, gk)) * gk;
                w = vec3f(dot(g_G0, v), dot(g_G1, v), dot(g_G2, v));
            }
        }
    }
    g_v = v;
    return w;
}

struct Step {
    lam: vec3f,
    k4: vec3f,
    k5: vec3f,
    v5: vec3f,
    err: f32,
};

// stages in a loop: a single call site of rhs, the true map in it is large
fn rk4(lam: vec3f, k1: vec3f, h: f32) -> Step {
    var r: Step;
    var k = k1;
    var sum = k1;
    for (var stage = 1u; stage <= 4u; stage++) {
        var arg = lam + select(0.5, 1.0, stage == 3u) * h * k;
        if (stage == 4u) {
            arg = lam + (h / 6.0) * sum;
        }
        k = rhs(arg);
        if (stage < 3u) {
            sum += 2.0 * k;
        } else if (stage == 3u) {
            sum += k;
            r.k4 = k;
        } else {
            r.lam = arg;
            r.k5 = k;
        }
    }
    r.v5 = g_v;
    // embedded order 3 solution with weights (1/6, 1/3, 1/3, 0, 1/6)
    r.err = abs(h) / 6.0 * length(g_M * (r.k4 - r.k5));
    return r;
}

fn hermite(l0: vec3f, k0: vec3f, l1: vec3f, k1: vec3f, h: f32, th: f32) -> vec3f {
    let t2 = th * th;
    let t3 = t2 * th;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * l0 + (t3 - 2.0 * t2 + th) * h * k0
        + (-2.0 * t3 + 3.0 * t2) * l1 + (t3 - t2) * h * k1;
}

fn hermiteDeriv(g0: f32, d0: f32, g1: f32, d1: f32, th: f32) -> f32 {
    let t2 = th * th;
    return (6.0 * t2 - 6.0 * th) * g0 + (3.0 * t2 - 4.0 * th + 1.0) * d0
        + (-6.0 * t2 + 6.0 * th) * g1 + (3.0 * t2 - 2.0 * th) * d1;
}

fn hermite1(g0: f32, d0: f32, g1: f32, d1: f32, th: f32) -> f32 {
    let t2 = th * th;
    let t3 = t2 * th;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * g0 + (t3 - 2.0 * t2 + th) * d0
        + (-2.0 * t3 + 3.0 * t2) * g1 + (t3 - t2) * d1;
}

struct Exit {
    theta: f32,
    face: u32,
};

// first parameter in (0,1] where a barycentric of the dense output reaches 0, only faces
// the step clearly passes count, others are at most on the face up to round-off
fn hermiteExit(l0: vec3f, k0: vec3f, l1: vec3f, k1: vec3f, h: f32) -> Exit {
    let a = lam4(l0);
    let b = lam4(l1);
    let da = rates4(k0) * h;
    let db = rates4(k1) * h;
    var ex: Exit;
    ex.theta = 1.0;
    ex.face = 0u;
    for (var i = 0u; i < 4u; i++) {
        if (b[i] < -EPS_SNAP) {
            var th = clamp(a[i] / max(a[i] - b[i], 1e-30), 0.0, 1.0);
            for (var it = 0; it < 4; it++) {
                let g = hermite1(a[i], da[i], b[i], db[i], th);
                let dg = hermiteDeriv(a[i], da[i], b[i], db[i], th);
                if (abs(dg) < 1e-30) {
                    break;
                }
                th = clamp(th - g / dg, 0.0, 1.0);
            }
            if (th <= ex.theta) {
                ex.theta = th;
                ex.face = i;
            }
        }
    }
    return ex;
}

fn lamFrom4(l: vec4f) -> vec3f {
    let c = max(l, vec4f(0.0));
    let s = c.x + c.y + c.z + c.w;
    return c.xyz / s;
}

fn pointIndex(hl: u32, k: u32) -> u32 {
    let line = hl >> 1u;
    var j = u_fl.center + k;
    if ((hl & 1u) == 1u) {
        j = u_fl.center - k;
    }
    return (line * u_fl.max_points + j) * FL_POINT_SIZE;
}

fn capacity(hl: u32) -> u32 {
    if ((hl & 1u) == 1u) {
        return u_fl.center;
    }
    return u_fl.max_points - 1u - u_fl.center;
}

fn storePoint(i: u32, lam: vec3f, s: f32, t: f32) {
    if (i + FL_POINT_SIZE > arrayLength(&fl_points)) {
        return;
    }
    // positions are computed in a separate pass, evaluating the true map here
    // makes the trace shader too large for the shader compiler
    fl_points[i] = lam.x;
    fl_points[i + 1u] = lam.y;
    fl_points[i + 2u] = lam.z;
    fl_points[i + 3u] = length(evalV(lam));
    fl_points[i + 4u] = s;
    fl_points[i + 5u] = t;
    fl_points[i + 6u] = bitcast<f32>(g_T);
    fl_points[i + 7u] = 0.0;
}

// appends a point to the half-line, false if it is full
fn writePoint(hl: u32, st: ptr<function, FieldLineState>, lam: vec3f, s: f32, t: f32) -> bool {
    if ((*st).npts >= capacity(hl)) {
        (*st).status = FL_POINTS;
        return false;
    }
    (*st).npts += 1u;
    storePoint(pointIndex(hl, (*st).npts), lam, g_sigma * s, g_sigma * t);
    return true;
}

// output stations s_next, s_next + ds_out, ... on the dense output of an accepted step
fn writeStations(hl: u32, st: ptr<function, FieldLineState>, l0: vec3f, k0: vec3f, l1: vec3f, k1: vec3f, h: f32) {
    let ds = length(g_M * (l1 - l0));
    let s0 = (*st).s;
    let s1 = s0 + ds;
    for (var n = 0u; n < u_fl.max_points; n++) {
        let s_target = min((*st).s_next, u_fl.max_length);
        if (s_target > s1) {
            break;
        }
        let th = clamp((s_target - s0) / max(ds, 1e-30), 0.0, 1.0);
        if (!writePoint(hl, st, hermite(l0, k0, l1, k1, h, th), s_target, (*st).t + th * h)) {
            return;
        }
        if (s_target >= u_fl.max_length) {
            (*st).status = FL_LENGTH;
            return;
        }
        (*st).s_next += u_fl.ds_out;
    }
    (*st).s = s1;
    (*st).t += h;
}

struct Located {
    tet: u32,
    lam: vec3f,
    score: f32,
};

fn localIndex(el: Element, gid: u32) -> u32 {
    for (var k = 0u; k < el.np; k++) {
        if (el.p[k] == gid) {
            return k;
        }
    }
    return 0u;
}

// Point lam of the current tet on a quad face split with a different diagonal in the
// neighbour: bilinear coordinates on the quad are the same in both elements (the true
// maps share the face), the neighbour's sub-tet is chosen from the two candidates.
fn transferQuad(r: u32, lam: vec3f, v: vec3f) -> Located {
    let rb = 4u * u_fl.n_vt + 6u * r;
    let el = getElem(g_tet.id);
    let xi = subTetRefCoord(g_tet, lam);
    var q: array<vec3f, 4>;
    for (var k = 0u; k < 4u; k++) {
        q[k] = nodeRef(el.np, localIndex(el, fl_links[rb + 2u + k]));
    }
    let e1 = q[1] - q[0];
    let e3 = q[3] - q[0];
    let s = clamp(dot(xi - q[0], e1) / dot(e1, e1), 0.0, 1.0);
    let t = clamp(dot(xi - q[0], e3) / dot(e3, e3), 0.0, 1.0);
    let w = vec4f((1.0 - s) * (1.0 - t), s * (1.0 - t), s * t, (1.0 - s) * t);
    var best: Located;
    best.score = -1e30;
    for (var i = 0u; i < 2u; i++) {
        let T = fl_links[rb + i];
        let tet = getTetrahedron(T);
        let eln = getElem(tet.id);
        var xin = vec3f(0.0);
        for (var k = 0u; k < 4u; k++) {
            xin += w[k] * nodeRef(eln.np, localIndex(eln, fl_links[rb + 2u + k]));
        }
        let r3 = nodeRef(tet.np, tet.pi[3]);
        var g: Geometry;
        g.M = mat3x3f(nodeRef(tet.np, tet.pi[0]) - r3, nodeRef(tet.np, tet.pi[1]) - r3, nodeRef(tet.np, tet.pi[2]) - r3);
        setInverse(&g);
        let d = xin - r3;
        let lamn = vec3f(dot(g.G0, d), dot(g.G1, d), dot(g.G2, d));
        // probe a little along the flow (straight geometry) to break ties on the diagonal
        let gs = tetGeometry(tet);
        let wr = rates4(vec3f(dot(gs.G0, v), dot(gs.G1, v), dot(gs.G2, v)));
        let l = lam4(lamn);
        let probe = l + 1e-3 * wr / max(length(wr), 1e-30);
        let score = min(min(l.x, l.y), min(l.z, l.w)) + min(min(probe.x, probe.y), min(probe.z, probe.w));
        if (score > best.score) {
            best.score = score;
            best.tet = T;
            best.lam = lamn;
        }
    }
    return best;
}

// hands the particle on face `face` to the neighbour, false if the line ends
fn crossFace(st: ptr<function, FieldLineState>, face: u32) -> bool {
    let link = g_links[face];
    if (link == LINK_BOUNDARY) {
        (*st).status = FL_BOUNDARY;
        return false;
    }
    var l = lam4((*st).lam);
    l[face] = 0.0;
    var newT: u32;
    var newl = vec4f(0.0);
    if ((link & LINK_RECORD) == 0u) {
        newT = link;
        let tn = getTetrahedron(newT);
        var matched = 0u;
        for (var a = 0u; a < 4u; a++) {
            if (a == face) {
                continue;
            }
            for (var b = 0u; b < 4u; b++) {
                if (tn.p[b] == g_tet.p[a]) {
                    newl[b] = l[a];
                    matched++;
                }
            }
        }
        if (matched != 3u) {
            (*st).status = FL_WALK_FAIL;
            return false;
        }
    } else {
        let loc = transferQuad(link & ~LINK_RECORD, lamFrom4(l), g_v);
        newT = loc.tet;
        newl = lam4(loc.lam);
    }
    loadCell(newT);
    (*st).tet = newT;
    (*st).lam = lamFrom4(newl);
    return true;
}

@compute @workgroup_size(64)
fn init(@builtin(global_invocation_id) gid: vec3u) {
    let hl = gid.x;
    if (hl >= arrayLength(&fl_state)) {
        return;
    }
    var st: FieldLineState;
    st.status = FL_INVALID;
    let line = hl >> 1u;
    let forward = (hl & 1u) == 0u;
    let enabled = select(u_fl.direction <= 0, u_fl.direction >= 0, forward);
    if (line < u_fl.n_lines && enabled) {
        let seed = fl_seeds[line];
        let T1 = bitcast<u32>(seed.x);
        if (T1 != 0u) {
            st.tet = T1 - 1u;
            st.lam = seed.yzw;
            st.status = FL_RUN;
            st.s_next = u_fl.ds_out;
            g_sigma = select(-1.0, 1.0, forward);
            loadCell(st.tet);
            // the seed point is written by one of the halves
            if (forward || u_fl.direction < 0) {
                storePoint(pointIndex(hl, 0u), st.lam, 0.0, 0.0);
            }
        }
    }
    fl_state[hl] = st;
}

@compute @workgroup_size(64)
fn trace(@builtin(global_invocation_id) gid: vec3u) {
    let hl = gid.x;
    if (hl >= 2u * u_fl.n_lines || hl >= arrayLength(&fl_state)) {
        return;
    }
    var st = fl_state[hl];
    if (st.status != FL_RUN) {
        return;
    }
    g_sigma = select(1.0, -1.0, (hl & 1u) == 1u);
    loadCell(st.tet);
    var k1 = vec3f(0.0);
    var v1 = vec3f(0.0);
    var need_k1 = true;
    var rej = 0u;
    // a step truncated at a face is repeated with h_face in the next iteration
    var h_face = 0.0;
    var face_next = 4u;
    for (var it = 0u; it < u_fl.steps; it++) {
        if (need_k1) {
            k1 = rhs(st.lam);
            v1 = g_v;
            need_k1 = false;
        }
        if (isNan3(v1) || isNan3(k1)) {
            st.status = FL_NAN;
            break;
        }
        let speed = length(v1);
        if (speed == 0.0) {
            st.status = FL_UNDEFINED;
            break;
        }
        if (speed < u_fl.eps_v * u_fl.v_scale) {
            st.status = FL_STAGNATION;
            break;
        }
        let l = lam4(st.lam);
        let w = rates4(k1);

        // on a face and moving out: cross without a step. On boundary faces a small
        // outward rate means sliding along the face, see rhs
        let rho = max(max(abs(w.x), abs(w.y)), max(abs(w.z), abs(w.w)));
        var face = 4u;
        var wmin = 0.0;
        for (var k = 0u; k < 4u; k++) {
            let wlimit = select(0.0, -DELTA_T * rho, ((g_bnd >> k) & 1u) == 1u);
            if (l[k] <= EPS_SNAP && w[k] < min(wmin, wlimit)) {
                wmin = w[k];
                face = k;
            }
        }
        if (face < 4u) {
            st.stall += 1u;
            need_k1 = true;
            if (st.stall > 32u) {
                st.status = FL_WALK_FAIL;
                break;
            }
            if (st.stall % 8u == 0u) {
                st.lam = 0.999 * st.lam + vec3f(0.00025);
                continue;
            }
            if (!crossFace(&st, face)) {
                break;
            }
            continue;
        }

        var h = u_fl.c_el / rho;
        if (st.h > 0.0) {
            h = min(st.h, h);
        }
        var crossing = 4u;
        if (face_next < 4u) {
            h = h_face;
            crossing = face_next;
            face_next = 4u;
        }
        let r = rk4(st.lam, k1, h);
        let lr = lam4(r.lam);
        let lrmin = min(min(lr.x, lr.y), min(lr.z, lr.w));
        if (crossing == 4u && lrmin < -EPS_SNAP) {
            let ex = hermiteExit(st.lam, k1, r.lam, r.k5, h);
            h_face = h * max(ex.theta, 1e-6);
            face_next = ex.face;
            continue;
        }
        if (crossing < 4u) {
            // the exit time comes from the dense output of the longer step, check where
            // the repeated step ends: on the face, before it, or still outside
            let eps = max(min(1e-4, 0.1 * u_fl.tol / max(max(length(g_M[0]), length(g_M[1])), length(g_M[2]))), EPS_SNAP);
            if (lrmin < -eps) {
                st.h = 0.5 * h;
                rej++;
                if (rej < 16u) {
                    continue;
                }
            } else if (lr[crossing] > eps) {
                crossing = 4u;
            }
        }
        if (r.err > u_fl.tol && rej < 8u) {
            st.h = h * max(0.2, 0.9 * pow(u_fl.tol / r.err, 0.25));
            rej++;
            continue;
        }
        rej = 0u;
        st.stall = 0u;
        st.h = h * clamp(0.9 * pow(u_fl.tol / max(r.err, 1e-30), 0.25), 0.2, 2.0);
        var lnew = lr;
        if (crossing < 4u) {
            lnew[crossing] = 0.0;
        }
        let lam1 = lamFrom4(lnew);
        writeStations(hl, &st, st.lam, k1, lam1, r.k5, h);
        st.lam = lam1;
        k1 = r.k5;
        v1 = r.v5;
        if (st.status != FL_RUN) {
            break;
        }
        if (crossing < 4u) {
            if (!crossFace(&st, crossing)) {
                break;
            }
            need_k1 = true;
        }
    }
    // end point of a line that stopped between stations
    if (st.status != FL_RUN && st.status != FL_LENGTH && st.status != FL_POINTS
        && st.s > st.s_next - u_fl.ds_out + 1e-3 * u_fl.ds_out) {
        writePoint(hl, &st, st.lam, st.s, st.t);
    }
    fl_state[hl] = st;
}

// trace stores (tet, lambda) per point, map them to physical points
@compute @workgroup_size(256)
fn positions(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) ng: vec3u) {
    let n = u_fl.n_lines * u_fl.max_points;
    for (var p = gid.x; p < n; p += 256u * ng.x) {
        let i = p * FL_POINT_SIZE;
        if (i + FL_POINT_SIZE > arrayLength(&fl_points)) {
            break;
        }
        let line = p / u_fl.max_points;
        let j = p % u_fl.max_points;
        let c = u_fl.center;
        let sf = fl_state[2u * line];
        let sb = fl_state[2u * line + 1u];
        var lo = c + 1u;
        var hi = c;
        if (sf.status != FL_INVALID || sb.status != FL_INVALID) {
            lo = c;
        }
        if (sf.status != FL_INVALID) {
            hi = c + sf.npts;
        }
        if (sb.status != FL_INVALID) {
            lo = c - sb.npts;
        }
        if (j < lo || j > hi || fl_points[i + 7u] != 0.0) {
            continue;
        }
        loadGeometry(bitcast<u32>(fl_points[i + 6u]));
        let x = position(vec3f(fl_points[i], fl_points[i + 1u], fl_points[i + 2u]));
        fl_points[i] = x.x;
        fl_points[i + 1u] = x.y;
        fl_points[i + 2u] = x.z;
        fl_points[i + 6u] = bitcast<f32>(g_tet.index);
        fl_points[i + 7u] = 1.0;
    }
}
