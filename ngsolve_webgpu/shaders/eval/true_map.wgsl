// True map of 3d elements, pure functions shared by render and compute shaders
#import ngsolve/mesh/utils
#import ngsolve/eval/tet
#import ngsolve/eval/hex
#import ngsolve/eval/prism
#import ngsolve/eval/pyramid

// Node index → reference tet barycentric coordinates
// NGSolve convention: ref (0,0,0)→node3, (1,0,0)→node0, (0,1,0)→node1, (0,0,1)→node2
const NODE_REF = array<vec3f, 4>(
    vec3f(1.0, 0.0, 0.0),
    vec3f(0.0, 1.0, 0.0),
    vec3f(0.0, 0.0, 1.0),
    vec3f(0.0, 0.0, 0.0),
);

const NODE_REF_HEX = array<vec3f, 8>(
    vec3f(0,0,0), vec3f(1,0,0), vec3f(1,1,0), vec3f(0,1,0),
    vec3f(0,0,1), vec3f(1,0,1), vec3f(1,1,1), vec3f(0,1,1),
);
const NODE_REF_PRISM = array<vec3f, 6>(
    vec3f(1,0,0), vec3f(0,1,0), vec3f(0,0,0),
    vec3f(1,0,1), vec3f(0,1,1), vec3f(0,0,1),
);
const NODE_REF_PYRAMID = array<vec3f, 5>(
    vec3f(0,0,0), vec3f(1,0,0), vec3f(1,1,0), vec3f(0,1,0), vec3f(0,0,1),
);

// Reference coordinates of local vertex i of an element with np vertices
fn nodeRef(np: u32, i: u32) -> vec3f {
    if (np == 5u) { return NODE_REF_PYRAMID[i]; }
    if (np == 6u) { return NODE_REF_PRISM[i]; }
    if (np == 8u) { return NODE_REF_HEX[i]; }
    return NODE_REF[i];
}

// Start of the true map coefficients of 3D element elementId in mesh.data,
// -1 if the element is drawn with straight sub-tets.
fn trueMapOffset(elementId: u32) -> i32 {
#ifdef TRUE_MAP_NONE
    return -1;
#else TRUE_MAP_NONE
    if ((mesh.is_curved & 2u) == 0u) {
        return -1;
    }
    let oc3d = mesh.offset_curvature_3d;
    if (bitcast<i32>(mesh.data[oc3d + 1u]) <= 0) {
        return -1;
    }
    let lookup_val = bitcast<i32>(mesh.data[oc3d + 2u + elementId]);
    if (lookup_val < 0) {
        return -1;
    }
    let n_total = bitcast<u32>(mesh.data[mesh.offset_3d_data]);
    return i32(oc3d + 2u + n_total) + lookup_val;
#endif TRUE_MAP_NONE
}

fn trueMapOrder() -> i32 {
    return bitcast<i32>(mesh.data[mesh.offset_curvature_3d]);
}

// True map and its derivatives in reference coordinates: mat4x3f(pos, dF/dx, dF/dy, dF/dz)
#ifdef TRUE_MAP_ORDER1
// all true maps are P1 (curve order 1): closed forms, much cheaper to compile than de Casteljau
fn _trueMapCoeff(coeff_start: u32, i: u32) -> vec3f {
    let b = coeff_start + 3u * i;
    return vec3f(mesh.data[b], mesh.data[b + 1u], mesh.data[b + 2u]);
}

// trilinear on [0,1]^3, coefficient ix + 2 iy + 4 iz
fn _trilinearGrad(cs: u32, l: vec3f) -> mat4x3f {
    let c000 = _trueMapCoeff(cs, 0u); let c100 = _trueMapCoeff(cs, 1u);
    let c010 = _trueMapCoeff(cs, 2u); let c110 = _trueMapCoeff(cs, 3u);
    let c001 = _trueMapCoeff(cs, 4u); let c101 = _trueMapCoeff(cs, 5u);
    let c011 = _trueMapCoeff(cs, 6u); let c111 = _trueMapCoeff(cs, 7u);
    let c00 = mix(c000, c100, l.x); let c10 = mix(c010, c110, l.x);
    let c01 = mix(c001, c101, l.x); let c11 = mix(c011, c111, l.x);
    let c0 = mix(c00, c10, l.y); let c1 = mix(c01, c11, l.y);
    let dx = mix(mix(c100 - c000, c110 - c010, l.y), mix(c101 - c001, c111 - c011, l.y), l.z);
    let dy = mix(c10 - c00, c11 - c01, l.z);
    return mat4x3f(mix(c0, c1, l.z), dx, dy, c1 - c0);
}

fn evalTrueMapGrad(np: u32, coeff_start: u32, ref_coord: vec3f) -> mat4x3f {
    if (np == 6u) {
        // z-layer major, triangle dofs weighted by (x, y, 1-x-y)
        let x = ref_coord.x; let y = ref_coord.y; let z = ref_coord.z;
        let v0 = _trueMapCoeff(coeff_start, 0u); let v1 = _trueMapCoeff(coeff_start, 1u);
        let v2 = _trueMapCoeff(coeff_start, 2u); let v3 = _trueMapCoeff(coeff_start, 3u);
        let v4 = _trueMapCoeff(coeff_start, 4u); let v5 = _trueMapCoeff(coeff_start, 5u);
        let p0 = x * v0 + y * v1 + (1.0 - x - y) * v2;
        let p1 = x * v3 + y * v4 + (1.0 - x - y) * v5;
        return mat4x3f(mix(p0, p1, z), mix(v0 - v2, v3 - v5, z), mix(v1 - v2, v4 - v5, z), p1 - p0);
    }
    if (np == 5u) {
        let noz = max(1.0 - ref_coord.z, 1e-6);
        let c = _pyramidCollapsed(ref_coord);
        let g = _trilinearGrad(coeff_start, c);
        return mat4x3f(g[0], g[1] / noz, g[2] / noz, g[3] + (c.x * g[1] + c.y * g[2]) / noz);
    }
    // hex, tets have no order 1 true map
    return _trilinearGrad(coeff_start, ref_coord);
}

fn evalTrueMap(np: u32, coeff_start: u32, ref_coord: vec3f) -> vec3f {
    return evalTrueMapGrad(np, coeff_start, ref_coord)[0];
}
#else TRUE_MAP_ORDER1
fn evalTrueMapGrad(np: u32, coeff_start: u32, ref_coord: vec3f) -> mat4x3f {
    let order = trueMapOrder();
    if (np == 5u) { return evalPyramidVec3GradAt(coeff_start, order, ref_coord); }
    if (np == 6u) { return evalPrismVec3GradAt(coeff_start, order, ref_coord); }
    if (np == 8u) { return evalHexVec3GradAt(coeff_start, order, ref_coord); }
    return evalTetVec3GradAtDirect(coeff_start, order, ref_coord);
}

fn evalTrueMap(np: u32, coeff_start: u32, ref_coord: vec3f) -> vec3f {
    let order = trueMapOrder();
    if (np == 5u) { return evalPyramidVec3At(coeff_start, order, ref_coord); }
    if (np == 6u) { return evalPrismVec3At(coeff_start, order, ref_coord); }
    if (np == 8u) { return evalHexVec3At(coeff_start, order, ref_coord); }
    return evalTetVec3AtDirect(coeff_start, order, ref_coord);
}

#endif TRUE_MAP_ORDER1

// Sub-tet barycentric lam (first three) -> reference coordinates of the parent element
fn subTetRefCoord(tet: Tetrahedron, lam: vec3f) -> vec3f {
    return lam.x * nodeRef(tet.np, tet.pi[0]) + lam.y * nodeRef(tet.np, tet.pi[1])
         + lam.z * nodeRef(tet.np, tet.pi[2]) + (1.0 - lam.x - lam.y - lam.z) * nodeRef(tet.np, tet.pi[3]);
}
