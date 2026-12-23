// Point values of the vec3 Bernstein polynomials of the true map as sums over the
// coefficients, read straight from mesh_geo. De Casteljau needs a private copy of all
// coefficients (local memory) and O(p^4) steps, too slow for many points per element.

#ifdef TRUE_MAP_ORDER
const BD_N1: u32 = @TRUE_MAP_ORDER@ + 1;
#else TRUE_MAP_ORDER
const BD_N1: u32 = @MAX_EVAL_ORDER_VEC3@ + 1;
#endif TRUE_MAP_ORDER

const BD_FACT = array<f32, 13>(1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0,
                               362880.0, 3628800.0, 39916800.0, 479001600.0);

fn _bdPowers(t: f32, p: i32) -> array<f32, BD_N1> {
    var r: array<f32, BD_N1>;
    r[0] = 1.0;
    for (var i = 1; i <= p; i++) {
        r[i] = r[i - 1] * t;
    }
    return r;
}

fn _bdBernstein(t: f32, p: i32) -> array<f32, BD_N1> {
    let a = _bdPowers(t, p);
    let b = _bdPowers(1.0 - t, p);
    var r: array<f32, BD_N1>;
    for (var i = 0; i <= p; i++) {
        r[i] = BD_FACT[p] / (BD_FACT[i] * BD_FACT[p - i]) * a[i] * b[p - i];
    }
    return r;
}

fn _bdCoeff(i: u32) -> vec3f {
    return vec3f(mesh_geo.data[i], mesh_geo.data[i + 1u], mesh_geo.data[i + 2u]);
}

// storage ix + n1 * iy + n1^2 * iz
fn evalHexVec3Direct(coeff_start: u32, order: i32, lam: vec3f) -> vec3f {
    let bx = _bdBernstein(lam.x, order);
    let by = _bdBernstein(lam.y, order);
    let bz = _bdBernstein(lam.z, order);
    var s = vec3f(0.0);
    var c = coeff_start;
    for (var iz = 0; iz <= order; iz++) {
        for (var iy = 0; iy <= order; iy++) {
            var row = vec3f(0.0);
            for (var ix = 0; ix <= order; ix++) {
                row += bx[ix] * _bdCoeff(c);
                c += 3u;
            }
            s += (by[iy] * bz[iz]) * row;
        }
    }
    return s;
}

// z-layer major, triangle rows iy, columns ix, barycentrics (x, y, 1-x-y) for (stay, ix, iy)
fn evalPrismVec3Direct(coeff_start: u32, order: i32, lam: vec3f) -> vec3f {
    let bz = _bdBernstein(lam.z, order);
    let p0 = _bdPowers(lam.x, order);
    let p1 = _bdPowers(lam.y, order);
    let p2 = _bdPowers(1.0 - lam.x - lam.y, order);
    var s = vec3f(0.0);
    var c = coeff_start;
    for (var iz = 0; iz <= order; iz++) {
        var layer = vec3f(0.0);
        for (var iy = 0; iy <= order; iy++) {
            for (var ix = 0; ix <= order - iy; ix++) {
                let i0 = order - ix - iy;
                let w = BD_FACT[order] / (BD_FACT[i0] * BD_FACT[ix] * BD_FACT[iy]) * p0[i0] * p1[ix] * p2[iy];
                layer += w * _bdCoeff(c);
                c += 3u;
            }
        }
        s += bz[iz] * layer;
    }
    return s;
}

// layers iz, rows iy, columns ix, barycentrics (x, y, z, 1-x-y-z) for (stay, ix, iy, iz)
fn evalTetVec3Direct(coeff_start: u32, order: i32, lam: vec3f) -> vec3f {
    let p0 = _bdPowers(lam.x, order);
    let p1 = _bdPowers(lam.y, order);
    let p2 = _bdPowers(lam.z, order);
    let p3 = _bdPowers(1.0 - lam.x - lam.y - lam.z, order);
    var s = vec3f(0.0);
    var c = coeff_start;
    for (var iz = 0; iz <= order; iz++) {
        for (var iy = 0; iy <= order - iz; iy++) {
            for (var ix = 0; ix <= order - iz - iy; ix++) {
                let i0 = order - ix - iy - iz;
                let w = BD_FACT[order] / (BD_FACT[i0] * BD_FACT[ix] * BD_FACT[iy] * BD_FACT[iz])
                      * p0[i0] * p1[ix] * p2[iy] * p3[iz];
                s += w * _bdCoeff(c);
                c += 3u;
            }
        }
    }
    return s;
}
