#import ngsolve/symmetry
#import ngsolve/arrows

@group(0) @binding(0) var<storage> src_arrows: array<f32>;

fn srcVec(offset: u32) -> vec3f {
    return vec3f(src_arrows[offset], src_arrows[offset + 1u], src_arrows[offset + 2u]);
}

@compute @workgroup_size(256)
fn expand_vectors(@builtin(global_invocation_id) id: vec3<u32>) {
    let n_vectors = sym_info.y;
    let n_copies = sym_info.x;
    let total = n_vectors * n_copies;

    for (var i = id.x; i < total; i += 256u * 1024u) {
        let vec_id = i % n_vectors;
        let copy_id = i / n_vectors;
        let s = sym_transforms[copy_id];

        let src = vec_id * ARROW_SIZE;
        let pos = (s.transform * vec4(srcVec(src), 1.0)).xyz;
#ifdef AXIAL_VECTORS
        let dir_sign = s.det_sign;
#else AXIAL_VECTORS
        let dir_sign = 1.0;
#endif AXIAL_VECTORS
        let dir = dir_sign * (s.transform * vec4(srcVec(src + 4u), 0.0)).xyz;
        var dir_imag = vec3f(0.0);
#ifdef IS_COMPLEX
        dir_imag = dir_sign * (s.transform * vec4(srcVec(src + 7u), 0.0)).xyz;
#endif IS_COMPLEX
        writeArrow(i, pos, src_arrows[src + 3u] * s.value_sign, dir, dir_imag);
    }
}
