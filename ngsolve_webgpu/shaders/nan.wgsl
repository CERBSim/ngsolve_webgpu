// NaN test on the bit pattern, `x != x` may be optimized away under fast math
fn isNan(x: f32) -> bool {
    let b = bitcast<u32>(x);
    return (b & 0x7f800000u) == 0x7f800000u && (b & 0x007fffffu) != 0u;
}

fn isNan3(v: vec3f) -> bool {
    return isNan(v.x) || isNan(v.y) || isNan(v.z);
}
