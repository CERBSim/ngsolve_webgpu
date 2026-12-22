// Arrows in one buffer, storage buffers per shader stage are scarce:
// position, value, direction, imaginary direction (VectorRenderer.ARROW_OFFSETS)
#ifdef IS_COMPLEX
const ARROW_SIZE: u32 = 10u;
#else IS_COMPLEX
const ARROW_SIZE: u32 = 7u;
#endif IS_COMPLEX

@group(0) @binding(22) var<storage, read_write> arrows: array<f32>;

fn writeArrow(index: u32, pos: vec3f, value: f32, dir: vec3f, dir_imag: vec3f) {
  let o = index * ARROW_SIZE;
  if (o + ARROW_SIZE > arrayLength(&arrows)) {
    return;
  }
  arrows[o] = pos.x;
  arrows[o + 1u] = pos.y;
  arrows[o + 2u] = pos.z;
  arrows[o + 3u] = value;
  arrows[o + 4u] = dir.x;
  arrows[o + 5u] = dir.y;
  arrows[o + 6u] = dir.z;
#ifdef IS_COMPLEX
  arrows[o + 7u] = dir_imag.x;
  arrows[o + 8u] = dir_imag.y;
  arrows[o + 9u] = dir_imag.z;
#endif IS_COMPLEX
}
