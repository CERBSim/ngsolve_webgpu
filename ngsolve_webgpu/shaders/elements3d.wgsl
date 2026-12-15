#import clipping
#import camera
#import light
#import colormap
#import ngsolve/highlight
#import ngsolve/eval/common3d
#import ngsolve/mesh/render
#import ngsolve/eval/tet
#import ngsolve/eval/hex
#import ngsolve/eval/prism
#import ngsolve/eval/pyramid
#ifdef SYMMETRY
#import ngsolve/symmetry
#endif SYMMETRY

#import ngsolve/eval/true_map

// Decode face instance → element, face, subdivision
// Instance layout:
//   [0, 4*numElements)                         first 4 faces per element (flat, subdivision=1)
//   [4*numElements, +4*nCurved)                 curved tet faces (subdivided)
//   [+4*nCurved, +2*nPyra+4*nPrism+8*nHex)     non-tet extra faces (subdivided)
struct FaceInfo {
    elementId: u32,
    faceId: u32,
    subdivision: u32,
    inFlatBatch: u32,
}

fn decodeFaceInstance(instanceId: u32) -> FaceInfo {
    var info: FaceInfo;
    info.inFlatBatch = 0u;

    let offset_3d = mesh.offset_3d_data;
    let numElements = bitcast<u32>(mesh.data[offset_3d]);
    let numPyra = bitcast<u32>(mesh.data[offset_3d + 2u]);
    let numPrims = bitcast<u32>(mesh.data[offset_3d + 3u]);
    let numHex = bitcast<u32>(mesh.data[offset_3d + 4u]);
    let IDX = offset_3d + 5u + 5u * numElements;  // INDEX_SORTED_BY_TYPE

    var nCurved = 0u;
    if ((mesh.is_curved & 2u) != 0u) {
        nCurved = bitcast<u32>(mesh.data[mesh.offset_curvature_3d + 1u]);
    }

    let extraStart = 4u * numElements;
    let curvedEnd = extraStart + 4u * nCurved;
    let pyramidStart = curvedEnd;
    let prismStart = pyramidStart + 2u * numPyra;
    let hexStart = prismStart + 4u * numPrims;

    if (instanceId < extraStart) {
        // First 4 faces per element (flat)
        info.faceId = instanceId % 4u;
        info.elementId = instanceId / 4u;
        info.subdivision = 1u;
        info.inFlatBatch = 1u;
    } else if (instanceId < curvedEnd) {
        // Curved tet faces
        let local = instanceId - extraStart;
        info.faceId = local % 4u;
        info.elementId = bitcast<u32>(mesh.data[IDX + (local / 4u)]);
        info.subdivision = u_mesh.subdivision;
    } else if (instanceId < prismStart) {
        // Pyramid extra faces
        let local = instanceId - pyramidStart;
        info.faceId = local % 2u + 4u;
        info.elementId = bitcast<u32>(mesh.data[IDX + nCurved + (local / 2u)]);
        info.subdivision = u_mesh.subdivision;
    } else if (instanceId < hexStart) {
        // Prism extra faces
        let local = instanceId - prismStart;
        info.faceId = local % 4u + 4u;
        info.elementId = bitcast<u32>(mesh.data[IDX + nCurved + numPyra + (local / 4u)]);
        info.subdivision = u_mesh.subdivision;
    } else {
        // Hex extra faces
        let local = instanceId - hexStart;
        info.faceId = local % 8u + 4u;
        info.elementId = bitcast<u32>(mesh.data[IDX + nCurved + numPyra + numPrims + (local / 8u)]);
        info.subdivision = u_mesh.subdivision;
    }

    return info;
}

@vertex
fn vertex_main(@builtin(vertex_index) vertId: u32,
               @builtin(instance_index) instanceId_: u32)
  -> MeshFragmentInput
{
#ifdef SYMMETRY
    let instanceId = symGetElementIndex(instanceId_);
#else SYMMETRY
    let instanceId = instanceId_;
#endif SYMMETRY

    let zero = MeshFragmentInput(vec4f(0), vec3f(0), vec3f(0), 0u, 0u, vec3f(0), 0u);
    let info = decodeFaceInstance(instanceId);

    // Discard excess sub-triangles (needed when single-draw symmetry fallback
    // invokes flat instances with more vertices than subdivision² sub-triangles)
    let subTrigId = vertId / 3u;
    if (subTrigId >= info.subdivision * info.subdivision) {
        return zero;
    }

    var element = getElem(info.elementId);

#ifdef REGION_VISIBILITY
    if (regionAlphaVol(element.index) == 0.0 || !elementVisible3d(info.elementId)) {
        return zero;
    }
#endif REGION_VISIBILITY

    let center = getCenter(element);

#ifdef FACET_CF
    // FACET_CF: no vertex-level clipping — fragment shader clips per-pixel
#else FACET_CF
    if (!calcClipping(center)) {
        return zero;
    }
#endif FACET_CF

    // Check if element is drawn with its true map
    let true_map = trueMapOffset(info.elementId);
    let is_curved = true_map >= 0;
    let curved_coeff_offset = u32(max(true_map, 0));

    if (info.inFlatBatch == 1u && is_curved) {
        return zero;
    }

    var face = getFace(element, info.faceId);

    // Subdivision grid
    let subdivision = info.subdivision;
    let h = 1.0 / f32(subdivision);
    let localVert = vertId % 3u;
    let ix = subTrigId % subdivision;
    let iy = subTrigId / subdivision;

    // Face-local (u, v) in reference triangle
    // localVert: 0→(h,0), 1→(0,h), 2→(0,0) then shifted by (ix,iy)*h
    var u = select(0.0, h, localVert == 0u) + f32(ix) * h;
    var v = select(0.0, h, localVert == 1u) + f32(iy) * h;
    if (ix + iy >= subdivision) {
        u = 1.0 - u;
        v = 1.0 - v;
    }

    var position: vec3f;
    var normal: vec3f;
    var ref_lam = vec3f(0.0);

    if (is_curved) {
        var fv: vec3u;
        if (element.np == 4u) {
            fv = TET_FACES[info.faceId];
        } else if (element.np == 5u) {
            fv = PYRA_FACES[info.faceId];
        } else if (element.np == 6u) {
            fv = PRISM_FACES[info.faceId];
        } else {
            fv = HEX_FACES[info.faceId];
        }
        let R0 = nodeRef(element.np, fv[0]);
        let R1 = nodeRef(element.np, fv[1]);
        let R2 = nodeRef(element.np, fv[2]);

        let lam = (1.0 - u - v) * R0 + u * R1 + v * R2;
        ref_lam = lam;

        let result = evalTrueMapGrad(element.np, curved_coeff_offset, lam);

        position = result[0];
        let dlam_du = R1 - R0;
        let dlam_dv = R2 - R0;
        let t1 = result[1] * dlam_du.x + result[2] * dlam_du.y + result[3] * dlam_du.z;
        let t2 = result[1] * dlam_dv.x + result[2] * dlam_dv.y + result[3] * dlam_dv.z;
        normal = cross(t2, t1);
    } else {
        // Flat: linear interpolation of face vertex positions
        position = (1.0 - u - v) * face.p[0] + u * face.p[1] + v * face.p[2];
        normal = cross(face.p[2] - face.p[0], face.p[1] - face.p[0]);
        if (element.np == 4u) {
            let fv = TET_FACES[info.faceId];
            let R0f = NODE_REF[fv[0]]; let R1f = NODE_REF[fv[1]]; let R2f = NODE_REF[fv[2]];
            ref_lam = (1.0 - u - v) * R0f + u * R1f + v * R2f;
        }
    }

    // Apply shrink toward element center
    position = mix(center, position, u_mesh.shrink);

#ifdef SYMMETRY
    position = symApplyPosition(position, instanceId_);
    normal = symApplyNormal(normal, instanceId_);
#endif SYMMETRY

    let mapped_position = cameraMapPoint(position);
#ifdef FACET_CF
    // Map shader faceId to MtAE face index (MtAE face g = opposite local vertex g)
    const MTAE_FOR_SHADER = array<u32, 4>(3u, 2u, 0u, 1u);
    let faceIndex = info.elementId * 4u + MTAE_FOR_SHADER[info.faceId];

    // Transform (u,v) to extraction barycentric coords.
    // MtAE sorts face vertices by ascending global vertex index.
    // evalTrig bary = (lam.x, lam.y, 1-lam.x-lam.y).
    // Shader position = (1-u-v)*V_a + u*V_b + v*V_c  (TET_FACES[f] = a,b,c)
    // So wa=1-u-v, wb=u, wc=v.  We need xi=weight of min-global, eta=weight of mid-global.
    let fv = TET_FACES[info.faceId];
    let ga = element.p[fv[0]];
    let gb = element.p[fv[1]];
    let gc = element.p[fv[2]];
    let wa = 1.0 - u - v;
    let wb = u;
    let wc = v;
    var ext_lam: vec2f;
    if (ga <= gb && ga <= gc) {
        ext_lam = vec2f(wa, select(wc, wb, gb <= gc));
    } else if (gb <= gc) {
        ext_lam = vec2f(wb, select(wc, wa, ga <= gc));
    } else {
        ext_lam = vec2f(wc, select(wb, wa, ga <= gb));
    }
    return MeshFragmentInput(mapped_position, position, normal, instanceId, element.index, vec3f(ext_lam, 0.0), faceIndex);
#else FACET_CF
    return MeshFragmentInput(mapped_position, position, normal, instanceId, element.index, ref_lam, info.elementId);
#endif FACET_CF
}

@fragment
fn fragment_main(input: MeshFragmentInput) -> @location(0) vec4<f32>
{
  let color = getColor(f32(input.index));
  if(color.a < 0.01) {
    discard;
  }
  return lightCalcColor(input.p, input.n, applyHighlight(color, input.id, input.index));
}

#ifdef FACET_CF
@group(0) @binding(81) var<storage> u_facet_values : array<f32>;

@fragment
fn fragment_facet_cf(input: MeshFragmentInput) -> @location(0) vec4<f32>
{
    checkClipping(input.p);
    let faceIndex = input.elementId;
    let value = evalTrig(&u_facet_values, faceIndex, u_function_component, input.lam.xy);
    let color = getColor(value);
    if(color.a < 0.01) {
        discard;
    }
    return lightCalcColor(input.p, -input.n, color);
}
#endif FACET_CF

#ifdef SELECT_PIPELINE
@fragment fn select3dElement(
    input: MeshFragmentInput
) -> @location(0) vec4<u32> {
    checkClipping(input.p);
    let color = getColor(f32(input.index));
    if(color.a < 0.01) {
      discard;
    }
    return vec4<u32>(@RENDER_OBJECT_ID@, bitcast<u32>(input.fragPosition.z), input.id, input.index);
}
#endif SELECT_PIPELINE
