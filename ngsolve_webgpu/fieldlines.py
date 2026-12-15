"""Fieldlines of 3d vector fields, traced on the GPU.

A particle is (virtual tet, barycentric coordinates). The ODE is integrated in
barycentric coordinates on the Bernstein polynomial of the function data
(binding 13) with RK4 and an embedded third order error estimate. Steps are cut
at the faces of the tet, the particle is handed to the neighbour through a link
table built here. See FIELDLINES_GPU_CONCEPT.md.
"""

import ctypes as ct
import math

import netgen.meshing
import numpy as np
from webgpu.clipping import Clipping
from webgpu.colormap import Colormap
from webgpu.renderer import Renderer, RenderOptions
from webgpu.uniforms import UniformBase
from webgpu.utils import (
    BufferBinding,
    buffer_from_array,
    create_buffer,
    preprocess_shader_code,
    read_buffer,
    read_shader_file,
)
from webgpu.webgpu_api import BufferUsage, PrimitiveTopology

from .cf import ComplexSettings, FunctionData
from .mesh import POINTINDEX_BASE, MeshData
from .mesh import Binding as MeshBinding

BOUNDARY = 0xFFFFFFFF
RECORD_BIT = 0x80000000

# status codes, see shaders/fieldlines/common.wgsl
STATUS = {
    0: "RUN",
    1: "LENGTH",
    2: "POINTS",
    3: "BOUNDARY",
    4: "STAGNATION",
    5: "NAN",
    6: "UNDEFINED",
    7: "WALK_FAIL",
    8: "INVALID",
}

# sub-tets of the split elements, same as PYRAMID_TETS, PRISM_TETS, HEX_TETS in mesh/utils.wgsl
SUBTETS = {
    4: [(0, 1, 2, 3)],
    5: [(1, 3, 4, 0), (1, 3, 4, 2)],
    6: [(0, 1, 5, 2), (5, 1, 4, 0), (3, 4, 0, 5)],
    8: [(1, 3, 4, 0), (7, 6, 2, 5), (5, 7, 1, 4), (7, 2, 3, 1), (4, 3, 7, 1), (5, 2, 7, 1)],
}
QUADS = {
    5: [(0, 1, 2, 3)],
    6: [(0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
    8: [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
}
# local vertices of the face opposite to local vertex k
TET_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


class VirtualTets:
    """Virtual tets in the order of getTetrahedron (mesh/utils.wgsl): first sub-tet of
    every element, then the extra sub-tets of pyramids, prisms and hexes."""

    def __init__(self, ngmesh):
        els = ngmesh.Elements3D().NumPy()
        nps = els["np"] if "np" in els.dtype.names else netgen.meshing.ElementNP[els["type"]]
        nps = np.where(nps == 10, 4, nps)
        n = len(els)
        nodes = els["nodes"].astype(np.int64) - POINTINDEX_BASE
        vt_el = [np.arange(n)]
        vt_sub = [np.zeros(n, np.int64)]
        for npv, nsub in ((5, 1), (6, 2), (8, 5)):
            ids = np.flatnonzero(nps == npv)
            vt_el.append(np.repeat(ids, nsub))
            vt_sub.append(np.tile(np.arange(1, nsub + 1), len(ids)))
        self.el = np.concatenate(vt_el)
        self.sub = np.concatenate(vt_sub)
        self.el_np = nps
        loc = np.empty((len(self.el), 4), np.int64)
        for npv, tab in SUBTETS.items():
            m = nps[self.el] == npv
            loc[m] = np.asarray(tab)[self.sub[m]]
        self.loc = loc
        self.vertices = np.take_along_axis(nodes[self.el], loc, axis=1)
        self.material = (els["index"].astype(np.int64) - 1)[self.el]
        self.points = np.array(ngmesh.Coordinates(), dtype=np.float64)

    def __len__(self):
        return len(self.el)

    def corners(self):
        return self.points[self.vertices]

    def volumes(self):
        P = self.corners()
        M = P[:, :3] - P[:, 3:4]
        return np.abs(np.linalg.det(M)) / 6


def build_links(vt: VirtualTets):
    """links[4*T+k] for the face opposite local vertex k: the neighbour virtual tet,
    BOUNDARY, or RECORD_BIT|r for a quad face split with different diagonals. Record r at
    links[4*n_vt + 6*r : +6] holds the two virtual tets on the other side and the global
    vertices of the quad in cyclic order."""
    n_vt = len(vt)
    F = vt.vertices[:, TET_FACES].reshape(-1, 3)
    key = np.sort(F, axis=1)
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    eq = np.all(ks[1:] == ks[:-1], axis=1)
    if np.any(eq[1:] & eq[:-1]):
        raise ValueError("face shared by more than two tets")
    links = np.full(len(key), BOUNDARY, np.uint64)
    i, j = order[:-1][eq], order[1:][eq]
    links[i] = j // 4
    links[j] = i // 4

    # unmatched faces on a quad of a split element
    unmatched = np.flatnonzero(links == BOUNDARY)
    face_vt = unmatched // 4
    face_loc = vt.loc[face_vt][np.arange(len(unmatched))[:, None], TET_FACES[unmatched % 4]]
    el_np = vt.el_np[vt.el[face_vt]]
    quad_key = np.full((len(unmatched), 4), -1, np.int64)
    quad_cyc = np.full((len(unmatched), 4), -1, np.int64)
    nodes = None
    for npv, quads in QUADS.items():
        m = el_np == npv
        if not np.any(m):
            continue
        for q in quads:
            inq = m & np.all(np.isin(face_loc, q), axis=1)
            if np.any(inq):
                rows = np.flatnonzero(inq)
                if nodes is None:
                    nodes = _element_nodes(vt)
                quad_cyc[rows] = nodes[vt.el[face_vt[rows]]][:, q]
                quad_key[rows] = np.sort(quad_cyc[rows], axis=1)
    records = []
    onquad = np.flatnonzero(quad_key[:, 0] >= 0)
    if len(onquad):
        _, group = np.unique(quad_key[onquad], axis=0, return_inverse=True)
        group = group.reshape(-1)
        for g in range(group.max() + 1):
            members = onquad[group == g]
            els = vt.el[face_vt[members]]
            if len(np.unique(els)) != 2:
                continue  # boundary quad
            cyc = quad_cyc[members[0]]
            for m in members:
                other = face_vt[members[els != vt.el[face_vt[m]]]]
                if len(other) != 2:
                    continue
                links[unmatched[m]] = RECORD_BIT | len(records)
                records.append(np.concatenate([other, cyc]))
    out = links.astype(np.uint32)
    if records:
        out = np.concatenate([out, np.array(records, np.uint32).reshape(-1)])
    assert len(out) >= 4 * n_vt
    return out


def _element_nodes(vt: VirtualTets):
    # parent element nodes, padded to 8 (0-based)
    nmax = vt.loc.max() + 1
    nodes = np.full((vt.el.max() + 1, max(8, nmax)), -1, np.int64)
    nodes[vt.el[:, None], vt.loc] = vt.vertices
    return nodes


def _multinomials(p):
    f = math.factorial
    out = []
    for d in range(p + 1):
        for c in range(p + 1 - d):
            for b in range(p + 1 - c - d):
                a = p - b - c - d
                out.append(f(p) / (f(a) * f(b) * f(c) * f(d)))
    return np.array(out)


def _exponents(p):
    out = []
    for d in range(p + 1):
        for c in range(p + 1 - d):
            for b in range(p + 1 - c - d):
                out.append((p - b - c - d, b, c, d))
    return np.array(out)


def coefficients(data_3d, n_vt, phase=None):
    """Bernstein coefficients (n_vt, ndof, 3) of binding 13 (real part, or Re(z e^{i phase}))
    and the coefficient norms for seeding (|z| for complex data)."""
    ncomp, order, is_complex = int(data_3d[0]), int(data_3d[1]), int(data_3d[2])
    ndof = (order + 1) * (order + 2) * (order + 3) // 6
    stride = ncomp * (1 + is_complex)
    c = np.asarray(data_3d[3 : 3 + n_vt * ndof * stride], dtype=np.float64).reshape(n_vt, ndof, stride)
    if is_complex:
        re, im = c[..., 0::2], c[..., 1::2]
        norm = np.sqrt((re**2 + im**2).sum(-1))
        phase = phase or 0.0
        c = re * math.cos(phase) - im * math.sin(phase)
    else:
        norm = np.linalg.norm(c, axis=-1)
    return c, norm, order


def eval_bernstein(c, order, lam):
    """c: (n, ndof, 3), lam: (n, 4) -> (n, 3)"""
    e = _exponents(order)
    basis = _multinomials(order)[None, :] * np.prod(lam[:, None, :] ** e[None], axis=-1)
    return np.einsum("nj,njk->nk", basis, c)


def sample_seeds(vt: VirtualTets, data_3d, num, rng, seeding="magnitude", materials=None):
    """num seeds (T, lambda) uniform in the volume or with density proportional to |v|."""
    c, norm, order = coefficients(data_3d, len(vt))
    m = norm.max(axis=1)
    weight = vt.volumes()
    if materials is not None:
        weight = weight * materials[vt.material]
    if seeding == "magnitude":
        weight = weight * m
    elif seeding != "uniform":
        raise ValueError(f"unknown seeding {seeding}")
    total = weight.sum()
    if total <= 0:
        return np.zeros(0, np.int64), np.zeros((0, 4))
    cdf = np.cumsum(weight) / total
    tets, lams = [], []
    n_found = 0
    for _ in range(64):
        n = max(2 * (num - n_found), 16)
        T = np.minimum(np.searchsorted(cdf, rng.random(n), side="right"), len(cdf) - 1)
        lam = -np.log(rng.random((n, 4)))
        lam /= lam.sum(axis=1, keepdims=True)
        if seeding == "magnitude":
            if data_3d[2]:
                cc, _, _ = coefficients(data_3d, len(vt), math.pi / 2)
                vabs = np.sqrt(
                    np.linalg.norm(eval_bernstein(c[T], order, lam), axis=1) ** 2
                    + np.linalg.norm(eval_bernstein(cc[T], order, lam), axis=1) ** 2
                )
            else:
                vabs = np.linalg.norm(eval_bernstein(c[T], order, lam), axis=1)
            keep = rng.random(n) * m[T] < vabs
            T, lam = T[keep], lam[keep]
        tets.append(T)
        lams.append(lam)
        n_found += len(T)
        if n_found >= num:
            break
    return np.concatenate(tets)[:num], np.concatenate(lams)[:num]


def locate_points(vt: VirtualTets, ngs_mesh, points):
    """(T, lambda) of physical points, straight geometry."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    mps = ngs_mesh(points[:, 0], points[:, 1], points[:, 2])
    nrs = np.asarray(mps["nr"])
    P = vt.corners()
    tets, lams = [], []
    for x, nr in zip(points, nrs):
        if nr < 0:
            continue
        cand = np.flatnonzero(vt.el == nr)
        best, best_lam = None, None
        for T in cand:
            M = (P[T, :3] - P[T, 3]).T
            l3 = np.linalg.solve(M, x - P[T, 3])
            lam = np.append(l3, 1 - l3.sum())
            if best is None or lam.min() > best_lam.min():
                best, best_lam = T, lam
        tets.append(best)
        lams.append(np.clip(best_lam, 0, None) / np.clip(best_lam, 0, None).sum())
    return np.array(tets, np.int64), np.array(lams).reshape(-1, 4)


class FieldLineUniforms(UniformBase):
    _binding = 70
    _fields_ = [
        ("n_lines", ct.c_uint32),
        ("max_points", ct.c_uint32),
        ("steps", ct.c_uint32),
        ("direction", ct.c_int32),
        ("max_length", ct.c_float),
        ("tol", ct.c_float),
        ("ds_out", ct.c_float),
        ("c_el", ct.c_float),
        ("v_scale", ct.c_float),
        ("eps_v", ct.c_float),
        ("center", ct.c_uint32),
        ("n_vt", ct.c_uint32),
        ("diag", ct.c_float),
        ("padding0", ct.c_float),
        ("padding1", ct.c_float),
        ("padding2", ct.c_float),
    ]


class FieldLineRenderUniforms(UniformBase):
    _binding = 75
    _fields_ = [
        ("radius", ct.c_float),
        ("padding0", ct.c_float),
        ("padding1", ct.c_float),
        ("padding2", ct.c_float),
    ]


class FieldLines(Renderer):
    """Fieldlines of a 3d vector field, integrated on the GPU.

    mesh: the mesh, or a volume region (seeds only there).
    length, thickness and tolerance are relative to the bounding box diagonal.
    direction: 0 both directions, 1 forward, -1 backward.
    seeding: "magnitude" (density proportional to |v|) or "uniform".
    start_points: seed points instead of random seeds.
    Curved elements use their true map. Tracing runs in the JS render engine
    (live and exported scenes), not in the legacy Python render path. For 2d
    meshes use FieldLinesCPU.
    """

    vertex_entry_point = "fieldlines_vertex"
    fragment_entry_point = "fieldlines_fragment"
    select_entry_point = None
    topology = PrimitiveTopology.triangle_strip

    def __init__(
        self,
        cf,
        mesh=None,
        num_lines=100,
        length=0.5,
        max_points_per_line=500,
        thickness=0.0015,
        tolerance=0.0005,
        direction=0,
        colormap=None,
        clipping=None,
        seed=None,
        *,
        start_region=None,
        start_points=None,
        seeding="magnitude",
        order=2,
        function_data: FunctionData = None,
        steps_per_dispatch=64,
    ):
        super().__init__(label="FieldLines")
        if mesh is not None and not hasattr(mesh, "ngmesh"):
            start_region = mesh if start_region is None else start_region
            mesh = mesh.mesh
        if function_data is None:
            if mesh.dim != 3 or cf.dim != 3:
                raise ValueError("FieldLines needs a 3d mesh and a 3d vector field, use FieldLinesCPU")
            function_data = FunctionData(MeshData(mesh), cf, order=order)
        self.data = function_data
        self.data.need_3d = True
        self.start_region = start_region
        self.start_points = start_points
        self.seeding = seeding
        self.seed = seed
        self.num_lines = num_lines
        self.length = length
        self.max_points_per_line = max_points_per_line
        self.thickness = thickness
        self.tolerance = tolerance
        self.direction = direction
        self.steps_per_dispatch = steps_per_dispatch
        self.gpu_objects.colormap = colormap or Colormap()
        self.gpu_objects.clipping = clipping or Clipping()
        self.gpu_objects.complex_settings = ComplexSettings()
        self.uniforms = FieldLineUniforms()
        self.render_uniforms = FieldLineRenderUniforms()
        self._vt = None
        self._vt_key = None
        self._links = None
        self._seed_key = None
        self._seeds = None
        self._state = None
        self._points = None
        self._n_seeds = 0
        self._generation = 0
        self._buffer_key = None
        self.n_dispatches = 1

    @property
    def colormap(self):
        return self.gpu_objects.colormap

    def get_bounding_box(self):
        return self.data.get_bounding_box()

    def _update_mesh_data(self):
        mb = self.data.mesh_data.mesh_buffers
        if mb.el3d_bitarray is not None:
            raise NotImplementedError("FieldLines: el3d_bitarray is not supported")
        key = (id(mb.mesh), getattr(mb.mesh, "_timestamp", None), mb._timestamp if hasattr(mb, "_timestamp") else None)
        if self._vt is None or key != self._vt_key:
            self._vt = VirtualTets(mb.mesh)
            self._links = buffer_from_array(build_links(self._vt), label="fieldline_links", reuse=self._links)
            self._vt_key = key
            self._seed_key = None
            vol = self._vt.volumes()
            self._h_mesh = float(np.quantile(np.cbrt(6 * vol), 0.1)) if len(vol) else 1.0

    def _update_seeds(self):
        data_3d = self.data.data_3d
        key = (self._vt_key, self.data._timestamp, self.num_lines, self.seed, self.seeding,
               id(self.start_points), id(self.start_region))
        if key == self._seed_key:
            return
        rng = np.random.default_rng(self.seed)
        if self.start_points is not None:
            T, lam = locate_points(self._vt, self.data.mesh_data.ngs_mesh, self.start_points)
        else:
            materials = None
            if self.start_region is not None and hasattr(self.start_region, "Mask"):
                materials = np.array(self.start_region.Mask(), dtype=float)
            T, lam = sample_seeds(self._vt, data_3d, self.num_lines, rng, self.seeding, materials)
        seeds = np.zeros((max(len(T), 1), 4), np.float32)
        seeds[: len(T), 0] = (T + 1).astype(np.uint32).view(np.float32)
        seeds[: len(T), 1:] = lam[:, :3]
        self._n_seeds = len(T)
        self._seeds = buffer_from_array(seeds, label="fieldline_seeds", reuse=self._seeds)
        self._seed_key = key

    def update(self, options: RenderOptions):
        self.data.update(options)
        self.data.get_buffers()
        data_3d = self.data.data_3d
        if data_3d is None or int(data_3d[0]) != 3:
            self.active = False
            return
        self._update_mesh_data()
        self._update_seeds()
        n_lines = max(self._n_seeds, 1)
        M = max(int(self.max_points_per_line), 4)
        state_size = 2 * n_lines * 64
        points_size = n_lines * M * 32
        usage = BufferUsage.STORAGE | BufferUsage.COPY_DST | BufferUsage.COPY_SRC
        if self._state is None or self._state.size < state_size:
            self._state = create_buffer(state_size, usage=usage, label="fieldline_state")
        if self._points is None or self._points.size < points_size:
            self._points = create_buffer(points_size, usage=usage, label="fieldline_points")

        bbox = self.get_bounding_box()
        diag = float(np.linalg.norm(np.array(bbox[1]) - np.array(bbox[0])))
        L = self.length * diag
        if self.direction == 0:
            L /= 2
            center = M // 2
            cap = min(center, M - 1 - center)
        elif self.direction > 0:
            center, cap = 0, M - 1
        else:
            center, cap = M - 1, M - 1
        u = self.uniforms
        u.n_lines = self._n_seeds
        u.max_points = M
        u.steps = self.steps_per_dispatch
        u.direction = int(np.sign(self.direction))
        u.max_length = L
        u.tol = max(self.tolerance * diag, 1e-6 * diag)
        u.ds_out = L / max(cap - 1, 1)
        u.c_el = 0.3
        _, norm, order = coefficients(data_3d, len(self._vt))
        u.v_scale = float(norm.max()) if norm.size else 1.0
        u.eps_v = 1e-6
        u.center = center
        u.n_vt = len(self._vt)
        u.diag = diag
        u.update_buffer()
        attempts = 2 * (1 + 1 / u.c_el) * L / max(self._h_mesh, 1e-30) + 2 * cap
        self.n_dispatches = int(min(max(math.ceil(attempts / self.steps_per_dispatch), 2), 64))

        ru = self.render_uniforms
        ru.radius = self.thickness * diag
        ru.update_buffer()

        if self.gpu_objects.colormap.autoscale:
            self.gpu_objects.colormap.widen_range(
                float(self.data.minval[0]), float(self.data.maxval[0]), timestamp=options.timestamp
            )
        self.gpu_objects.complex_settings.update(options)

        self._order = order
        self.shader_defines = self.data.mesh_data.get_shader_defines() | {
            "FL_ORDER": order,
            "FL_MULTINOMIALS": ", ".join(f"{m:.1f}" for m in _multinomials(order)),
        }
        buffer_key = (id(self._state), id(self._points), id(self._seeds), id(self._links),
                      id(self.data.gpu_3d), order, self.n_dispatches)
        if buffer_key != self._buffer_key:
            self._generation += 1
            self._buffer_key = buffer_key
        self.n_vertices = 2 * M
        self.n_instances = n_lines

    def get_shader_code(self):
        return read_shader_file("ngsolve/fieldlines/render.wgsl")

    def get_bindings(self):
        return [
            *self.gpu_objects.colormap.get_bindings(),
            *self.gpu_objects.clipping.get_bindings(),
            *self.uniforms.get_bindings(),
            *self.render_uniforms.get_bindings(),
            BufferBinding(72, self._state),
            BufferBinding(73, self._points),
        ]

    def get_compute_bindings(self):
        return [
            BufferBinding(MeshBinding.MESH_DATA, self.data.mesh_data.gpu_data),
            BufferBinding(13, self.data.gpu_3d),
            *self.gpu_objects.complex_settings.get_bindings(),
            *self.uniforms.get_bindings(),
            BufferBinding(130, self._links),
            BufferBinding(71, self._seeds),
            BufferBinding(72, self._state, read_only=False),
            BufferBinding(73, self._points, read_only=False),
        ]

    def get_export_compute_passes(self, options, buffer_registry):
        import dataclasses

        from webgpu.export.format import ExportComputePass

        shader = preprocess_shader_code(
            read_shader_file("ngsolve/fieldlines/trace.wgsl"), defines=self.shader_defines
        )
        binding_map = buffer_registry.register_bindings(self.get_compute_bindings())
        if hasattr(buffer_registry, "mark_scratch"):
            # recomputed in the browser, no need to export the data
            buffer_registry.mark_scratch(self._state)
            buffer_registry.mark_scratch(self._points)
        triggers = [
            buffer_registry.get_id(self.uniforms._buffer),
            buffer_registry.get_id(self._seeds),
            buffer_registry.get_id(self.data.gpu_3d),
            buffer_registry.get_id(self.gpu_objects.complex_settings.uniform._buffer),
        ]
        groups = [math.ceil(2 * max(self._n_seeds, 1) / 64), 1, 1]
        prefix = f"fl_{self._id}_{self._generation}"

        def make(name, entry_point, trigger, workgroups=groups, **kw):
            return ExportComputePass(id=f"{prefix}_{name}", shader=shader, bindings=binding_map,
                                     workgroups=workgroups, triggers=trigger, reset_buffers=[],
                                     entry_point=entry_point, **kw)

        passes = [make("init", "init", triggers)]
        # the trace is split into short dispatches (GPU watchdog)
        if "repeat" in {f.name for f in dataclasses.fields(ExportComputePass)}:
            passes.append(make("trace", "trace", [passes[-1].id], repeat=self.n_dispatches))
        else:
            for r in range(self.n_dispatches):
                passes.append(make(f"trace{r}", "trace", [passes[-1].id]))
        n_points = max(self._n_seeds, 1) * self.uniforms.max_points
        passes.append(make("positions", "positions", [passes[-1].id],
                           workgroups=[min(math.ceil(n_points / 256), 4096), 1, 1]))
        return passes

    def get_export_interactions(self, options, buffer_registry):
        from webgpu.export.gui import Slider, Target, Write, gui_interaction

        out = list(super().get_export_interactions(options, buffer_registry))
        try:
            fl_id = buffer_registry.get_id(self.uniforms._buffer)
            r_id = buffer_registry.get_id(self.render_uniforms._buffer)
        except KeyError:
            return out

        def target(buf_id, struct, field, dtype="f32"):
            return Target(buf_id, offset=getattr(struct, field).offset, dtype=dtype)

        R, U = FieldLineRenderUniforms, FieldLineUniforms
        u = self.uniforms
        diag = u.diag
        half = 0.5 if u.direction == 0 else 1.0
        n_ds = max(u.max_length / u.ds_out, 1.0)
        controls = [
            Slider(var="fl_length", name="Length", default=float(self.length), min=0.01, max=4.0, step=0.01),
            Slider(var="fl_thickness", name="Thickness", default=float(self.thickness), min=0.0002, max=0.02, step=0.0002),
        ]
        writes = [
            Write(targets=[target(fl_id, U, "max_length")], expr=f"fl_length * {diag * half!r}", trigger="fl_length"),
            Write(targets=[target(fl_id, U, "ds_out")], expr=f"fl_length * {diag * half / n_ds!r}", trigger="fl_length"),
            Write(targets=[target(r_id, R, "radius")], expr=f"fl_thickness * {diag!r}", trigger="fl_thickness"),
        ]
        cs = self.gpu_objects.complex_settings
        if self.data.cf.is_complex and cs.uniform is not None and cs.uniform._buffer is not None:
            try:
                c_id = buffer_registry.get_id(cs.uniform._buffer)
            except KeyError:
                c_id = None
            if c_id is not None:
                controls += [
                    Slider(var="fl_phase", name="Phase", default=float(cs.phase), min=0.0, max=6.283, step=0.01),
                ]
                writes += [
                    Write(targets=[Target(c_id, offset=4, dtype="f32")], expr="fl_phase", trigger="fl_phase"),
                ]
        out.append(gui_interaction("Fieldlines", controls, writes, open=True))
        return out

    def read_lines(self):
        """Traced lines as a list of dicts (points, values, s, t, status), for tests and debugging."""
        M = self.uniforms.max_points
        n = self._n_seeds
        state = np.frombuffer(read_buffer(self._state), dtype=np.uint32)[: 2 * n * 16].reshape(-1, 16)
        pts = np.frombuffer(read_buffer(self._points), dtype=np.float32)[: n * M * 8].reshape(n, M, 8)
        c = self.uniforms.center
        lines = []
        for i in range(n):
            sf, sb = state[2 * i], state[2 * i + 1]
            nf = sf[8] if sf[9] != 8 else 0
            nb = sb[8] if sb[9] != 8 else 0
            if sf[9] == 8 and sb[9] == 8:
                lines.append(None)
                continue
            p = pts[i, c - nb : c + nf + 1]
            lines.append(dict(
                points=p[:, :3].astype(np.float64),
                values=p[:, 3].astype(np.float64),
                s=p[:, 4].astype(np.float64),
                t=p[:, 5].astype(np.float64),
                status=(STATUS[int(sf[9])], STATUS[int(sb[9])]),
            ))
        return lines
