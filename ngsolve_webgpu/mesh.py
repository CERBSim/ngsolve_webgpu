from enum import Enum

import netgen.meshing
import typing
import numpy as np
import threading
import warnings
import weakref

from webgpu.clipping import Clipping
from webgpu.font import Font
from webgpu.renderer import Renderer, RenderOptions, check_timestamp
from webgpu.colormap import Colormap

from .pick import RegionSelection

if typing.TYPE_CHECKING:
    import netgen.meshing
    import ngsolve


# from webgpu.uniforms import Binding
from webgpu.uniforms import UniformBase, ct
from webgpu.utils import (
    BufferBinding,
    UniformBinding,
    buffer_from_array,
    get_device,
    read_shader_file,
    uniform_from_array,
    write_array_to_buffer,
    Lock,
)
from webgpu.webgpu_api import *

POINTINDEX_BASE = getattr(netgen.meshing.PointId, "base", 1)


# reference vertex coordinates of pyramid, prism, hex (NGSolve numbering)
_REF_VERTICES = {
    5: np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1)], dtype=float),
    6: np.array([(1, 0, 0), (0, 1, 0), (0, 0, 0), (1, 0, 1), (0, 1, 1), (0, 0, 1)], dtype=float),
    8: np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                 (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], dtype=float),
}


def _p1_shapes(nv, ref):
    """Vertex shape functions of the uncurved element map with nv vertices at reference
    points ref (..., 3)."""
    x, y, z = ref[..., 0], ref[..., 1], ref[..., 2]
    if nv == 4:
        return np.stack([x, y, z, 1 - x - y - z], axis=-1)
    if nv == 6:
        lam = [x, y, 1 - x - y]
        return np.stack([l * (1 - z) for l in lam] + [l * z for l in lam], axis=-1)
    if nv == 8:
        return np.stack([(1-x)*(1-y)*(1-z), x*(1-y)*(1-z), x*y*(1-z), (1-x)*y*(1-z),
                         (1-x)*(1-y)*z, x*(1-y)*z, x*y*z, (1-x)*y*z], axis=-1)
    # pyramid, as in netgen
    noz = np.where(z == 1, 1e-10, 1 - z)
    xi, eta = x / noz, y / noz
    return np.stack([(1-xi)*(1-eta)*noz, xi*(1-eta)*noz, xi*eta*noz, (1-xi)*eta*noz, z], axis=-1)


def _true_map_mask(els, coords, curve_order):
    """Elements the shaders draw with their true map: the curved ones of a curved mesh
    and all non-affine pyramids, prisms and hexes."""
    from .cf import apply_blockwise
    nps = els["np"] if "np" in els.dtype.names else netgen.meshing.ElementNP[els["type"]]
    mask = np.zeros(len(els), dtype=bool)
    if curve_order > 1:
        mask |= els["curved"].astype(bool) & np.isin(nps, (4, 5, 6, 8))
    coords = np.asarray(coords)
    for nv, ref in _REF_VERTICES.items():
        ids = np.flatnonzero(nps == nv)
        if len(ids) == 0:
            continue
        verts = coords[els["nodes"][ids, :nv].astype(np.int64) - POINTINDEX_BASE]
        # residual of the best affine fit of the vertices
        A = np.hstack([ref, np.ones((nv, 1))])
        res = apply_blockwise(np.eye(nv) - A @ np.linalg.pinv(A), verts)
        size = np.linalg.norm(verts.max(axis=1) - verts.min(axis=1), axis=-1)
        mask[ids] |= np.abs(res).max(axis=(1, 2)) > 1e-8 * size
    return mask


class Binding:
    """Binding numbers for uniforms in shader code in uniforms.wgsl"""

    MESH_DATA = 110
    MESH_GEOMETRY = 111
    SUBDIVISION = 15
    DEFORMATION_VALUES = 16
    DEFORMATION_SCALE = 17
    DEFORMATION_3D_VALUES = 18

    MESH = 20

    LINE_INTEGRAL_CONVOLUTION = 40
    LINE_INTEGRAL_CONVOLUTION_INPUT_TEXTURE = 41
    LINE_INTEGRAL_CONVOLUTION_OUTPUT_TEXTURE = 42


class _eltype:
    dim: int
    primitive_topology: PrimitiveTopology
    num_vertices_per_primitive: int

    def __init__(self, dim, primitive_topology, num_vertices_per_primitive):
        self.dim = dim
        self.primitive_topology = primitive_topology
        self.num_vertices_per_primitive = num_vertices_per_primitive


class ElType(Enum):
    POINT = _eltype(0, PrimitiveTopology.point_list, 1)
    SEG = _eltype(1, PrimitiveTopology.line_list, 2)
    TRIG = _eltype(2, PrimitiveTopology.triangle_list, 3)
    QUAD = _eltype(2, PrimitiveTopology.triangle_list, 2 * 3)
    TET = _eltype(3, PrimitiveTopology.triangle_list, 4 * 3)
    HEX = _eltype(3, PrimitiveTopology.triangle_list, 6 * 2 * 3)
    PRISM = _eltype(3, PrimitiveTopology.triangle_list, 2 * 3 + 3 * 2 * 3)
    PYRAMID = _eltype(3, PrimitiveTopology.triangle_list, 4 + 2 * 3)

    @staticmethod
    def from_dim_np(dim: int, np: int):
        if dim == 2:
            if np == 3:
                return ElType.TRIG
            if np == 4:
                return ElType.QUAD
        if dim == 3:
            if np == 4:
                return ElType.TET
            if np == 8:
                return ElType.HEX
            if np == 6:
                return ElType.PRISM
            if np == 5:
                return ElType.PYRAMID
            if np == 10:
                return ElType.TET
        raise ValueError(f"Unsupported element type dim={dim} np={np}")


ElTypes2D = [ElType.TRIG, ElType.QUAD]
ElTypes3D = [ElType.TET, ElType.HEX, ElType.PRISM, ElType.PYRAMID]

class _MeshMetaData(ct.Structure):
    """Header of the per view "mesh" buffer (MeshData in mesh/utils.wgsl)."""
    _fields_ = [
        ("offset_2d_data", ct.c_uint32),
        ("offset_3d_data", ct.c_uint32),
        ("offset_map_2d", ct.c_uint32),
        ("offset_map_3d", ct.c_uint32),
        ("num_verts", ct.c_uint32),
        ("num_segments", ct.c_uint32),
        ("num_trigs", ct.c_uint32),
        ("num_quads", ct.c_uint32),
        ("num_tets", ct.c_uint32),
        ("num_pyramids", ct.c_uint32),
        ("num_prisms", ct.c_uint32),
        ("num_hexes", ct.c_uint32),
        ("is_curved", ct.c_uint32),
        ("num_curved_3d", ct.c_uint32),
    ]


class _MeshGeometryMetaData(ct.Structure):
    """Header of the shared "mesh_geometry" buffer (MeshGeometry in mesh/utils.wgsl)."""
    _fields_ = [
        ("offset_curvature_2d", ct.c_uint32),
        ("offset_curvature_3d", ct.c_uint32),
        ("num_3d_elements", ct.c_uint32),
        ("padding", ct.c_uint32),
    ]

_shared_mesh_buffers = weakref.WeakValueDictionary()


def shared_mesh_buffers(mesh):
    """The shared MeshBuffers of a mesh and of its regions."""
    ngmesh = getattr(mesh, "ngmesh", mesh)
    return [b for b in list(_shared_mesh_buffers.values()) if b.mesh is ngmesh]


def _curvature_3d(ngs_mesh, mesh, order):
    """Bernstein coefficients of the true map for the elements drawn with it
    (tet, hex, prism, pyramid), see _true_map_mask."""
    import ngsolve as ngs
    from .cf import (apply_blockwise, get_3d_intrules, vandermonde_3d,
                     vandermonde_hex, vandermonde_prism,
                     get_hex_intrule, get_prism_intrule, get_pyramid_intrule)

    els = mesh.Elements3D().NumPy()
    n_total = len(els)
    if n_total == 0:
        return None

    np_vals = (els["np"] if "np" in els.dtype.names
               else netgen.meshing.ElementNP[els["type"]])
    coords = np.array(mesh.Coordinates())
    true_map = _true_map_mask(els, coords, order)
    lookup = np.full(n_total, -1, dtype=np.int32)
    all_coeffs = []
    running_offset = 0

    cf = ngs.CF((ngs.x, ngs.y, ngs.z))
    region = ngs_mesh.Materials(".*")

    # pyramids: hex polynomial in the collapsed coordinates (x/(1-z), y/(1-z), z)
    for nv, et, rule, V_inv in (
        (4, ngs.ET.TET, get_3d_intrules(order)[ngs.ET.TET], vandermonde_3d(order)),
        (8, ngs.ET.HEX, get_hex_intrule(order), vandermonde_hex(order)),
        (6, ngs.ET.PRISM, get_prism_intrule(order), vandermonde_prism(order)),
        (5, ngs.ET.PYRAMID, get_pyramid_intrule(order), vandermonde_hex(order)),
    ):
        ids = np.flatnonzero(true_map & (np_vals == nv))
        if len(ids) == 0:
            continue
        ndof = len(rule)
        if order == 1:
            # the vertex map, exact and independent of PML transformations
            ref = np.array([ip.point for ip in rule])
            verts = coords[els["nodes"][ids, :nv].astype(np.int64) - POINTINDEX_BASE]
            pmat = apply_blockwise(_p1_shapes(nv, ref), verts)
        else:
            with ngs.TaskManager():
                pts = region.mesh.MapToAllElements({et: rule}, region)
                pmat = cf(pts).reshape(-1, ndof, 3)
            pmat = pmat[true_map[np_vals == nv]]
        coeffs = apply_blockwise(V_inv, pmat).astype(np.float32)
        lookup[ids] = running_offset + ndof * 3 * np.arange(len(ids))
        running_offset += ndof * 3 * len(ids)
        all_coeffs.append(coeffs.reshape(-1))

    n_curved = int(np.sum(lookup >= 0))
    header = np.array([order, n_curved], dtype=np.int32)
    if n_curved == 0:
        return np.concatenate([header, lookup])
    else:
        flat_coeffs = np.concatenate(all_coeffs).astype(np.float32).view(np.int32)
        return np.concatenate([header, lookup, flat_coeffs])


_mesh_stores = weakref.WeakValueDictionary()
_mesh_stores_lock = threading.Lock()


class MeshStore:
    """Data of one netgen mesh shared by all its views (MeshBuffers) in one GPU
    buffer: the vertices and the curvature of all surface and volume elements.
    Views reach it through maps from their elements to the global ones. The
    curvature order and the volume data only ever grow."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.lock = threading.RLock()
        self.order = 1
        self.need_3d = False
        self.data = None
        self.cpu_data = None
        self.gpu_data = None
        self._gpu_dirty = True

    @staticmethod
    def get(mesh):
        with _mesh_stores_lock:
            store = _mesh_stores.get(id(mesh))
            if store is None or store.mesh is not mesh:
                store = _mesh_stores[id(mesh)] = MeshStore(mesh)
            return store

    def update(self, order, need_3d, ngs_mesh):
        """The data for at least curvature *order* (and the volume elements)."""
        with self.lock:
            self.order = max(self.order, order)
            self.need_3d = self.need_3d or need_3d
            key = (self.mesh._timestamp, self.order, self.need_3d)
            if self.data is None or self.data.key != key:
                self._create_data(key, ngs_mesh)
            return self.data

    def _create_data(self, key, ngs_mesh):
        from types import SimpleNamespace

        mesh = self.mesh
        version = self.data.version + 1 if self.data is not None else 0
        d = SimpleNamespace(key=key, version=version, order=self.order)
        is_quad = netgen.meshing.ElementNP[mesh.Elements2D().NumPy()["type"]] == 4
        d.trig_rank = (np.cumsum(~is_quad) - 1).astype(np.uint32)
        d.quad_rank = (np.cumsum(is_quad) - 1).astype(np.uint32)
        d.n_trigs = int(np.count_nonzero(~is_quad))
        # after the elements: during live meshing all their vertices exist
        vertices = np.array(mesh.Coordinates(), dtype=np.float32)
        if vertices.shape[1] == 2:
            vertices = np.hstack((vertices, np.zeros((len(vertices), 1), dtype=np.float32)))
        d.vertices = vertices

        d.curvature_2d = None
        if self.order > 1:
            import ngsolve as ngs
            from .cf import evaluate_cf

            d.curvature_2d = evaluate_cf(ngs.CF((ngs.x, ngs.y, ngs.z)), ngs_mesh, self.order)[0]
        d.curvature_3d = d.true_map = None
        n_3d = len(mesh.Elements3D().NumPy()) if self.need_3d else 0
        if n_3d:
            d.curvature_3d = _curvature_3d(ngs_mesh, mesh, self.order)
            lookup = d.curvature_3d[2 : 2 + n_3d]
            d.true_map = lookup >= 0
            if not d.true_map.any():
                d.curvature_3d = None

        meta = _MeshGeometryMetaData()
        meta.num_3d_elements = n_3d
        parts = [vertices.ravel()]
        meta.offset_curvature_2d = meta.offset_curvature_3d = vertices.size
        if d.curvature_2d is not None:
            parts.append(d.curvature_2d)
            meta.offset_curvature_3d += len(d.curvature_2d)
        if d.curvature_3d is not None:
            parts.append(d.curvature_3d.view(np.float32))
        self.cpu_data = bytes(meta) + np.concatenate(parts).astype(np.float32).tobytes()
        self._gpu_dirty = True
        self.data = d

    def get_buffer(self):
        with self.lock:
            if self._gpu_dirty or self.gpu_data is None:
                self.gpu_data = buffer_from_array(
                    self.cpu_data, label="mesh_geometry", reuse=self.gpu_data
                )
                self._gpu_dirty = False
            return self.gpu_data


class _Curvature2d:
    """Order of the surface curvature data a view reads from its MeshStore."""

    def __init__(self, order):
        self.order = order


class MeshBuffers:
    """CPU/GPU buffers built from one mesh (element tables, curvature, the
    "mesh" storage buffer). Shared by all MeshData views on the same mesh;
    per-view state (deformation) lives on MeshData. subdivision, need_3d and
    the required eval order only ever grow, so all views can rely on the
    shared data."""

    num_elements: dict[str | ElType, int]
    elements: dict[str | ElType, np.ndarray]
    gpu_elements: dict[str | ElType, Buffer]

    el2d_bitarray = None
    el3d_bitarray = None
    mesh: "netgen.meshing.Mesh"
    curvature_data = None
    curvature_3d_data = None
    # always None, lets FunctionData treat MeshBuffers like a MeshData
    deformation_data = None
    
    cpu_data: bytes | None = None
    gpu_data: Buffer | None = None
    
    _reg_or_mesh = None
    _last_mesh_timestamp: int = -1
    _timestamp: float = -1
    _need_3d: bool = False
    _update_lock: Lock
    _gpu_dirty: bool = True

    def __init__(self, mesh, el2d_bitarray=None, el3d_bitarray=None):
        import netgen.meshing
        import webgpu.utils

        webgpu.utils.register_gpu_owner(self)
        self.on_region = False
        self.el2d_bitarray = el2d_bitarray
        self.el3d_bitarray = el3d_bitarray
        if isinstance(mesh, netgen.meshing.Mesh):
            self.mesh = mesh
        else:
            self._reg_or_mesh = mesh
            import ngsolve as ngs

            if isinstance(mesh, ngs.Region):
                self.on_region = True
                mesh = mesh.mesh
            self.mesh = mesh.ngmesh
        self.num_elements = {}
        self.elements = {}
        
        self.cpu_data = None
        self.gpu_data = None
        
        self.gpu_elements = {}
        self._subdivision = None
        self._extra_order = 1
        self._update_lock = threading.RLock()
        self._store = MeshStore.get(self.mesh)
        self._store_version = -1

    @staticmethod
    def get_shared(mesh, el2d_bitarray=None, el3d_bitarray=None):
        """Shared instance per mesh/region; filtered instances stay private."""
        if el2d_bitarray is not None or el3d_bitarray is not None:
            return MeshBuffers(mesh, el2d_bitarray, el3d_bitarray)
        import netgen.meshing

        ngmesh, region = mesh, ()
        if not isinstance(mesh, netgen.meshing.Mesh):
            import ngsolve as ngs

            if isinstance(mesh, ngs.Region):
                region = (repr(mesh.VB()), np.array(mesh.Mask(), dtype=bool).tobytes())
                ngmesh = mesh.mesh.ngmesh
            else:
                ngmesh = mesh.ngmesh
        # .ngmesh gives a new python object unless one is alive: ngmesh stays
        # alive here, so the instance holds this one and its id stays the key
        key = (id(ngmesh), *region)
        shared = _shared_mesh_buffers.get(key)
        if shared is None:
            shared = MeshBuffers(mesh)
            _shared_mesh_buffers[key] = shared
        return shared

    @property
    def subdivision(self):
        return self._subdivision

    @subdivision.setter
    def subdivision(self, value):
        if value is None:
            return
        if self._subdivision is not None and value <= self._subdivision:
            return
        self._subdivision = value
        self.set_needs_update()

    def require_order(self, order):
        """Views with deformation register their order here; curvature and
        auto-subdivision are derived from the max over all views."""
        if order > self._extra_order:
            self._extra_order = order
            self.set_needs_update()

    @property
    def reg_or_mesh(self):
        """The drawn object as given: an ``ngsolve.Region`` when drawing on a
        region, otherwise the ``Mesh``. Use this for region-aware code (element
        filtering, ``evaluate_cf``); use :attr:`ngs_mesh` when you need the
        whole ``Mesh``."""
        import ngsolve

        if self._reg_or_mesh is None:
            self._reg_or_mesh = ngsolve.Mesh(self.mesh)
        return self._reg_or_mesh

    @property
    def ngs_mesh(self):
        import ngsolve

        m = self.reg_or_mesh
        return m.mesh if isinstance(m, ngsolve.Region) else m

    # -- region and element info ---------------------------------------

    @property
    def dim(self):
        return self.mesh.dim

    @property
    def material_names(self):
        """Names of the codim-0 regions, indexed by material number - 1."""
        return list(self.ngs_mesh.GetMaterials())

    @property
    def boundary_names(self):
        """Names of the codim-1 regions, indexed by boundary number - 1."""
        return list(self.ngs_mesh.GetBoundaries())

    @property
    def boundary_adjacency(self):
        """Per boundary region of a 3D mesh the adjacent material numbers
        ``(domin, domout)``, 0 = none. Empty on 2D meshes."""
        if self.dim != 3:
            return []
        return [(fd.domin, fd.domout) for fd in self.mesh.FaceDescriptors()]

    def element_types(self):
        """Type names (``"TET"``, ``"PRISM"``, ``"TRIG"``, ...) of the codim-0
        elements of the whole mesh, in element order."""
        if getattr(self, "_element_types", None) is None:
            import ngsolve as ngs

            self._element_types = np.array(
                [el.type.name for el in self.ngs_mesh.Elements(ngs.VOL)]
            )
        return self._element_types

    def locate(self, point):
        """Mesh point at world coordinates *point*, None outside the mesh."""
        mesh = self.ngs_mesh
        try:
            mip = mesh(*[float(point[i]) for i in range(mesh.dim)])
        except Exception:
            return None
        return mip if mip.nr >= 0 else None

    @property
    def need_3d(self):
        return self._need_3d

    @need_3d.setter
    def need_3d(self, value: bool):
        # only grows: once any view needs 3d data we keep building it
        if not value or self._need_3d:
            return
        self._need_3d = True
        self.set_needs_update()

    def element_numbers(self, dim):
        """Numbers of the drawn 2D (``dim`` 2) or 3D elements among all of the
        mesh, None if all are drawn."""
        if dim == 3:
            numbers = None
            if self.el3d_bitarray is not None:
                numbers = np.flatnonzero(np.array(self.el3d_bitarray, dtype=bool))
            if self.on_region:
                # same elements as the CF evaluation on the region
                import ngsolve as ngs

                region = self.reg_or_mesh
                index = self.mesh.Elements3D().NumPy()["index"]
                if numbers is not None:
                    index = index[numbers]
                if region.VB() == ngs.VOL and region.mesh.dim == 3:
                    keep = np.isin(index, np.flatnonzero(region.Mask()) + 1)
                else:
                    keep = np.zeros(len(index), dtype=bool)
                numbers = (np.arange(len(keep)) if numbers is None else numbers)[keep]
            return numbers
        numbers = None
        if self.el2d_bitarray is not None:
            numbers = np.flatnonzero(np.array(self.el2d_bitarray, dtype=bool))
        if self.on_region:
            import ngsolve as ngs

            region = self.reg_or_mesh
            if region.VB() == ngs.VOL and region.mesh.dim == 3:
                region = region.Boundaries()
            index = self.mesh.Elements2D().NumPy()["index"]
            if numbers is not None:
                index = index[numbers]
            keep = np.isin(index, np.flatnonzero(region.Mask()) + 1)
            numbers = (np.arange(len(keep)) if numbers is None else numbers)[keep]
        return numbers

    def set_needs_update(self):
        """Update GPU data on next render call"""
        self._last_mesh_timestamp = -1
        self._timestamp = -1
        self._selection_bbox = None

    @property
    def needs_update(self):
        return (self._timestamp < 0 or self._last_mesh_timestamp != self.mesh._timestamp
                or self._store.data is None or self._store_version != self._store.data.version)

    @check_timestamp
    def update(self, options: RenderOptions):
        # prevent recursion
        self._timestamp = options.timestamp
        with self._update_lock:
            if self.needs_update:
                self._create_data()

    def _create_data(self):
        mesh = self.mesh
        self.num_elements = {eltype: 0 for eltype in ElType}
        self.elements = {}
        self.gpu_elements = {}

        # elements before the vertices (read by the store): during live meshing
        # all their vertices exist
        numbers = self.element_numbers(2)
        trigs = self._selected_elements(2)
        n = len(trigs)
        is_quad = netgen.meshing.ElementNP[trigs["type"]] == 4
        quad_rows = np.flatnonzero(is_quad).astype(np.int32)
        trig_rows = np.flatnonzero(~is_quad).astype(np.int32)
        nq = len(quad_rows)
        # rows: pi0, pi1, pi2, index; quads have -offset of (pi3, index) instead
        # of the index; instances: the trigs, then both halves of each quad
        rows = np.zeros((n, 4), dtype=np.int32)
        quad_data = np.zeros((nq, 2), dtype=np.int32)
        if n:
            rows[:, :3] = trigs["nodes"][:, :3] - POINTINDEX_BASE
            rows[:, 3] = trigs["index"] - 1
        if nq:
            quad_data[:, 0] = trigs["nodes"][quad_rows, 3] - POINTINDEX_BASE
            quad_data[:, 1] = rows[quad_rows, 3]
            rows[quad_rows, 3] = -(2 + nq + 4 * n + 2 * np.arange(nq, dtype=np.int32))
        data_2d = np.concatenate([np.array([n, nq], dtype=np.int32), rows.ravel(), quad_rows,
                                  quad_data.ravel(), trig_rows if nq else trig_rows[:0]])
        self.elements[ElType.TRIG] = data_2d
        self.num_elements[ElType.TRIG] = n + nq
        self.num_elements["quads"] = int(nq)

        try:
            curve_order = mesh.GetCurveOrder()
        except:
            curve_order = 1
            print("Mesh has no curve order, using 1, update NGSolve/Netgen to detect curved meshes")
        curve_order = max(curve_order, self._extra_order)
        store = self._store.update(curve_order, self.need_3d, self.ngs_mesh)
        self._store_version = store.version
        nv = len(store.vertices)
        self.num_elements["vertices"] = nv
        self.elements["vertices"] = store.vertices
        self.pmin = np.min(store.vertices, axis=0) if nv else np.zeros(3)
        self.pmax = np.max(store.vertices, axis=0) if nv else np.zeros(3)

        # local block (instance) -> global block of the surface curvature
        glob = np.arange(n) if numbers is None else numbers
        map_2d = np.concatenate([
            store.trig_rank[glob[trig_rows]],
            store.n_trigs + 2 * np.repeat(store.quad_rank[glob[quad_rows]], 2) + np.tile([0, 1], nq),
        ]).astype(np.uint32)

        data_3d = np.zeros(0, dtype=np.int32)
        map_3d = np.zeros(0, dtype=np.uint32)
        n_curved_all = 0
        if self.need_3d:
            numbers = self.element_numbers(3)
            els = self._selected_elements(3)
            els_np = netgen.meshing.ElementNP[els["type"]]
            map_3d = (np.arange(len(els)) if numbers is None else numbers).astype(np.uint32)
            for num_pts in (5, 6, 8):
                self.num_elements[ElType.from_dim_np(3, num_pts)] = int(np.count_nonzero(els_np == num_pts))
            self.num_elements[ElType.TET] = int(np.count_nonzero(np.isin(els_np, (4, 10))))

            els_data = np.zeros((len(els), 5), dtype=np.int32)
            if len(els):
                els_data[:, :4] = els["nodes"][:, :4] - POINTINDEX_BASE
                els_data[:, 4] = els["index"] - 1

            n_pyra = np.count_nonzero(els_np == 5)
            n_prims = np.count_nonzero(els_np == 6)
            n_hex = np.count_nonzero(els_np == 8)
            n_tets = len(els) - n_pyra - n_prims - n_hex

            # elements drawn with their true map, for instance layout
            true_map = (np.zeros(len(els), dtype=bool) if store.curvature_3d is None
                        else store.true_map[map_3d])
            curved_ids = [np.flatnonzero(true_map & (els_np == n)).astype(np.int32)
                          for n in (4, 8, 6, 5)]
            n_curved_all = sum(len(ids) for ids in curved_ids)
            rest_ids = np.flatnonzero(np.isin(els_np, (5, 6, 8))).astype(np.int32)

            # curved tets → curved hexes → curved prisms → curved pyramids → pyramids → prisms → hex
            element_numbers_sorted_by_type = np.concatenate([
                *curved_ids,
                rest_ids[els_np[rest_ids] == 5],
                rest_ids[els_np[rest_ids] == 6],
                rest_ids[els_np[rest_ids] == 8],
            ]).astype(np.int32)

            # pyramids, prisms, hexes: -offset of (np, index, extra vertices)
            sizes = els_np[rest_ids].astype(np.int64) - 2
            starts = np.cumsum(sizes) - sizes
            rest_data = np.zeros(int(sizes.sum()), dtype=np.int32)
            rest_data[starts] = els_np[rest_ids]
            rest_data[starts + 1] = els_data[rest_ids, 4]
            for k in range(4):
                sel = els_np[rest_ids] > 4 + k
                if not sel.any():
                    break
                rest_data[starts[sel] + 2 + k] = els["nodes"][rest_ids[sel], 4 + k] - POINTINDEX_BASE
            base_offset = 5 + len(els) * 5 + n_curved_all + len(rest_ids)
            els_data[rest_ids, 4] = -(base_offset + starts)

            metadata = np.array([len(els), n_tets, n_pyra, n_prims, n_hex], dtype=np.int32)
            data_3d = np.concatenate((metadata, els_data.ravel(), element_numbers_sorted_by_type, rest_data))
            self.elements[ElType.TET] = data_3d
            self.num_elements["faces"] = 4*len(els) + 4 * n_curved_all + 2 * n_pyra + 4 * n_prims + 8 * n_hex
            self.num_elements["tets"] = len(els) + n_pyra + 2 * n_prims + 5 * n_hex
            self.num_elements["n_3d_elements"] = len(els)

        self.curvature_data = None
        if curve_order > 1 and store.curvature_2d is not None:
            self.curvature_data = _Curvature2d(store.order)
        # sparse 3D curvature data for the elements drawn with their true map only
        self.curvature_3d_data = store.curvature_3d if n_curved_all > 0 else None
        if self._subdivision is None:
            order = curve_order
            if order > 3:
                subdiv = (order + 2) // 3 + 1
            elif order > 1 or self.curvature_3d_data is not None:
                subdiv = 3
            else:
                subdiv = 1
            self._subdivision = subdiv

        for key in self.num_elements:
            self.num_elements[key] = int(self.num_elements[key])

        meta = _MeshMetaData()
        meta.num_verts = nv
        meta.num_trigs = n
        meta.num_quads = nq
        if self.need_3d:
            meta.num_tets = self.num_elements[ElType.TET]
            meta.num_pyramids = self.num_elements[ElType.PYRAMID]
            meta.num_prisms = self.num_elements[ElType.PRISM]
            meta.num_hexes = self.num_elements[ElType.HEX]
        meta.offset_2d_data = 0
        meta.offset_3d_data = len(data_2d)
        meta.offset_map_2d = meta.offset_3d_data + len(data_3d)
        meta.offset_map_3d = meta.offset_map_2d + len(map_2d)
        # bit 0: 2D curvature data, bit 1: 3D curvature data
        meta.is_curved = ((0 if self.curvature_data is None else 1)
                          | (0 if self.curvature_3d_data is None else 2))
        meta.num_curved_3d = n_curved_all
        self.mesh_metadata = meta
        self.cpu_data = bytes(meta) + np.concatenate(
            [data_2d.view(np.uint32), data_3d.view(np.uint32), map_2d, map_3d]).tobytes()
        self._gpu_dirty = True
        self._last_mesh_timestamp = mesh._timestamp

    def _selected_elements(self, dim):
        els = (self.mesh.Elements2D() if dim == 2 else self.mesh.Elements3D()).NumPy()
        numbers = self.element_numbers(dim)
        return els if numbers is None else els[numbers]

    def get_bounding_box(self):
        pmin, pmax = self.mesh.bounding_box
        pmin, pmax = [pmin[0], pmin[1], pmin[2]], [pmax[0], pmax[1], pmax[2]]
        if not (self.on_region or self.el2d_bitarray is not None or self.el3d_bitarray is not None):
            return pmin, pmax
        if getattr(self, "_selection_bbox", None) is None:
            # vertices of the drawn elements only
            nodes = [els["nodes"][els["nodes"] >= POINTINDEX_BASE] for els in
                     (self._selected_elements(2), self._selected_elements(3))]
            nodes = np.unique(np.concatenate(nodes)) - POINTINDEX_BASE
            if len(nodes) == 0:
                return pmin, pmax
            pts = self.mesh.Coordinates()[nodes]
            pts = np.pad(pts, ((0, 0), (0, 3 - pts.shape[1])))
            self._selection_bbox = list(pts.min(axis=0)), list(pts.max(axis=0))
        return self._selection_bbox

    def get_buffers(self):
        with self._update_lock:
            if self._gpu_dirty:
                self.gpu_data = buffer_from_array(
                    self.cpu_data,
                    label="mesh",
                    reuse=self.gpu_data,
                )
                self._gpu_dirty = False
            if "subdivision" not in self.gpu_elements:
                self.gpu_elements["subdivision"] = uniform_from_array(
                    np.array([self.subdivision], dtype=np.uint32),
                    label="subdivision",
                    reuse=self.gpu_elements.get("subdivision", None),
                )

            result = self.gpu_elements.copy()
            result["mesh"] = self.gpu_data
            result["mesh_geometry"] = self._store.get_buffer()

        return result

    @property
    def geometry_gpu_data(self):
        return self._store.gpu_data


class MeshData:
    """Per-view handle on the shared MeshBuffers of a mesh. Geometry state
    (elements, curvature, subdivision, need_3d) is shared across all MeshData
    of the same mesh; deformation and its scale are individual per view."""

    _timestamp: float = -1

    def __init__(self, mesh, el2d_bitarray=None, el3d_bitarray=None):
        import webgpu.utils

        webgpu.utils.register_gpu_owner(self)
        self.mesh_buffers = MeshBuffers.get_shared(mesh, el2d_bitarray, el3d_bitarray)
        self._deformation_data = None
        self._deformation_scale = 1
        self._scale_buffer = None
        self._dummy_buffer = None
        self._timestamp = -1

    @property
    def deformation_data(self):
        return self._deformation_data

    @deformation_data.setter
    def deformation_data(self, value):
        if value is self._deformation_data:
            return
        self._deformation_data = value
        if value is not None:
            self.mesh_buffers.require_order(value.base_order)
        self._timestamp = -1

    @property
    def deformation_scale(self):
        return self._deformation_scale

    @deformation_scale.setter
    def deformation_scale(self, value):
        self._deformation_scale = value
        if self._scale_buffer is not None:
            get_device().queue.writeBuffer(
                self._scale_buffer,
                0,
                np.array([value], dtype=np.float32).tobytes(),
            )

    @property
    def mesh(self):
        return self.mesh_buffers.mesh

    @property
    def on_region(self):
        return self.mesh_buffers.on_region

    @property
    def reg_or_mesh(self):
        return self.mesh_buffers.reg_or_mesh

    @property
    def ngs_mesh(self):
        return self.mesh_buffers.ngs_mesh

    @property
    def el2d_bitarray(self):
        return self.mesh_buffers.el2d_bitarray

    @property
    def el3d_bitarray(self):
        return self.mesh_buffers.el3d_bitarray

    def drawn_masks(self, el2d=None, el3d=None):
        """Masks over all 2D and 3D elements of the mesh as masks over the
        drawn ones (``RegionVisibility.set_element_masks``)."""
        out = []
        for dim, mask in ((2, el2d), (3, el3d)):
            numbers = None if mask is None else self.mesh_buffers.element_numbers(dim)
            out.append(mask if numbers is None else np.asarray(mask)[numbers])
        return tuple(out)

    @property
    def elements(self):
        return self.mesh_buffers.elements

    @property
    def num_elements(self):
        return self.mesh_buffers.num_elements

    @property
    def cpu_data(self):
        return self.mesh_buffers.cpu_data

    @property
    def gpu_data(self):
        return self.mesh_buffers.gpu_data

    def mesh_bindings(self):
        """Bindings of the view's element data and the mesh geometry shared by all views."""
        return [
            BufferBinding(Binding.MESH_DATA, self.gpu_data),
            BufferBinding(Binding.MESH_GEOMETRY, self.mesh_buffers.geometry_gpu_data),
        ]

    @property
    def curvature_data(self):
        return self.mesh_buffers.curvature_data

    @property
    def curvature_3d_data(self):
        return self.mesh_buffers.curvature_3d_data

    @property
    def mesh_metadata(self):
        return self.mesh_buffers.mesh_metadata

    @property
    def gpu_elements(self):
        elements = dict(self.mesh_buffers.gpu_elements)
        if self._scale_buffer is not None:
            elements["deformation_scale"] = self._scale_buffer
        return elements

    @property
    def subdivision(self):
        return self.mesh_buffers.subdivision

    @subdivision.setter
    def subdivision(self, value):
        self.mesh_buffers.subdivision = value

    @property
    def need_3d(self):
        return self.mesh_buffers.need_3d

    @need_3d.setter
    def need_3d(self, value):
        self.mesh_buffers.need_3d = value

    def set_needs_update(self):
        self._timestamp = -1
        self.mesh_buffers.set_needs_update()

    # -- region and element info, shared over all views of the mesh ----

    @property
    def dim(self):
        return self.mesh_buffers.dim

    @property
    def material_names(self):
        return self.mesh_buffers.material_names

    @property
    def boundary_names(self):
        return self.mesh_buffers.boundary_names

    @property
    def boundary_adjacency(self):
        return self.mesh_buffers.boundary_adjacency

    def element_types(self):
        return self.mesh_buffers.element_types()

    def locate(self, point):
        return self.mesh_buffers.locate(point)

    def undeformed(self, point, maxiter=12, tol=1e-10):
        """Map a point of the deformed view back to the mesh: solves
        ``Q = P + scale * deformation(P)`` for P by fixed-point iteration.
        Returns *point* unchanged without deformation or if it fails."""
        Q = np.zeros(3)
        Q[: min(3, len(point))] = np.asarray(point, dtype=float)[:3]
        deform = self._deformation_data
        scale = float(self._deformation_scale)
        if deform is None or scale == 0.0:
            return Q
        P = Q.copy()
        for _ in range(maxiter):
            val = deform.evaluate(P)
            if val is None:
                return Q
            d = np.real(np.asarray(val, dtype=complex)).ravel()
            dv = np.zeros(3)
            dv[: min(3, d.size)] = d[:3]
            new_p = Q - scale * dv
            if np.linalg.norm(new_p - P) < tol:
                return new_p
            P = new_p
        return P

    @property
    def needs_update(self):
        return self._timestamp < 0 or self.mesh_buffers.needs_update

    @check_timestamp
    def update(self, options: RenderOptions):
        # prevent recursion
        self._timestamp = options.timestamp
        self.mesh_buffers.update(options)
        if self._deformation_data:
            self._deformation_data.update(options)

    def get_bounding_box(self):
        return self.mesh_buffers.get_bounding_box()

    def get_buffers(self):
        result = self.mesh_buffers.get_buffers()

        self._scale_buffer = uniform_from_array(
            np.array([self._deformation_scale], dtype=np.float32),
            label="deformation_scale",
            reuse=self._scale_buffer,
        )
        result["deformation_scale"] = self._scale_buffer

        self._dummy_buffer = buffer_from_array(
            np.array([-1], dtype=np.float32),
            label="dummy_deformation",
            reuse=self._dummy_buffer,
        )
        result["deformation_2d"] = self._dummy_buffer
        result["deformation_3d"] = self._dummy_buffer
        if self._deformation_data:
            deform_buffers = self._deformation_data.get_buffers(include_mesh_data=False)
            if "data_2d" in deform_buffers:
                result["deformation_2d"] = deform_buffers["data_2d"]
            if "data_3d" in deform_buffers:
                result["deformation_3d"] = deform_buffers["data_3d"]
                
        result["mesh"] = self.gpu_data

        return result
        
    def get_bindings(self):
        dummy = self._dummy_buffer
        bindings = [
            *self.mesh_bindings(),
            UniformBinding(Binding.DEFORMATION_SCALE, self._scale_buffer),
        ]
        # only with MESH_DEFORMATION (deformation_defines): storage buffers are scarce
        if self._deformation_data is not None:
            bindings += [
                BufferBinding(Binding.DEFORMATION_VALUES, self._deformation_data.gpu_2d or dummy),
                BufferBinding(Binding.DEFORMATION_3D_VALUES, self._deformation_data.gpu_3d or dummy),
            ]
        return bindings

    def deformation_defines(self):
        """Define of the shaders reading the deformation bound by get_bindings."""
        return {"MESH_DEFORMATION": 1} if self._deformation_data is not None else {}

        
    def get_shader_defines(self):
        order = 1
        for d in [self.curvature_data, self._deformation_data]:
            if d is not None:
                order = max(order, d.order)
                
        defines = {
            "MAX_EVAL_ORDER": order,
            "MAX_EVAL_ORDER_VEC3": order,
        }
        return defines | self.true_map_defines() | self.deformation_defines()

    def true_map_defines(self):
        """Defines specializing the true map code, compiling the generic one is slow.
        Every shader including elements3d should get them."""
        c3d = self.curvature_3d_data
        if c3d is None or c3d[1] == 0:
            return {"TRUE_MAP_NONE": 1, "TRUE_MAP_ORDER": 1}
        if c3d[0] == 1:
            return {"TRUE_MAP_ORDER1": 1, "TRUE_MAP_ORDER": 1}
        return {"TRUE_MAP_ORDER": int(c3d[0])}

class BaseMeshElements2d(Renderer):
    _display_toggle = None  # (var, name) of the on/off checkbox in the Display folder
    depthBias: int = 1
    depthBiasSlopeScale: float = 1.0
    vertex_entry_point: str = "vertexTrigP1Indexed"
    fragment_entry_point: str = "fragment2dElement"
    color = (0, 1, 0, 1)
    _vertex_count_expr = "3 * subdivision * subdivision"

    def __init__(self, data: MeshData, label="MeshElements2d", clipping=None, symmetry=None):
        super().__init__(label=label)
        self.data = data
        self.clipping = clipping or Clipping()
        self.color_uniform = None
        self.symmetry = symmetry
        self.region_visibility = None
        from .cf import ComplexSettings
        from .pick import HighlightUniforms
        self.gpu_objects.complex_settings = ComplexSettings()
        self._highlight_uniforms = HighlightUniforms(owner_id=self._id)
        self.region_selection = RegionSelection(data)

    def update(self, options: RenderOptions):
        self.clipping.update(options)
        self.data.update(options)
        self.subdivision = self.data.subdivision
        self.n_vertices = 3 * self.subdivision**2

        self._buffers = self.data.get_buffers()
        self.n_instances = self.data.num_elements[ElType.TRIG]
        self.color_uniform = uniform_from_array(
            np.array(self.color, dtype=np.float32), label="color_uniform", reuse=self.color_uniform
        )

        order = 1
        if self.data.curvature_data:
            order = max(order, self.data.curvature_data.order)
        if self.data.deformation_data:
            order = max(order, self.data.deformation_data.order)

        self.shader_defines = {"MAX_EVAL_ORDER": 1, "MAX_EVAL_ORDER_VEC3": order + 1,
                               "HAS_SELECTION": 1,
                               **getattr(self.data, "mesh_data", self.data).deformation_defines()}
        from .region_visibility import RegionVisibility
        RegionVisibility.apply(self, self.shader_defines)
        if self.symmetry:
            self.n_instances *= self.symmetry.n_copies
            self.shader_defines["SYMMETRY"] = "1"

    def get_bounding_box(self):
        bbox = self.data.get_bounding_box()
        if self.symmetry:
            bbox = self.symmetry.expand_bbox(bbox)
        return bbox

    def get_bindings(self):
        from .cf import FunctionData
        mesh_data = self.data
        if isinstance(mesh_data, FunctionData):
            mesh_data = mesh_data.mesh_data
        from .region_visibility import RegionVisibility
        bindings = [
            *self.clipping.get_bindings(),
            *mesh_data.get_bindings(),
            UniformBinding(Binding.SUBDIVISION, self._buffers["subdivision"]),
            *self.gpu_objects.complex_settings.get_bindings(),
            *self._highlight_uniforms.get_bindings(),
            *self.region_selection.get_bindings(),
            *RegionVisibility.bindings(self),
        ]
        if hasattr(self, "color_uniform"):
            bindings.append(UniformBinding(54, self.color_uniform))
        if self.symmetry:
            bindings += self.symmetry.get_bindings(self.data.num_elements[ElType.TRIG])
        return bindings

    def get_shader_code(self):
        return read_shader_file("ngsolve/mesh/render.wgsl")

    def get_export_interactions(self, options, buffer_registry):
        out = list(super().get_export_interactions(options, buffer_registry))
        mesh_data = getattr(self.data, "mesh_data", self.data)
        out += _deformation_scale_interactions(mesh_data, buffer_registry)
        out += _subdivision_interactions(self, buffer_registry)
        if self._display_toggle is not None:
            out += _display_toggle_interactions(self, *self._display_toggle)
        rv = self.region_visibility
        if rv is not None and getattr(rv, "state", None) is not None:
            from .region_visibility import region_export_interactions

            out += region_export_interactions(rv, buffer_registry)
        return out


def _subdivision_interactions(renderer, buffer_registry):
    """View folder slider for the subdivision uniform, resizing the draw of *renderer*."""
    from webgpu.export.gui import Slider, Target, Write, gui_interaction

    buf = renderer._buffers.get("subdivision")
    try:
        buf_id = buffer_registry.get_id(buf)
    except KeyError:
        return []
    ids = [f"render_{renderer._id}", f"render_{renderer._id}_transparent"]
    return [gui_interaction(
        "View", [Slider("subdivision", "Subdivision", default=int(renderer.subdivision), min=1, max=20, step=1,
                        setting="display.subdivision")],
        [Write([Target(buf_id, 0, "u32")], expr="subdivision", trigger="subdivision"),
         Write([Target(i, dtype="vertex_count") for i in ids], expr=renderer._vertex_count_expr,
               trigger="subdivision")],
    )]


def _display_toggle_interactions(renderer, var, name):
    """Display folder checkbox switching the render passes of *renderer*."""
    from webgpu.export.gui import Checkbox, Target, Write, gui_interaction

    ids = [f"render_{renderer._id}", f"render_{renderer._id}_transparent"]
    return [gui_interaction(
        "Display", [Checkbox(var=var, name=name, default=True, setting=f"display.{var}")],
        [Write(targets=[Target(i, dtype="pass_enable") for i in ids],
               expr=f"{var} ? 1 : 0", trigger=var)],
    )]


def _deformation_scale_interactions(mesh_data, buffer_registry):
    """Slider for the deformation scale uniform shared by all views of *mesh_data*."""
    from webgpu.export.gui import Slider, Target, Write, gui_interaction

    buf = getattr(mesh_data, "_scale_buffer", None)
    if mesh_data.deformation_data is None or buf is None:
        return []
    try:
        buf_id = buffer_registry.get_id(buf)
    except KeyError:
        return []
    value = float(mesh_data.deformation_scale)
    vmax = getattr(mesh_data, "deformation_scale_max", None) or max(2 * value, 1.0)
    return [gui_interaction(
        "Function",
        [Slider("scale", "Deformation", default=value, min=0.0, max=float(vmax), step=vmax / 1000,
                setting="function.deformation_scale")],
        [Write([Target(buf_id, 0, "f32")], expr="scale", trigger="scale")],
    )]


class MeshElements2d(BaseMeshElements2d):
    _display_toggle = ("surface", "Surface")
    fragment_entry_point = "fragment2dElement"
    select_entry_point: str = "select2dElement"

    def __init__(
        self, data: MeshData, clipping=None, colors: list | None = None, label="MeshElements2d"
    ):
        super().__init__(data, label=label, clipping=clipping)
        
        def get_color(fd):
            color = list(fd.color)
            if any(not 0 <= ci <= 1 for ci in color):
                warnings.warn(f"color {tuple(color)} of face '{fd.bcname}' outside [0,1], clamped")
                color = [min(max(ci, 0.0), 1.0) for ci in color]
            color = [int(ci*255) for ci in color]
            if len(color) == 3:
                color = color + [255]
            return color
        if colors is None:
            mesh = data.mesh
            colors = [get_color(fd) for fd in mesh.FaceDescriptors()]
        self.gpu_objects.colormap = Colormap(colormap=colors, minval=0, maxval=len(colors))
        self.gpu_objects.colormap.discrete = 1
        self.gpu_objects.colormap.n_colors = len(colors)
        self.transparent = any(len(c) > 3 and c[3] < 255 for c in colors)

    @property
    def colormap(self):
        return self.gpu_objects.colormap

    @colormap.setter
    def colormap(self, value: Colormap):
        self.gpu_objects.colormap = value

    def get_bindings(self):
        return super().get_bindings() + self.gpu_objects.colormap.get_bindings()


class MeshWireframe2d(BaseMeshElements2d):
    _display_toggle = ("wireframe", "Wireframe")
    depthBias: int = 0
    depthBiasSlopeScale: float = 0.0
    topology: PrimitiveTopology = PrimitiveTopology.line_strip
    color = (0, 0, 0, 1)
    fragment_entry_point: str = "fragmentWireframe2d"
    vertex_entry_point: str = "vertexWireframe2d"
    _vertex_count_expr = "3 * subdivision + 1"

    def update(self, options: RenderOptions):
        super().update(options)
        self.n_vertices = 3 * self.subdivision + 1


class MeshSegments(Renderer):
    """Render 1D mesh elements (segments) as thick screen-space lines."""

    n_vertices: int = 4
    topology: PrimitiveTopology = PrimitiveTopology.triangle_strip

    # render on top of faces similar to GeometryEdgeRenderer
    depthBias: int = -5
    depthBiasSlopeScale: int = -5

    def __init__(self, data: MeshData, clipping=None, colors: list | None = None, label: str = "MeshSegments"):
        super().__init__(label=label)
        from .pick import HighlightUniforms
        self.data = data
        self.clipping = clipping or Clipping()
        self.thickness = 0.005
        self.line_width = None  # in pixels, overrides thickness
        self._buffers: dict[str, Buffer] = {}
        self._thickness_uniform: Buffer | None = None
        self._user_colors = colors
        self._n_colors = 0
        self._key = None
        self._highlight_uniforms = HighlightUniforms(owner_id=self._id)

    def get_bounding_box(self):
        return self.data.get_bounding_box()

    def _color_array(self):
        colors = np.zeros((self._n_colors, 4), dtype=np.float32)
        if self._user_colors is None:
            colors[:] = (0.0, 0.0, 0.0, 1.0)
        for i, c in enumerate((self._user_colors or [])[:self._n_colors]):
            colors[i] = [ci / 255 if ci > 1 else ci for ci in c[:4]]
        return colors

    def set_colors(self, colors):
        """Colors per segment index (RGBA, 0..1 or 0..255), written into the
        drawn buffer without a rebuild."""
        self._user_colors = colors
        buf = self._buffers.get("colors")
        if buf is None:
            self.set_needs_update()
        elif self._n_colors:
            write_array_to_buffer(buf, self._color_array().flatten())

    def update(self, options: RenderOptions):
        self.clipping.update(options)
        self.data.update(options)

        deformation = self.data.deformation_data
        # rebuilding the buffers every frame costs several ms
        key = (self.data.mesh_buffers._last_mesh_timestamp, self.data.subdivision,
               self.data.curvature_data is not None, deformation, getattr(deformation, "_timestamp", None),
               self.thickness, self.line_width)
        if key == self._key and not self.needs_update:
            return
        self._key = key
        self._timestamp = options.timestamp

        mesh = self.data.mesh
        vertices = self.data.elements["vertices"]

        try:
            segs = mesh.Elements1D().NumPy()
        except Exception:
            segs = []

        if len(segs) == 0:
            self.n_instances = 0
            self._buffers = {}
            self.active = False  # nothing to draw, no pipeline
            return

        # build segment endpoint coordinates
        node_ids = segs["nodes"][:, :2] - POINTINDEX_BASE
        seg_coords = vertices[node_ids].reshape(-1, 6).astype(np.float32)

        # indices and colors: one color entry per segment index
        indices = segs["index"].astype(np.uint32) - 1
        edge_indices = indices
        self._n_colors = int(edge_indices.max()) + 1 if edge_indices.size > 0 else 0
        colors = self._color_array()

        subdivision = self.data.subdivision or 1
        curved = self.data.curvature_data is not None and subdivision > 1
        displacement = None

        if curved or deformation is not None:
            # evaluate on 1D elements at subdivided points, consecutive pairs are the drawn segments
            import ngsolve as ngs

            n = subdivision if curved else 1
            rule = ngs.IntegrationRule([[i / n] for i in range(n + 1)], [0] * (n + 1))

            ngs_mesh = self.data.ngs_mesh
            if ngs_mesh.dim == 3:
                region = ngs_mesh.Boundaries(".*").Boundaries()
            else:
                region = ngs_mesh.Boundaries(".*")
            pts = ngs_mesh.MapToAllElements({ngs.ET.SEGM: rule}, region)

            def pairs(values):
                v = np.real(values).reshape(-1, n + 1, 3)
                return np.concatenate([v[:, :-1], v[:, 1:]], axis=2).reshape(-1, 6).astype(np.float32)

            if curved:
                seg_coords = pairs(ngs.CF((ngs.x, ngs.y, ngs.z))(pts))
                edge_indices = np.repeat(edge_indices, n)
            if deformation is not None:
                try:
                    displacement = pairs(deformation.cf(pts))
                except Exception:
                    displacement = None

        # assigned at once, an export may read the buffers during an update
        buffers = {
            "vertices": buffer_from_array(seg_coords.flatten(), label="mesh_segments_vertices"),
            "colors": buffer_from_array(colors.flatten(), label="mesh_segments_colors"),
            "index": buffer_from_array(edge_indices.astype(np.uint32), label="mesh_segments_indices"),
        }
        if displacement is not None:
            buffers["displacement"] = buffer_from_array(
                displacement.flatten(), label="mesh_segments_displacement"
            )
            buffers["deformation_scale"] = self.data.get_buffers()["deformation_scale"]
        self._buffers = buffers
        self.n_instances = seg_coords.shape[0]
        self.shader_defines = {"DEFORMATION": 1} if displacement is not None else {}

        self._thickness_uniform = uniform_from_array(
            np.array([self.thickness, self.line_width or 0.0, 0.0, 0.0], dtype=np.float32),
            label="mesh_segments_thickness",
            reuse=self._thickness_uniform,
        )

    def get_shader_code(self):
        # reuse the thick-line implementation from geometry edges
        return read_shader_file("ngsolve/geo_edge.wgsl")

    def get_bindings(self):
        return [
            *self.clipping.get_bindings(),
            BufferBinding(90, self._buffers["vertices"]),
            BufferBinding(91, self._buffers["colors"]),
            UniformBinding(92, self._thickness_uniform),
            BufferBinding(93, self._buffers["index"]),
            *self._highlight_uniforms.get_bindings(),
            *([BufferBinding(95, self._buffers["displacement"]),
               UniformBinding(96, self._buffers["deformation_scale"])]
              if "displacement" in self._buffers else []),
        ]

    def get_export_interactions(self, options, buffer_registry):
        from webgpu.export.gui import Slider, Target, Write, gui_interaction

        out = list(super().get_export_interactions(options, buffer_registry))
        out += _display_toggle_interactions(self, "edges", "Edges")
        if self.line_width is not None and self._thickness_uniform is not None:
            out.append(gui_interaction(
                "View", [Slider("line_width", "Line width", default=float(self.line_width), min=0.5, max=10,
                                step=0.5, setting="display.line_thickness")],
                [Write([Target(buffer_registry.get_id(self._thickness_uniform), 4, "f32")],
                       expr="line_width", trigger="line_width")],
            ))
        return out


class El3dUniform(UniformBase):
    _binding = Binding.MESH
    _fields_ = [
        ("subdivision", ct.c_uint32),
        ("shrink", ct.c_float),
        ("padding", ct.c_float * 2),
    ]

    def __init__(self, subdivision=0, shrink=1.0):
        super().__init__(subdivision=subdivision, shrink=shrink)


class MeshElements3d(Renderer):
    n_vertices: int = 3
    select_entry_point: str = "select3dElement"

    def __init__(self, data: MeshData, clipping=None, colors: list | None = None, symmetry=None):
        super().__init__(label="MeshElements3d")
        from .pick import HighlightUniforms
        data.need_3d = True
        self.data = data
        self.clipping = clipping or Clipping()
        self._shrink = 1.0
        self._subdivision_override = None
        self.uniforms = None
        self.region_visibility = None
        self._highlight_uniforms = HighlightUniforms(owner_id=self._id)
        self.region_selection = RegionSelection(data)
        if colors is None:
            colors = [[255, 0, 0, 255] for _ in range(len(data.ngs_mesh.GetMaterials()))]
        self.gpu_objects.colormap = Colormap(colormap=colors, minval=-0.5, maxval=len(colors) - 0.5)
        self.gpu_objects.colormap.discrete = 1
        self.gpu_objects.colormap.n_colors = len(colors)
        self.symmetry = symmetry

    @property
    def colormap(self):
        return self.gpu_objects.colormap

    @colormap.setter
    def colormap(self, value: Colormap):
        self.gpu_objects.colormap = value

    @property
    def shrink(self):
        return self._shrink

    @shrink.setter
    def shrink(self, value):
        self._shrink = value
        if self.uniforms is not None:
            self.uniforms.shrink = value
            self.uniforms.update_buffer()

    @property
    def subdivision(self):
        """Tessellation density of the curved 3D-element faces.

        ``None`` (default) follows ``MeshData.subdivision`` (auto from the mesh
        curve order). An int overrides it with a fixed number of sub-triangles
        per face — lowering it draws curved tets coarser but much faster, the
        main lever for rotating big curved volume meshes."""
        return self._subdivision_override

    @subdivision.setter
    def subdivision(self, value):
        self._subdivision_override = None if value is None else max(1, int(value))
        self.set_needs_update()

    def get_bounding_box(self) -> tuple[list[float], list[float]] | None:
        bbox = self.data.get_bounding_box()
        if self.symmetry:
            bbox = self.symmetry.expand_bbox(bbox)
        return bbox

    def update(self, options: RenderOptions):
        if self.uniforms is None:
            self.uniforms = El3dUniform()
            self.uniforms.shrink = self._shrink
        self.data.update(options)
        self.clipping.update(options)
        self._buffers = self.data.get_buffers()
        self._subdivision = (
            self.data.subdivision
            if self._subdivision_override is None
            else self._subdivision_override
        )
        self.uniforms.subdivision = self._subdivision
        self.uniforms.update_buffer()
        self.n_instances = self.data.num_elements["faces"]
        n_3d = self.data.num_elements.get("n_3d_elements", 0)
        self._n_instances_flat = 4 * n_3d
        self._n_instances_subdiv = self.n_instances - self._n_instances_flat
        self.n_vertices = 3 * self._subdivision ** 2
        self.shader_defines = self.data.get_shader_defines() | {"HAS_SELECTION": 1}
        from .region_visibility import RegionVisibility
        RegionVisibility.apply(self, self.shader_defines)
        if self.symmetry:
            self.n_instances *= self.symmetry.n_copies
            self._n_instances_flat *= self.symmetry.n_copies
            self._n_instances_subdiv = self.n_instances - self._n_instances_flat
            self.shader_defines["SYMMETRY"] = "1"

    def render(self, options):
        if not hasattr(self, 'pipeline'):
            return
        with options.render_pass_scope() as render_pass:
            render_pass.setPipeline(self.pipeline)
            render_pass.setBindGroup(0, self.group)
            if self._n_instances_subdiv <= 0 or not self.symmetry:
                # Draw 1: flat first-4 faces (n_vertices=3)
                render_pass.draw(3, self._n_instances_flat)
            if self._n_instances_subdiv > 0:
                if self.symmetry:
                    # Symmetry: single draw, shader skips excess sub-triangles
                    render_pass.draw(3 * self._subdivision ** 2, self.n_instances)
                else:
                    # Draw 2: curved tet faces + non-tet extras (subdivided)
                    render_pass.draw(
                        3 * self._subdivision ** 2,
                        self._n_instances_subdiv,
                        firstVertex=0,
                        firstInstance=self._n_instances_flat,
                    )

    def get_export_interactions(self, options, buffer_registry):
        from .cf import _shrink_export_interactions
        out = list(super().get_export_interactions(options, buffer_registry))
        out += _shrink_export_interactions(self.uniforms, buffer_registry)
        return out

    def get_bindings(self):
        from .region_visibility import RegionVisibility
        bindings = [
            *self.clipping.get_bindings(),
            *self.data.get_bindings(),
            *self.uniforms.get_bindings(),
            *self.gpu_objects.colormap.get_bindings(),
            *self._highlight_uniforms.get_bindings(),
            *self.region_selection.get_bindings(),
            *RegionVisibility.bindings(self),
        ]
        if self.symmetry:
            bindings += self.symmetry.get_bindings(self.data.num_elements["faces"])
        return bindings

    def get_shader_code(self):
        return read_shader_file("ngsolve/elements3d.wgsl")

class MeshIdentifications(Renderer):
    """Render mesh identifications (e.g. periodic boundaries) as thick lines
    connecting each pair of identified points."""

    n_vertices: int = 4
    topology: PrimitiveTopology = PrimitiveTopology.triangle_strip

    # render on top of faces similar to MeshSegments / GeometryEdgeRenderer
    depthBias: int = -5
    depthBiasSlopeScale: int = -5

    def __init__(
        self,
        data: MeshData,
        clipping=None,
        color: list | None = None,
        label: str = "MeshIdentifications",
    ):
        super().__init__(label=label)
        from .pick import HighlightUniforms

        self.data = data
        self.clipping = clipping or Clipping()
        self.thickness = 0.005
        # default color: red
        self._color = color if color is not None else [1.0, 0.0, 0.0, 1.0]
        self._buffers: dict[str, Buffer] = {}
        self._thickness_uniform: Buffer | None = None
        self._highlight_uniforms = HighlightUniforms(owner_id=self._id)

    def get_bounding_box(self):
        return self.data.get_bounding_box()

    def update(self, options: RenderOptions):
        self.clipping.update(options)
        self.data.update(options)

        mesh = self.data.mesh
        vertices = self.data.elements["vertices"]

        try:
            idents = mesh.GetIdentifications()
        except Exception as e:
            print("Error getting identifications:", e)
            idents = []

        if len(idents) == 0:
            self.n_instances = 0
            self._buffers = {}
            return

        node_ids = np.array(
            [(ident[0].nr, ident[1].nr) for ident in idents], dtype=np.int64
        ) - POINTINDEX_BASE  # (n_idents, 2)
        seg_coords = vertices[node_ids].reshape(-1, 6).astype(np.float32)

        bbox = self.get_bounding_box()

        # Move seg_coords a bit apart in case they overlap
        seg_dists = np.linalg.norm(seg_coords[:, :3] - seg_coords[:, 3:], axis=1)
        small_mask = seg_dists < 1e-6
        if np.any(small_mask):
            seg_coords[small_mask, 3:] += 1e-3 * (seg_coords[small_mask, 3:] - bbox[0])  # nudge second point away from first

        self.n_instances = seg_coords.shape[0]

        # single color for all identification lines
        edge_indices = np.zeros(self.n_instances, dtype=np.uint32)
        colors = np.array(
            [ci / 255 if ci > 1 else ci for ci in self._color[:4]], dtype=np.float32
        ).reshape(1, 4)

        self._buffers = {}
        self._buffers["vertices"] = buffer_from_array(
            seg_coords.flatten(), label="mesh_identifications_vertices"
        )
        self._buffers["colors"] = buffer_from_array(
            colors.flatten(), label="mesh_identifications_colors"
        )
        self._buffers["index"] = buffer_from_array(
            edge_indices, label="mesh_identifications_indices"
        )

        self._thickness_uniform = uniform_from_array(
            np.array([self.thickness, 0.0, 0.0, 0.0], dtype=np.float32),
            label="mesh_identifications_thickness",
            reuse=self._thickness_uniform,
        )

    def get_shader_code(self):
        # reuse the thick-line implementation from geometry edges
        return read_shader_file("ngsolve/geo_edge.wgsl")

    def get_bindings(self):
        return [
            *self.clipping.get_bindings(),
            BufferBinding(90, self._buffers["vertices"]),
            BufferBinding(91, self._buffers["colors"]),
            UniformBinding(92, self._thickness_uniform),
            BufferBinding(93, self._buffers["index"]),
            *self._highlight_uniforms.get_bindings(),
        ]