import json
import math
import time
import threading
from typing_extensions import deprecated
import typing

import numpy as np
from webgpu.clipping import Clipping
from webgpu.colormap import Colormap
from webgpu.renderer import Renderer, RenderOptions, check_timestamp
from webgpu.shapes import ShapeRenderer, generate_cylinder
from webgpu.utils import BufferBinding, UniformBinding, buffer_from_array, write_array_to_buffer, read_shader_file
from webgpu.renderer import BaseRenderer, RenderOptions, check_timestamp
from webgpu.uniforms import UniformBase, ct
from webgpu.utils import (
    BufferBinding,
    UniformBinding,
    buffer_from_array,
)
from webgpu.renderer import RenderOptions, check_timestamp
from webgpu.utils import (
    BufferBinding,
    buffer_from_array,
)
from webgpu.vectors import BaseVectorRenderer, VectorRenderer
from webgpu.webgpu_api import Buffer

from .mesh import Binding as MeshBinding, BaseMeshElements2d
from .mesh import ElType, MeshData
from .mesh import Binding as MeshBinding, MeshElements2d
from .mesh import ElType, MeshData
from .mesh import MeshElements2d
from .mesh import MeshData

if typing.TYPE_CHECKING:
    import ngsolve as ngs


class Binding:
    FUNCTION_VALUES_2D = 10
    FUNCTION_VALUES_3D = 13
    FUNCTION_SETTINGS = 55
    COMPLEX_SETTINGS = 56


_intrules_3d = {}


def get_3d_intrules(order):
    import ngsolve as ngs

    if order in _intrules_3d:
        return _intrules_3d[order]
    ref_pts = [
        [(order - i - j - k) / order, k / order, j / order]
        for i in range(order + 1)
        for j in range(order + 1 - i)
        for k in range(order + 1 - i - j)
    ]
    p1_tets = {ngs.ET.TET: [[(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)]]}
    p1_tets[ngs.ET.PYRAMID] = [
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)],
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)],
    ]
    p1_tets[ngs.ET.PRISM] = [
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)],
        [(0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0)],
        [(1, 0, 1), (0, 1, 1), (1, 0, 0), (0, 0, 1)],
    ]
    p1_tets[ngs.ET.HEX] = [
        [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)],
        [(0, 1, 1), (1, 1, 1), (1, 1, 0), (1, 0, 1)],
        [(1, 0, 1), (0, 1, 1), (1, 0, 0), (0, 0, 1)],
        [(0, 1, 1), (1, 1, 0), (0, 1, 0), (1, 0, 0)],
        [(0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0)],
        [(1, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 0)],
    ]
    rules = {}
    if order > 1:
        ho_tets = {}
        for eltype in p1_tets:
            ho_tets[eltype] = []
            for tet in p1_tets[eltype]:
                for lam in ref_pts:
                    lami = [*lam, 1 - sum(lam)]
                    ho_tets[eltype].append(
                        [sum([lami[j] * tet[j][i] for j in range(4)]) for i in range(3)]
                    )
            rules[eltype] = ngs.IntegrationRule(ho_tets[eltype])
    else:
        for eltype in p1_tets:
            rules[eltype] = ngs.IntegrationRule(sum(p1_tets[eltype], []))
    _intrules_3d[order] = rules
    return rules


def _get_bernstein_matrix_trig(n, intrule):
    """Create inverse vandermonde matrix for the Bernstein basis functions on a triangle of degree n and given integration points"""
    import ngsolve as ngs
    ndtrig = int((n + 1) * (n + 2) / 2)

    mat = ngs.Matrix(ndtrig, ndtrig)
    fac_n = math.factorial(n)
    for row, ip in enumerate(intrule):
        col = 0
        x = 1.0 - ip.point[0] - ip.point[1]
        y = ip.point[1]
        z = 1.0 - x - y
        for i in range(n + 1):
            factor = fac_n / math.factorial(i) * x**i
            for j in range(n + 1 - i):
                k = n - i - j
                factor2 = 1.0 / (math.factorial(j) * math.factorial(k))
                mat[row, col] = factor * factor2 * y**j * z**k
                col += 1
    return mat


def _mask_blocks(pmat, els, region, bitarray, extra):
    """Restrict per-element value blocks to the elements in *bitarray* (over
    all mesh elements of that dimension), the selection MeshBuffers applies to
    the drawn elements. *pmat* holds one block per element of *region*, then
    one more block per element with an extra rule, for each entry (np values)
    of *extra* in turn."""
    import netgen.meshing

    keep = np.array(bitarray, dtype=bool)
    in_region = np.isin(els["index"], np.flatnonzero(region.Mask()) + 1)
    keep, els = keep[in_region], els[in_region]
    nps = els["np"] if "np" in els.dtype.names else netgen.meshing.ElementNP[els["type"]]
    parts, start = [pmat[: len(els)][keep]], len(els)
    for np_values in extra:
        sel = np.isin(nps, np_values)
        parts.append(pmat[start : start + sel.sum()][keep[sel]])
        start += sel.sum()
    return np.concatenate(parts)


def evaluate_cf(cf, mesh, order, el2d_bitarray=None):
    """Evaluate a coefficient function on a mesh and returns the values as a flat array, ready to copy to the GPU as storage buffer.
    The first three entries are the function dimension, the polynomial order, and the is_complex flag.
    el2d_bitarray: only these surface elements (over all of them), as drawn by MeshBuffers.
    """
    import ngsolve as ngs
    import ngsolve.webgui
    comps = cf.dim
    is_complex = cf.is_complex
    int_points = ngsolve.webgui._make_trig(order)
    ndof = len(int_points)
    
    make_rule = lambda pts: ngs.IntegrationRule(pts, [0] * len(pts))
    
    trig_rule = make_rule(int_points)
    
    ibmat = _get_bernstein_matrix_trig(order, trig_rule).I

    quad_points = ngsolve.webgui._make_quad(order)
    quad_rule1 = make_rule(quad_points[:ndof])
    quad_rule2 = make_rule(quad_points[ndof:])
    
    if isinstance(mesh, ngs.Region):
        if mesh.VB() == ngs.VOL and mesh.mesh.dim == 3:
            region = mesh.Boundaries()
        else:
            region = mesh
    else:
        region = mesh.Materials(".*")
        if mesh.dim == 3:
            region = mesh.Boundaries(".*")
    with ngs.TaskManager():
        pts = region.mesh.MapToAllElements({ngs.ET.TRIG: trig_rule, ngs.ET.QUAD: quad_rule1}, region)
        pmat = cf(pts)
        
    with ngs.TaskManager():
        pts2 = region.mesh.MapToAllElements({ngs.ET.QUAD: quad_rule2}, region)
        pmat2 = cf(pts2)
    
    pmat = np.concatenate((pmat, pmat2), axis=0)
    pmat = pmat.reshape(-1, ndof, comps)
    if el2d_bitarray is not None:
        pmat = _mask_blocks(pmat, region.mesh.ngmesh.Elements2D().NumPy(), region,
                            el2d_bitarray, [(4, 8)])

    if is_complex:
        # For complex: compute min/max from absolute values
        pmat_abs = np.abs(pmat)  # element-wise absolute value
        minval = np.min(pmat_abs, axis=(0, 1))
        maxval = np.max(pmat_abs, axis=(0, 1))
        if comps > 1:
            # a vector component is shown signed (real part at some phase)
            minval = -maxval
        norm = np.linalg.norm(pmat_abs, axis=2)
        minval = [float(np.min(norm))] + [float(v) for v in minval]
        maxval = [float(np.max(norm))] + [float(v) for v in maxval]

        # Bernstein transform: split into real/imag, transform separately
        # Output layout: interleaved [Re(comp0), Im(comp0), Re(comp1), Im(comp1), ...]
        # stride per DOF = 2 * comps
        pmat_re = pmat.real
        pmat_im = pmat.imag

        values = np.zeros((ndof, pmat.shape[0], comps * 2), dtype=np.float32)
        with ngs.TaskManager():
            for i in range(comps):
                ngsmat_re = ngs.Matrix(pmat_re[:, :, i].transpose().copy())
                ngsmat_im = ngs.Matrix(pmat_im[:, :, i].transpose().copy())
                values[:, :, i * 2] = ibmat * ngsmat_re
                values[:, :, i * 2 + 1] = ibmat * ngsmat_im

        values = values.transpose((1, 0, 2)).flatten()
        ret = np.concatenate(([np.float32(comps), np.float32(order), np.float32(1.0)], values.reshape(-1)))
    else:
        minval = np.min(pmat.real, axis=(0, 1))
        maxval = np.max(pmat.real, axis=(0, 1))
        norm = np.linalg.norm(pmat.real, axis=2)
        minval = [float(np.min(norm))] + [float(v) for v in minval]
        maxval = [float(np.max(norm))] + [float(v) for v in maxval]

        values = np.zeros((ndof, pmat.shape[0], comps), dtype=np.float32)
        with ngs.TaskManager():
            for i in range(comps):
                ngsmat = ngs.Matrix(pmat[:, :, i].transpose())
                values[:, :, i] = ibmat * ngsmat

        values = values.transpose((1, 0, 2)).flatten()
        ret = np.concatenate(([np.float32(comps), np.float32(order), np.float32(0.0)], values.reshape(-1)))

    return ret, minval, maxval


def default_component_labels(n):
    """x, y, z for up to 3 components, 1..n above, [] for scalars."""
    if n <= 1:
        return []
    if n <= 3:
        return ["x", "y", "z"][:n]
    return [str(i + 1) for i in range(n)]


class FunctionData:
    mesh_data: MeshData
    data_2d: np.ndarray | None = None
    data_3d: np.ndarray | None = None
    gpu_2d: Buffer | None = None
    gpu_3d: Buffer | None = None
    cf: "ngs.CoefficientFunction"
    order: int
    order_3d: int
    _timestamp: float = -1
    _gpu_dirty: bool = True
    minval: list[float] = [0, 0]
    maxval: list[float] = [1, 1]

    def __init__(
        self,
        mesh_data: MeshData,
        cf: "ngs.CoefficientFunction",
        order: int,
        order3d: int = -1,
        component_labels: list[str] | None = None,
    ):
        import webgpu.utils

        webgpu.utils.register_gpu_owner(self)
        self.mesh_data = mesh_data
        self.cf = cf
        self._component_labels = None
        self.component_labels = component_labels
        self._base_order = order
        self.order = order
        self.order_3d = order if order3d == -1 else order3d
        self._need_3d = mesh_data.need_3d
        self._component_param = None

    @property
    def base_order(self):
        """Requested order, without the extra order spent on quads."""
        return self._base_order

    @property
    def num_components(self):
        """Number of components of the field (backend-neutral)."""
        return self.cf.dim

    @property
    def is_complex(self):
        """Whether the field is complex-valued (backend-neutral)."""
        return self.cf.is_complex

    @property
    def component_param(self):
        """Shared GuiParam for component selection. Created on first access."""
        if self._component_param is None and self.num_components > 1:
            from webgpu.gui_param import GuiParam
            options = {"Norm": -1}
            for d in range(self.num_components):
                options[str(d)] = d
            # shares the Function folder with complex Mode, whose colormap range depends on it
            self._component_param = GuiParam(
                "dropdown", "Component", options=options, default=-1, folder="Function",
                setting="function.component",
            )
        return self._component_param

    def value_range(self, component, complex_mode=None):
        """Range of the shown values: ``component`` (-1: norm) and for complex fields the
        ComplexSettings mode, a rotated phase shows values in +-|z|."""
        i = component + 1
        if not self.is_complex or component == -1:
            return self.minval[i], self.maxval[i]
        if complex_mode == ComplexSettings.ARG:
            return -math.pi, math.pi
        if complex_mode == ComplexSettings.ABS:
            if self.num_components == 1:
                return self.minval[0], self.maxval[0]
            return 0.0, self.maxval[i]
        return -self.maxval[i], self.maxval[i]

    @property
    def component_labels(self):
        """Labels of the components for a component selector, [] for scalars.
        Default x, y, z (numbers above 3 components); settable, e.g. ``["r", "z"]``,
        None restores the default."""
        if self._component_labels is not None:
            return list(self._component_labels)
        return default_component_labels(self.num_components)

    @component_labels.setter
    def component_labels(self, labels):
        if labels is not None:
            labels = [str(l) for l in labels]
            if len(labels) != self.num_components:
                raise ValueError(
                    f"{len(labels)} component labels for a field with {self.num_components} components"
                )
        self._component_labels = labels

    def evaluate(self, point):
        """Field value at world coordinates *point* (undeformed mesh), None
        outside the mesh."""
        mip = self.mesh_data.locate(point)
        if mip is None:
            return None
        try:
            return np.asarray(self.cf(mip))
        except Exception:
            return None

    def compute_range(self, materials=None, boundaries=None):
        """Value range over the given regions, in the layout of ``minval`` /
        ``maxval`` (``[norm, comp0, ...]``; complex fields by modulus).
        *materials* are codim-0 region names, *boundaries* boundary region
        names (3D meshes only). Returns ``(minval, maxval)`` or None."""
        import re
        import ngsolve as ngs

        mesh = self.mesh_data.ngs_mesh
        ET = ngs.ET
        vol_types = (ET.TET, ET.HEX, ET.PRISM, ET.PYRAMID) if mesh.dim == 3 else (ET.TRIG, ET.QUAD)
        pattern = lambda names: "|".join(re.escape(n) for n in dict.fromkeys(names))
        regions = []
        if materials:
            regions.append((mesh.Materials(pattern(materials)), vol_types))
        if boundaries and mesh.dim == 3:
            regions.append((mesh.Boundaries(pattern(boundaries)), (ET.TRIG, ET.QUAD)))

        order = max(2 * self.base_order, 2)
        minval = maxval = None
        for region, eltypes in regions:
            try:
                rules = {et: ngs.IntegrationRule(et, order) for et in eltypes}
                with ngs.TaskManager():
                    pts = mesh.MapToAllElements(rules, region)
                    vals = self.cf(pts)
            except Exception:
                continue
            vals = np.asarray(vals).reshape(len(pts), -1)
            comps = np.abs(vals) if self.is_complex else np.real(vals)
            if comps.size == 0:
                continue
            norm = np.linalg.norm(comps, axis=1)
            mn = [float(np.min(norm))] + [float(v) for v in np.min(comps, axis=0)]
            mx = [float(np.max(norm))] + [float(v) for v in np.max(comps, axis=0)]
            if minval is None:
                minval, maxval = mn, mx
            else:
                minval = [min(a, b) for a, b in zip(minval, mn)]
                maxval = [max(a, b) for a, b in zip(maxval, mx)]
        if minval is None:
            return None
        return minval, maxval

    @property
    def min_values(self):
        """Dict mapping component option value -> min. {-1: norm, 0: comp0, ...}"""
        return {i - 1: self.minval[i] for i in range(len(self.minval))}

    @property
    def max_values(self):
        """Dict mapping component option value -> max. {-1: norm, 0: comp0, ...}"""
        return {i - 1: self.maxval[i] for i in range(len(self.maxval))}

    def update(self, options: RenderOptions):
        if not self.needs_update:
            return
        self._timestamp = options.timestamp
        self.mesh_data.update(options)
        self._create_data()
        self._gpu_dirty = True

    @property
    def needs_update(self) -> bool:
        return self.mesh_data.needs_update or self._timestamp < 0

    def set_needs_update(self):
        """Set this data to be updated on the next render call"""
        self._timestamp = -1
        deform = self.mesh_data.deformation_data
        if deform is not None and deform is not self:
            deform.set_needs_update()


    @property
    def need_3d(self):
        return self._need_3d

    @need_3d.setter
    def need_3d(self, value: bool):
        if self._need_3d == value:
            return
        self.mesh_data.need_3d = value
        self._need_3d = value
        self.set_needs_update()

    @property
    def num_elements(self):
        return self.mesh_data.num_elements

    @property
    def subdivision(self):
        return self.mesh_data.subdivision

    @property
    def curvature_data(self):
        return self.mesh_data.curvature_data

    @property
    def deformation_data(self):
        return self.mesh_data.deformation_data

    def _create_data(self):
        self.order = self._base_order
        if self.mesh_data.num_elements.get("quads", 0):
            self.order = 2 * self._base_order
        try:
            self.data_2d, self.minval, self.maxval = evaluate_cf(
                self.cf, self.mesh_data.reg_or_mesh, self.order, self.mesh_data.el2d_bitarray
            )
        except Exception:
            # Fallback: try BoundaryFromVolumeCF for volume-only CFs (e.g. MaterialCF)
            try:
                import ngsolve as ngs
                cf_bnd = ngs.BoundaryFromVolumeCF(self.cf)
                self.data_2d, self.minval, self.maxval = evaluate_cf(
                    cf_bnd, self.mesh_data.reg_or_mesh, self.order, self.mesh_data.el2d_bitarray
                )
            except Exception:
                self.data_2d = None
                self.minval = [1e99] * (self.cf.dim + 1)
                self.maxval = [-1e99] * (self.cf.dim + 1)
        if self.need_3d:
            try:
                self.data_3d, minval, maxval = self.evaluate_3d(
                self.cf, self.mesh_data.reg_or_mesh, self.order_3d
                )
                # evaluate_3d returns empty array for non-3D regions; treat as None
                if self.data_3d is not None and len(self.data_3d) == 0:
                    self.data_3d = None
                else:
                    self.minval = [min(v1, v2) for v1, v2 in zip(self.minval, minval)]
                    self.maxval = [max(v1, v2) for v1, v2 in zip(self.maxval, maxval)]
            except Exception:
                self.data_3d = None

    def get_buffers(self, include_mesh_data=True):
        if include_mesh_data:
            buffers = self.mesh_data.get_buffers().copy()
        else:
            buffers = {}
        if self.data_2d is not None:
            if self._gpu_dirty or self.gpu_2d is None:
                self.gpu_2d = buffer_from_array(
                    self.data_2d, label="function_data_2d", reuse=self.gpu_2d
                )
            buffers["data_2d"] = self.gpu_2d

        if self.data_3d is not None:
            if self._gpu_dirty or self.gpu_3d is None:
                self.gpu_3d = buffer_from_array(
                    self.data_3d, label="function_data_3d", reuse=self.gpu_3d
                )
            buffers["data_3d"] = self.gpu_3d

        self._gpu_dirty = False

        return buffers

    def get_bounding_box(self):
        return self.mesh_data.get_bounding_box()

    def evaluate_3d_old(self, cf, region, order):
        import ngsolve as ngs
        if isinstance(region, ngs.Mesh):
            region = region.Materials(".*")
        if region.mesh.dim != 3 or region.VB() != ngs.VOL:
            return np.array([]), [1e99, 1e99], [-1e99, -1e99]
        import ngsolve as ngs

        intrules = get_3d_intrules(order)
        ndof = len(intrules[ngs.ET.TET])

        """
        if not isinstance(region, ngs.Region):
            region = region.Materials(".*")
        """

        with ngs.TaskManager():
            pts = region.mesh.MapToAllElements(intrules, region)
            V_inv = vandermonde_3d(order).T
            pmat = cf(pts).reshape(-1, len(intrules[ngs.ET.TET]))
            comps = cf.dim
            comp_vals = pmat.reshape(-1, ndof, comps)

            I, K, L = comp_vals.shape[0], comp_vals.shape[2], V_inv.shape[1]
            vals = np.zeros((I, L, K))

            ibmat = ngs.Matrix(V_inv.T)  # note the transpose for matching dimensions

            for k in range(K):
                ngsmat = ngs.Matrix(comp_vals[:, :, k].T)
                result = ibmat * ngsmat
                vals[:, :, k] = np.array(result).T

        minval = np.min(comp_vals, axis=(0, 1))
        maxval = np.max(comp_vals, axis=(0, 1))
        if comps > 1:
            norm = np.linalg.norm(comp_vals, axis=2)
        else:
            norm = np.abs(comp_vals)
        vmin = [float(np.min(norm))] + [float(v) for v in minval]
        vmax = [float(np.max(norm))] + [float(v) for v in maxval]

        ret = np.concatenate(
            ([np.float32(cf.dim), np.float32(order), np.float32(0.0)], vals.reshape(-1)),
            dtype=np.float32,
        )
        return ret, vmin, vmax
    
    def evaluate_3d(self, cf, region, order):
        import ngsolve as ngs
        import ngsolve.webgui
        
        comps = cf.dim
        intrules = get_3d_intrules(order)

        # Defining the integration rules
        tet_rule = intrules[ngs.ET.TET]
        ndof = len(intrules[ngs.ET.TET])

        def split_rule(intrule) : 
            rule1 = [intrule[i].point for i in range(ndof)]  
            rule2 = [intrule[i].point for i in range(ndof, len(intrule))]

            rule1 = ngs.IntegrationRule(rule1, [0]*len(rule1)) 
            rule2 = ngs.IntegrationRule(rule2, [0]*len(rule2))
             
            return rule1, rule2
        
        pyra_rule1, pyra_rule2 = split_rule(intrules[ngs.ET.PYRAMID])
        prism_rule1, prism_rule2 = split_rule(intrules[ngs.ET.PRISM])
        hex_rule1, hex_rule2 = split_rule(intrules[ngs.ET.HEX])

        if isinstance(region, ngs.Mesh):
            region = region.Materials(".*")
        if region.mesh.dim != 3 or region.VB() != ngs.VOL:
            return np.array([]), [1e99, 1e99], [-1e99, -1e99]
        
        # TET
        with ngs.TaskManager():
            pts = region.mesh.MapToAllElements({ngs.ET.TET: tet_rule, 
                                                ngs.ET.PYRAMID: pyra_rule1,
                                                ngs.ET.PRISM: prism_rule1,
                                                ngs.ET.HEX: hex_rule1,}
                                                , region)
            pmat = cf(pts)

        # PYRA
        with ngs.TaskManager():
            pts_pyra = region.mesh.MapToAllElements({ngs.ET.PYRAMID: pyra_rule2}, region)
            pmat_pyra = cf(pts_pyra)
        
        # PRISM
        with ngs.TaskManager():
            pts_prism = region.mesh.MapToAllElements({ngs.ET.PRISM: prism_rule2}, region)
            pmat_prism = cf(pts_prism)

        # HEX
        with ngs.TaskManager():
            pts_hex = region.mesh.MapToAllElements({ngs.ET.HEX: hex_rule2}, region)
            pmat_hex = cf(pts_hex)

        pmat = np.concatenate((pmat, pmat_pyra, pmat_prism, pmat_hex))
        pmat = pmat.reshape(-1, ndof, comps)
        if self.mesh_data.el3d_bitarray is not None:
            pmat = _mask_blocks(pmat, region.mesh.ngmesh.Elements3D().NumPy(), region,
                                self.mesh_data.el3d_bitarray, [(5, 13), (6, 15), (8, 20)])

        is_complex = cf.is_complex

        if not is_complex:
            # vals[i, :, k] = V @ pmat[i, :, k] in one product, written straight into the output
            V = vandermonde_3d(order)
            I, L = pmat.shape[0], V.shape[0]
            ret = np.empty(3 + I * L * comps, dtype=np.float32)
            ret[:3] = (cf.dim, order, 0.0)
            ret[3:].reshape(I, L, comps)[...] = np.matmul(V, pmat)
            vmin, vmax = _value_range(pmat.reshape(-1, comps))
            return ret, vmin, vmax

        with ngs.TaskManager():
            V_inv = vandermonde_3d(order).T
            I, K, L = pmat.shape[0], pmat.shape[2], V_inv.shape[1]

            ibmat = ngs.Matrix(V_inv.T)  # note the transpose for matching dimensions

            if is_complex:
                vals = np.zeros((I, L, K * 2), dtype=np.float32)
                for k in range(K):
                    ngsmat_re = ngs.Matrix(pmat[:, :, k].real.T.copy())
                    ngsmat_im = ngs.Matrix(pmat[:, :, k].imag.T.copy())
                    vals[:, :, k * 2] = np.array(ibmat * ngsmat_re).T
                    vals[:, :, k * 2 + 1] = np.array(ibmat * ngsmat_im).T
            else:
                vals = np.zeros((I, L, K))
                for k in range(K):
                    ngsmat = ngs.Matrix(pmat[:, :, k].T)
                    result = ibmat * ngsmat
                    vals[:, :, k] = np.array(result).T

        if is_complex:
            pmat_abs = np.abs(pmat)
            minval = np.min(pmat_abs, axis=(0, 1))
            maxval = np.max(pmat_abs, axis=(0, 1))
            if comps > 1:
                minval = -maxval
            norm = np.linalg.norm(pmat_abs, axis=2)
        else:
            minval = np.min(pmat, axis=(0, 1))
            maxval = np.max(pmat, axis=(0, 1))
            if comps > 1:
                norm = np.linalg.norm(pmat, axis=2)
            else:
                norm = np.abs(pmat)
        vmin = [float(np.min(norm))] + [float(v) for v in minval]
        vmax = [float(np.max(norm))] + [float(v) for v in maxval]

        ret = np.concatenate(
            ([np.float32(cf.dim), np.float32(order), np.float32(1.0 if is_complex else 0.0)], vals.reshape(-1)),
            dtype=np.float32,
        )
        return ret, vmin, vmax
    
def _value_range(values):
    """([min norm, min per component], [max norm, max per component]) of the (n, comps)
    *values*, in chunks on threads (numpy releases the GIL in the reductions)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    def part(a):
        n2 = np.einsum("ij,ij->i", a, a)
        return a.min(axis=0), a.max(axis=0), n2.min(), n2.max()

    n = min(os.cpu_count() or 1, max(1, len(values) // 100_000))
    if n == 1:
        parts = [part(values)]
    else:
        with ThreadPoolExecutor(n) as ex:
            parts = list(ex.map(part, np.array_split(values, n)))
    minval = np.min([q[0] for q in parts], axis=0)
    maxval = np.max([q[1] for q in parts], axis=0)
    vmin = [float(np.sqrt(min(q[2] for q in parts)))] + [float(v) for v in minval]
    vmax = [float(np.sqrt(max(q[3] for q in parts)))] + [float(v) for v in maxval]
    return vmin, vmax


_vandermonde_mats = {}
_vandermonde_1d_mats = {}
_vandermonde_trig_mats = {}
_vandermonde_hex_mats = {}
_vandermonde_prism_mats = {}


def vandermonde_3d(order):
    if order in _vandermonde_mats:
        return _vandermonde_mats[order]
    basis_indices = [
        (order - i - j - k, k, j, i)
        for i in range(order + 1)
        for j in range(order + 1 - i)
        for k in range(order + 1 - i - j)
    ]
    n = len(basis_indices)
    V = np.zeros((n, n))
    for r, (i, j, k, l) in enumerate(basis_indices):
        for c, (a, b, c2, d) in enumerate(basis_indices):
            multinom_coef = math.factorial(order) / (
                math.factorial(a) * math.factorial(b) * math.factorial(c2) * math.factorial(d)
            )
            V[r, c] = (
                multinom_coef
                * (i / order) ** a
                * (j / order) ** b
                * (k / order) ** c2
                * (l / order) ** d
            )
    _vandermonde_mats[order] = np.linalg.inv(V)
    return _vandermonde_mats[order]


def vandermonde_1d(order):
    if order in _vandermonde_1d_mats:
        return _vandermonde_1d_mats[order]
    n = order
    ndof = n + 1
    V = np.zeros((ndof, ndof))
    for r in range(ndof):
        t = r / n
        for c in range(ndof):
            V[r, c] = math.comb(n, c) * t**c * (1 - t)**(n - c)
    _vandermonde_1d_mats[order] = np.linalg.inv(V)
    return _vandermonde_1d_mats[order]


def vandermonde_trig(order):
    if order in _vandermonde_trig_mats:
        return _vandermonde_trig_mats[order]
    basis_indices = [
        (order - j - k, k, j)
        for j in range(order + 1)
        for k in range(order + 1 - j)
    ]
    n = len(basis_indices)
    V = np.zeros((n, n))
    for r, (ri, rj, rk) in enumerate(basis_indices):
        x, y = ri / order, rj / order
        for c, (a, b, c2) in enumerate(basis_indices):
            coef = math.factorial(order) / (
                math.factorial(a) * math.factorial(b) * math.factorial(c2)
            )
            V[r, c] = coef * x**a * y**b * (1 - x - y)**c2
    _vandermonde_trig_mats[order] = np.linalg.inv(V)
    return _vandermonde_trig_mats[order]


def vandermonde_hex(order):
    if order in _vandermonde_hex_mats:
        return _vandermonde_hex_mats[order]
    V1d = np.linalg.inv(vandermonde_1d(order))
    V_hex = np.kron(np.kron(V1d, V1d), V1d)
    _vandermonde_hex_mats[order] = np.linalg.inv(V_hex)
    return _vandermonde_hex_mats[order]


def vandermonde_prism(order):
    if order in _vandermonde_prism_mats:
        return _vandermonde_prism_mats[order]
    V_trig = np.linalg.inv(vandermonde_trig(order))
    V_1d = np.linalg.inv(vandermonde_1d(order))
    V_prism = np.kron(V_1d, V_trig)
    _vandermonde_prism_mats[order] = np.linalg.inv(V_prism)
    return _vandermonde_prism_mats[order]


_hex_intrules = {}


def get_hex_intrule(order):
    if order in _hex_intrules:
        return _hex_intrules[order]
    import ngsolve as ngs
    n = order
    pts = []
    for iz in range(n + 1):
        for iy in range(n + 1):
            for ix in range(n + 1):
                pts.append((ix / n, iy / n, iz / n))
    _hex_intrules[order] = ngs.IntegrationRule(pts)
    return _hex_intrules[order]


_prism_intrules = {}


def get_prism_intrule(order):
    if order in _prism_intrules:
        return _prism_intrules[order]
    import ngsolve as ngs
    n = order
    pts = []
    for l in range(n + 1):
        for j in range(n + 1):
            for k in range(n + 1 - j):
                a = n - j - k
                pts.append((a / n, k / n, l / n))
    _prism_intrules[order] = ngs.IntegrationRule(pts)
    return _prism_intrules[order]


_pyramid_intrules = {}


def get_pyramid_intrule(order):
    """Hex nodes in the collapsed coordinates (x/(1-z), y/(1-z), z) of the pyramid,
    in the storage order of get_hex_intrule."""
    if order in _pyramid_intrules:
        return _pyramid_intrules[order]
    import ngsolve as ngs
    pts = [(u * (1 - w), v * (1 - w), w) for u, v, w in (ip.point for ip in get_hex_intrule(order))]
    _pyramid_intrules[order] = ngs.IntegrationRule(pts, [0] * len(pts))
    return _pyramid_intrules[order]


class FunctionUniform(UniformBase):
    _binding = Binding.FUNCTION_SETTINGS
    _fields_ = [
        ("component", ct.c_int32),
        ("padding", ct.c_uint32*3),
    ]
    
class FunctionSettings(BaseRenderer):
    def __init__(self, component):
        super().__init__()
        self._component = component
        self.uniform = None

    def update(self, options: RenderOptions):
        if self.uniform is None:
            self.uniform = FunctionUniform(component=self._component)
            self.uniform.update_buffer()

    def get_bindings(self):
        return self.uniform.get_bindings()
        
    @property
    def component(self):
        return self._component
        
    @component.setter
    def component(self, value):
        self._component = value
        if self.uniform is not None:
            self.uniform.component = value
            self.uniform.update_buffer()


def _colormap_range_interactions(data, colormap):
    """Autoscaled range per Component (and complex Mode), proposed to the Colormap folder,
    which applies it while its Autoscale is on."""
    from webgpu.colormap import _clean_autoscale_range
    from webgpu.export.gui import VarTarget, Write, gui_interaction

    if data is None or colormap is None or (data.num_components <= 1 and not data.is_complex):
        return []
    components = range(-1, data.num_components) if data.num_components > 1 else [0]
    # complex: Real, Imag rotate the phase, Abs, Arg
    modes = ([ComplexSettings.PHASE_ROTATE, ComplexSettings.PHASE_ROTATE,
              ComplexSettings.ABS, ComplexSettings.ARG] if data.is_complex else [None])
    table = []
    for mode in modes:
        row = []
        for comp in components:
            lo, hi = _clean_autoscale_range(*data.value_range(comp, mode))
            if colormap.fixed_min is not None:
                lo = colormap.fixed_min
            if colormap.fixed_max is not None:
                hi = colormap.fixed_max
            row.append([float(lo), float(hi)])
        table.append(row)
    index = "component + 1" if data.num_components > 1 else "0"
    # the animation always rotates the phase
    mode = "animate ? 0 : cmode" if data.is_complex else "0"
    entry = f"{json.dumps(table)}[{mode}][{index}]"
    triggers = (["cmode", "animate"] if data.is_complex else []) + (
        ["component"] if data.num_components > 1 else [])
    writes = [Write(targets=[VarTarget(var, folder="Colormap")], expr=f"{entry}[{i}]", trigger=trigger)
              for trigger in triggers for i, var in enumerate(("amin", "amax"))]
    return [gui_interaction("Function", [], writes)]


def _complex_phase_export_interactions(uniforms_with_mode, registry, label="Function", state=None):
    """Build a generic gui Interaction for complex visualization.

    uniforms_with_mode: iterable of (uniform_obj, has_mode_field).
    has_mode_field=True for ComplexUniform (mode @ offset 0, phase @ 4),
    False for ShapeComplexUniform (phase @ 0, no mode).
    state: ComplexSettings the controls start from.

    Emits: Mode dropdown (if any mode-carrying uniform), Phase slider,
    Animate checkbox, Speed slider.
    """
    from webgpu.export.gui import (
        gui_interaction, Checkbox, Slider, Dropdown, Write, Target,
    )

    phase_targets = []
    mode_targets = []
    for u, has_mode in uniforms_with_mode:
        if u is None:
            continue
        buf = getattr(u, "_buffer", None)
        if buf is None:
            continue
        key = id(buf)
        if key not in registry._buffers:
            continue
        buf_id = registry._buffers[key][0]
        phase_targets.append(Target(buf_id, offset=4 if has_mode else 0, dtype="f32"))
        if has_mode:
            mode_targets.append(Target(buf_id, offset=0, dtype="u32"))
    if not phase_targets:
        return []

    cmode, phase, animate, speed = 0, 0.0, False, 1.0
    if state is not None:
        animate, speed = state.animate, state.speed
        if state.mode == ComplexSettings.ABS:
            cmode = 2
        elif state.mode == ComplexSettings.ARG:
            cmode = 3
        elif abs(state.phase + math.pi / 2) < 1e-6:
            cmode = 1
        else:
            phase = state.phase % (2 * math.pi)

    controls = []
    writes = []
    if mode_targets:
        # 0=Real (PHASE_ROTATE,phase=0), 1=Imag (PHASE_ROTATE,phase=-pi/2),
        # 2=Abs (mode=ABS), 3=Arg (mode=ARG).
        controls.append(Dropdown(
            var="cmode", name="Mode",
            options={"Real": 0, "Imag": 1, "Abs": 2, "Arg": 3},
            default=cmode, setting="function.complex_mode",
            setting_expr='["real", "imag", "abs", "arg"][cmode]',
        ))
        # Map cmode -> shader mode: 0,1 -> 0; 2 -> 1; 3 -> 2.
        for trigger in ("cmode", "animate"):
            writes.append(Write(
                targets=mode_targets,
                expr="cmode <= 1 ? 0 : (cmode - 1)",
                when="!animate", trigger=trigger,
            ))

    # Real/Imag: Re(z e^{i phase}), Imag is Real shifted by -pi/2
    phase_expr = "(cmode == 1 ? -Math.PI/2 : 0) + phase" if mode_targets else "phase"
    for trigger in (["cmode", "phase", "animate"] if mode_targets else ["phase", "animate"]):
        writes.append(Write(
            targets=phase_targets, expr=phase_expr,
            when="cmode <= 1 && !animate" if mode_targets else "!animate", trigger=trigger,
        ))
    controls.append(Slider(var="phase", name="Phase", default=phase, min=0.0, max=6.283, step=0.01,
                           visible_if="cmode <= 1 && !animate" if mode_targets else "!animate",
                           setting="function.phase"))
    controls.append(Checkbox(var="animate", name="Animate phase", default=animate, setting="function.animate"))
    controls.append(Slider(var="speed", name="Speed", default=speed, min=0.1, max=5.0, step=0.1,
                           visible_if="animate", setting="function.speed"))
    writes.append(Write(
        targets=phase_targets,
        expr="(t*speed*2*Math.PI) % (2*Math.PI)",
        when="animate",
    ))
    if mode_targets:
        # Force PHASE_ROTATE mode while animating.
        writes.append(Write(
            targets=mode_targets, value=0,
            when="animate", trigger="animate",
        ))
    return [gui_interaction(label, controls, writes)]


def _component_export_interactions(uniform, dim, registry, label="Function",
                                   colormap_uniform=None, minval=None, maxval=None):
    """Dropdown to select the active component (i32 at offset 0)."""
    from webgpu.export.gui import gui_interaction, Dropdown, Write, Target

    if uniform is None or dim <= 1:
        return []
    buf = getattr(uniform, "_buffer", None)
    if buf is None:
        return []
    key = id(buf)
    if key not in registry._buffers:
        return []
    buf_id = registry._buffers[key][0]
    options = {"Norm": -1}
    for d in range(dim):
        options[str(d)] = d
    writes = [Write(targets=[Target(buf_id, offset=0, dtype="i32")],
                    expr="component", trigger="component")]
    if colormap_uniform is not None and minval is not None and maxval is not None:
        cmap_buf = getattr(colormap_uniform, "_buffer", None)
        if cmap_buf is not None:
            cmap_key = id(cmap_buf)
            if cmap_key in registry._buffers:
                cmap_buf_id = registry._buffers[cmap_key][0]
                min_arr = "[" + ", ".join(str(float(v)) for v in minval) + "]"
                max_arr = "[" + ", ".join(str(float(v)) for v in maxval) + "]"
                writes.append(Write(
                    targets=[Target(cmap_buf_id, offset=0, dtype="f32")],
                    expr=f"{min_arr}[component + 1]",
                    trigger="component",
                ))
                writes.append(Write(
                    targets=[Target(cmap_buf_id, offset=4, dtype="f32")],
                    expr=f"{max_arr}[component + 1]",
                    trigger="component",
                ))
    return [gui_interaction(
        label,
        [Dropdown(var="component", name="Component", options=options, default=-1,
                  setting="function.component")],
        writes,
    )]


def _shrink_export_interactions(uniform, registry, label="Display", offset=4):
    """Slider for the shrink field (f32) of a uniform buffer."""
    from webgpu.export.gui import gui_interaction, Slider, Write, Target

    if uniform is None:
        return []
    buf = getattr(uniform, "_buffer", None)
    if buf is None:
        return []
    key = id(buf)
    if key not in registry._buffers:
        return []
    buf_id = registry._buffers[key][0]
    return [gui_interaction(
        label,
        [Slider(var="shrink", name="Shrink", default=1.0, min=0.0, max=1.0, step=0.01)],
        [Write(targets=[Target(buf_id, offset=offset, dtype="f32")],
               expr="shrink", trigger="shrink")],
    )]


class ComplexUniform(UniformBase):
    _binding = Binding.COMPLEX_SETTINGS
    _fields_ = [
        ("mode", ct.c_uint32),      # 0=PhaseRotate, 1=Abs, 2=Arg
        ("phase", ct.c_float),      # phase angle for mode 0
        ("padding", ct.c_uint32*2),
    ]


class ComplexSettings(BaseRenderer):
    PHASE_ROTATE = 0
    ABS = 1
    ARG = 2

    def __init__(self, mode=0, phase=0.0):
        super().__init__()
        self._mode = mode
        self._phase = phase
        self.animate = False  # initial state of the GUI phase animation
        self.speed = 1.0
        self.uniform = None

    def update(self, options: RenderOptions):
        if self.uniform is None:
            self.uniform = ComplexUniform(mode=self._mode, phase=self._phase)
            self.uniform.update_buffer()

    def get_bindings(self):
        return self.uniform.get_bindings()

    @property
    def mode(self):
        return self._mode

    @mode.setter
    def mode(self, value):
        self._mode = value
        if self.uniform is not None:
            self.uniform.mode = value
            self.uniform.update_buffer()

    @property
    def phase(self):
        return self._phase

    @phase.setter
    def phase(self, value):
        self._phase = value
        if self.uniform is not None:
            self.uniform.phase = value
            self.uniform.update_buffer()


class PhaseAnimation:
    """Sweeps the complex phase uniform and re-renders the scene."""

    def __init__(self, complex_settings, scene, speed=1.0, fps=60):
        self.complex_settings = complex_settings
        self.scene = scene
        self.speed = speed
        self._fps = fps
        self._running = False
        self._thread = None

    def start(self):
        if self._running:
            return
        self.complex_settings.mode = ComplexSettings.PHASE_ROTATE
        self._running = True
        self._t0 = time.time()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        self._thread = None

    @property
    def running(self):
        return self._running

    def _loop(self):
        while self._running:
            t = time.time() - self._t0
            phase = (t * self.speed * 2 * math.pi) % (2 * math.pi)
            self.complex_settings.phase = phase
            self.scene.render()
            time.sleep(1 / self._fps)


def _bind_component_param(renderer):
    """Auto-bind to FunctionData's shared component_param.

    Works with any renderer that exposes ``data``, ``gpu_objects.settings``,
    ``gpu_objects.colormap``, and ``_gui_params``.
    """
    param = renderer.data.component_param
    if param is None:
        return
    # the colormap range follows via _colormap_range_interactions
    param.bind(renderer.gpu_objects.settings, "component")
    renderer._gui_params.append(param)


class CFRenderer(BaseMeshElements2d):
    """Use "vertices", "index" and "trig_function_values" buffers to render a mesh"""
    _display_toggle = ("surface", "Surface")

    fragment_entry_point = "fragmentTrig"
    select_entry_point = "select2dElement"

    def __init__(
        self,
        data: FunctionData,
        component=None,
        label="CFRenderer",
        clipping: Clipping = None,
        colormap: Colormap = None,
        symmetry=None,
    ):
        super().__init__(data=data.mesh_data, label=label, clipping=clipping, symmetry=symmetry)
        self.data = data
        self.gpu_objects.colormap = colormap or Colormap()
        self._on_component_change = []
        if component is None:
            component = -1 if self.data.num_components > 1 else 0
        self.gpu_objects.settings = FunctionSettings(component=component)
        self.gpu_objects.complex_settings = ComplexSettings()
        self._phase_animation = None
        self._scene = None
        self._anim_speed = 1.0
        self._gui_params = []
        self._bind_component_param()

    def _bind_component_param(self):
        """Auto-bind to FunctionData's shared component_param."""
        _bind_component_param(self)
        
    @property
    def colormap(self):
        return self.gpu_objects.colormap

    @colormap.setter
    def colormap(self, value: Colormap):
        self.gpu_objects.colormap = value
        
    @property
    def component(self):
        return self.gpu_objects.settings.component

    def update(self, options: RenderOptions):
        self.data.update(options)
        if self.data.data_2d is None:
            self.active = False
            return
        super().update(options)
        if self.gpu_objects.colormap.autoscale:
            self.gpu_objects.colormap.widen_range(
                *self.data.value_range(self.component, self.gpu_objects.complex_settings.mode),
                timestamp=options.timestamp,
            )
        self.shader_defines["MAX_EVAL_ORDER"] = self.data.order

    def on_component_change(self, callback):
        self._on_component_change.append(callback)

    def get_bounding_box(self):
        bbox = self.data.get_bounding_box()
        if self.symmetry:
            bbox = self.symmetry.expand_bbox(bbox)
        return bbox

    @deprecated("Use set_component instead")
    def change_cf_dim(self, value):
        self.set_component(value)
        
    def set_component(self, component: int):
        self.gpu_objects.settings.component = component
        for cb in self._on_component_change:
            cb(component)
        # the values stay, only the colormap range follows the component
        super().set_needs_update()

    def set_complex_mode(self, mode):
        """Set complex visualization mode: 'real', 'imag', 'abs', 'arg'"""
        import math
        mode_map = {
            "real": (ComplexSettings.PHASE_ROTATE, 0.0),
            "imag": (ComplexSettings.PHASE_ROTATE, -math.pi / 2),
            "abs": (ComplexSettings.ABS, None),
            "arg": (ComplexSettings.ARG, None),
        }
        if isinstance(mode, str):
            shader_mode, phase = mode_map[mode.lower()]
        else:
            shader_mode, phase = mode, None
        self.gpu_objects.complex_settings.mode = shader_mode
        if phase is not None:
            self.gpu_objects.complex_settings.phase = phase

    def set_phase(self, phase: float):
        """Set the phase angle for complex animate mode"""
        self.gpu_objects.complex_settings.phase = phase

    def animate_phase(self, scene=None, speed=1.0, fps=60):
        """Start phase-sweep animation."""
        scene = scene or self._scene
        if scene is None:
            raise ValueError("No scene available. Pass scene or call from a Draw()-created renderer.")
        self.stop_animation()
        self._phase_animation = PhaseAnimation(
            self.gpu_objects.complex_settings, scene, speed=speed, fps=fps
        )
        self._phase_animation.start()

    def stop_animation(self):
        """Stop phase-sweep animation."""
        if self._phase_animation is not None:
            self._phase_animation.stop()
            self._phase_animation = None

    def _set_phase_from_gui(self, value):
        self.gpu_objects.complex_settings.mode = ComplexSettings.PHASE_ROTATE
        self.set_phase(value)
        if self._scene:
            self._scene.render()

    def _set_speed_from_gui(self, value):
        self._anim_speed = value
        if self._phase_animation is not None:
            self._phase_animation.speed = value

    def _toggle_animation(self, value):
        if value:
            self.animate_phase(speed=self._anim_speed)
        else:
            self.stop_animation()
            self.set_complex_mode("real")
            if self._scene:
                self._scene.render()

    def get_bindings(self):
        return [
            *super().get_bindings(),
            *self.gpu_objects.colormap.get_bindings(),
            *self.gpu_objects.settings.get_bindings(),
            BufferBinding(Binding.FUNCTION_VALUES_2D, self._buffers["data_2d"]),
        ]

    def get_export_interactions(self, options, buffer_registry):
        out = list(super().get_export_interactions(options, buffer_registry))
        if self.data.is_complex:
            out += _complex_phase_export_interactions(
                [(self.gpu_objects.complex_settings.uniform, True)],
                buffer_registry,
                state=self.gpu_objects.complex_settings,
            )
        out += _colormap_range_interactions(self.data, self.gpu_objects.colormap)
        return out

    def set_needs_update(self):
        self.data.set_needs_update()
        super().set_needs_update()


class VectorCFRenderer(VectorRenderer):
    def __init__(
        self,
        cf: "ngs.CoefficientFunction",
        mesh: "ngs.Mesh",
        grid_size=20,
        size=None,
    ):
        # calling super-super class to not create points and vectors
        BaseVectorRenderer.__init__(self)
        self.scale_with_vector_length = False
        self.cf = cf
        self.mesh = mesh
        # this somehow segfaults in pyodide?
        self.grid_size = grid_size
        self.size = size

    def get_bounding_box(self):
        bb = self.mesh.ngmesh.bounding_box
        pmin = [bb[0][0], bb[0][1], bb[0][2]]
        pmax = [bb[1][0], bb[1][1], bb[1][2]]
        return (pmin, pmax)

    def redraw(self, timestamp=None):
        super().redraw(timestamp=timestamp, cf=self.cf, mesh=self.mesh, grid_size=self.grid_size)

    def create_vector_data(self):
        bb = self.mesh.ngmesh.bounding_box
        self.bounding_box = np.array(
            [[bb[0][0], bb[0][1], bb[0][2]], [bb[1][0], bb[1][1], bb[1][2]]]
        )
        vs = np.linspace(
            self.bounding_box[0][0],
            self.bounding_box[1][0],
            self.grid_size + 1,
            endpoint=False,
        )[1:]
        points = np.meshgrid(vs, vs)
        xvals = points[0].flatten()
        yvals = points[1].flatten()
        x_range = self.bounding_box[1][0] - self.bounding_box[0][0]
        self.size = self.size or 0.8 * x_range / (self.grid_size + 1)
        mpts_ = self.mesh(xvals, yvals, 0.0)
        pts, mpts = [], []
        for i in range(len(xvals)):
            if mpts_[i]["nr"] != -1:
                mpts.append(mpts_[i])
                pts.append([xvals[i], yvals[i], 0.0])
        self.points = np.array(pts, dtype=np.float32).reshape(-1)
        values = self.cf(mpts)
        self.vectors = np.array(
            [values[:, 0], values[:, 1], np.zeros_like(values[:, 0])], dtype=np.float32
        ).T.reshape(-1)


class FieldLinesCPU(ShapeRenderer):
    """Fieldlines integrated on the CPU by netgen, also for 2d meshes."""

    def __init__(
        self,
        cf,
        start_region: "ngs.Region | ngs.Mesh",
        num_lines: int = 100,
        length: float = 0.5,
        max_points_per_line: float = 500,
        thickness: float = 0.0015,
        tolerance: float = 0.0005,
        direction: int = 0,
        colormap=None,
        clipping=None,
        seed: int | None = None,
    ):
        import ngsolve as ngs
        self.fieldline_options = {
            "thickness": thickness,
            "num_lines": num_lines,
            "length": length,
            "max_points_per_line": max_points_per_line,
            "tolerance": tolerance,
            "direction": direction,
        }
        self.seed = seed
        self.cf = cf
        if isinstance(start_region, ngs.Mesh):
            self.mesh = start_region
            self.start_region = start_region.Materials(".*")
        else:
            self.start_region = start_region
            self.mesh = start_region.mesh

        bbox = self.mesh.ngmesh.bounding_box
        thickness = (bbox[1] - bbox[0]).Norm() * thickness

        cyl = generate_cylinder(8, thickness, 1.0, top_face=False, bottom_face=False)

        super().__init__(cyl, None, None, colormap=colormap, clipping=clipping)
        self.scale_mode = ShapeRenderer.SCALE_Z

    def get_bounding_box(self):
        pmin, pmax = self.mesh.ngmesh.bounding_box
        return ([pmin[0], pmin[1], pmin[2]], [pmax[0], pmax[1], pmax[2]])

    def update(self, options):
        import numpy as np
        from ngsolve.webgui import FieldLines

        if not self.needs_update:
            return

        if self.seed is not None:
            np.random.seed(self.seed)
        data = FieldLines(self.cf, self.start_region, **self.fieldline_options)
        bbox = self.mesh.ngmesh.bounding_box
        thickness = (bbox[1] - bbox[0]).Norm() * self.fieldline_options["thickness"]
        self.shape_data = generate_cylinder(8, thickness, 1.0, top_face=False, bottom_face=False)

        self.positions = data["pstart"]
        self.directions = data["pend"]
        self.directions = self.directions - self.positions
        self.values = data["value"]
        super().update(options)


# GPU fieldlines, imported last: fieldlines.py imports from this module
from .fieldlines import FieldLines  # noqa: E402
