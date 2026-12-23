"""Views of a region share the mesh data of the whole mesh through maps of
their elements to the global ones (MeshStore)."""

import ctypes
import time
from types import SimpleNamespace

import numpy as np
import ngsolve as ngs

from ngsolve_webgpu.cf import evaluate_cf
from ngsolve_webgpu.mesh import POINTINDEX_BASE, MeshBuffers, _MeshMetaData


def _view(mesh):
    mb = MeshBuffers(mesh)
    mb.need_3d = True
    mb.update(SimpleNamespace(timestamp=time.time()))
    meta = _MeshMetaData.from_buffer_copy(mb.cpu_data)
    body = np.frombuffer(mb.cpu_data[ctypes.sizeof(meta):], dtype=np.uint32)
    return mb, meta, body


def _blocks(data):
    """Blocks of 2D data by block id (a quad once per half), layout of eval/trig_layout.wgsl."""
    ncomp, p, cplx, q = (int(v) for v in data[:4])
    nt = int(data[4:5].view(np.uint32)[0])
    n = ncomp * (1 + cplx)
    trig_size = (p + 1) * (p + 2) // 2 * n
    trigs = data[5 : 5 + nt * trig_size].reshape(nt, -1)
    quads = data[5 + nt * trig_size :].reshape(-1, (q + 1) ** 2 * n)
    return list(trigs) + [b for b in quads for _ in range(2)]


def test_region_view_maps_into_shared_curvature():
    from netgen.geom2d import CSG2d, Circle

    geo = CSG2d()
    inner = Circle((0, 0), 0.5, mat="inner", bc="i")
    geo.Add(Circle((0, 0), 1, mat="outer", bc="o") - inner)
    geo.Add(inner)
    mesh = ngs.Mesh(geo.GenerateMesh(maxh=0.3, quad_dominated=True))
    mesh.Curve(3)
    full, _, _ = _view(mesh)
    region = mesh.Materials("inner")
    mb, meta, body = _view(region)
    store = mb._store.data
    assert mb._store is full._store and meta.num_quads > 0

    glob = _blocks(store.curvature_2d)
    local = _blocks(evaluate_cf(ngs.CF((ngs.x, ngs.y, ngs.z)), region, store.order)[0])
    map_2d = body[meta.offset_map_2d : meta.offset_map_3d]
    assert len(map_2d) == len(local) < len(glob)
    for b, g in enumerate(map_2d):
        np.testing.assert_allclose(local[b], glob[g])


def test_region_view_maps_into_shared_true_map():
    from netgen.occ import Glue, IdentificationType, Pnt, Sphere, gp_Trsf

    sphere, sphere2 = Sphere(Pnt(0, 0, 0), 1), Sphere(Pnt(0, 0, 0), 1.1)
    sphere.faces[0].Identify(sphere2.faces[0], "cs", IdentificationType.CLOSESURFACES,
                             trafo=gp_Trsf.Scale((0, 0, 0), 1.1))
    shell = (sphere2 - sphere).mat("shell")
    mesh = Glue([shell, sphere.mat("core")]).GenerateMesh(maxh=0.5)
    mesh.Curve(3)
    mb, meta, body = _view(mesh.Materials("shell"))
    store = mb._store.data

    data_3d = body[meta.offset_3d_data : meta.offset_map_2d]
    map_3d = body[meta.offset_map_3d :]
    n = int(data_3d[0])
    assert 0 < n == len(map_3d) < mesh.ne
    nodes = (mesh.ngmesh.Elements3D().NumPy()["nodes"][map_3d, :4] - POINTINDEX_BASE).astype(np.uint32)
    np.testing.assert_array_equal(data_3d[5 : 5 + 5 * n].reshape(n, 5)[:, :4], nodes)
    # curved elements come first in the draw order and have true map coefficients
    curved = data_3d[5 + 5 * n : 5 + 5 * n + meta.num_curved_3d]
    assert meta.num_curved_3d > 0 and store.true_map[map_3d[curved]].all()
