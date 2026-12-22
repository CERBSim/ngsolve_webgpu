"""Visual regression tests for vector field rendering."""


class TestVectors:
    """Vector field rendering tests."""

    def test_draw_vectors_2d(self, webgpu_env):
        import ngsolve as ngs
        from ngsolve_webgpu.jupyter import Draw

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.3))
        cf = ngs.CF((ngs.x, ngs.y))
        scene = Draw(cf, mesh, width=600, height=600, vectors=True)

        webgpu_env.assert_min_fps(scene, min_fps=60, label="vectors 2D")
        webgpu_env.assert_matches_baseline(scene, "vectors_2d.png")

    def test_draw_vectors_grid_size(self, webgpu_env):
        import ngsolve as ngs
        from ngsolve_webgpu.jupyter import Draw

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.3))
        cf = ngs.CF((ngs.x, ngs.y))
        scene = Draw(cf, mesh, width=600, height=600, vectors={"grid_size": 10})

        webgpu_env.assert_matches_baseline(scene, "vectors_grid_size.png")

    def test_surface_vectors_direct(self, webgpu_env):
        import ngsolve as ngs
        import webgpu.jupyter as wj
        from ngsolve_webgpu.mesh import MeshData
        from ngsolve_webgpu.cf import FunctionData
        from ngsolve_webgpu.vectors import SurfaceVectors

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_cube.GenerateMesh(maxh=0.5))
        mesh_data = MeshData(mesh)
        cf = ngs.CF((ngs.x, ngs.y, ngs.z))
        function_data = FunctionData(mesh_data, cf, order=2)
        renderer = SurfaceVectors(function_data, grid_size=20)
        scene = wj.Draw([renderer], 600, 600)

        webgpu_env.assert_matches_baseline(scene, "surface_vectors_direct.png")

    def test_surface_vectors_deformed(self, webgpu_env):
        import ngsolve as ngs
        import webgpu.jupyter as wj
        from ngsolve_webgpu.mesh import MeshData
        from ngsolve_webgpu.cf import FunctionData
        from ngsolve_webgpu.vectors import SurfaceVectors

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.5))
        mesh_data = MeshData(mesh)
        mesh_data.deformation_data = FunctionData(mesh_data, ngs.CF((0, 0.4 * ngs.sin(5 * ngs.x), 0)), order=3)
        renderer = SurfaceVectors(FunctionData(mesh_data, ngs.CF((1, ngs.x, 0)), order=2), grid_size=20)
        scene = wj.Draw([renderer], 600, 600)

        webgpu_env.assert_matches_baseline(scene, "surface_vectors_deformed.png")

    def test_surface_vectors_symmetry(self, webgpu_env):
        import ngsolve as ngs
        import webgpu.jupyter as wj
        from ngsolve_webgpu.mesh import MeshData
        from ngsolve_webgpu.cf import FunctionData
        from ngsolve_webgpu.symmetry import Symmetry
        from ngsolve_webgpu.vectors import SurfaceVectors

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.5))
        sym = Symmetry()
        sym.mirror_x()
        function_data = FunctionData(MeshData(mesh), ngs.CF((1, ngs.x, 0)), order=2)
        renderer = SurfaceVectors(function_data, grid_size=20, symmetry=sym)
        scene = wj.Draw([renderer], 600, 600)

        webgpu_env.assert_matches_baseline(scene, "surface_vectors_symmetry.png")

    def test_surface_vectors_flat_quads(self, webgpu_env):
        import ngsolve as ngs
        import numpy as np
        import webgpu.jupyter as wj
        from ngsolve_webgpu.mesh import MeshData
        from ngsolve_webgpu.cf import FunctionData
        from ngsolve_webgpu.symmetry import Symmetry
        from ngsolve_webgpu.vectors import SurfaceVectors
        from webgpu.utils import read_buffer

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.5, quad_dominated=True))
        sym = Symmetry()
        sym.mirror_x()  # computes the arrows in Python
        function_data = FunctionData(MeshData(mesh), ngs.CF((ngs.x, ngs.y, 0)), order=1)
        renderer = SurfaceVectors(function_data, grid_size=10, symmetry=sym, scale_by_value=True)
        wj.Draw([renderer], 600, 600)

        arrows = read_buffer(renderer._arrows, np.float32).reshape(-1, 7)[:renderer.n_vectors]
        assert len(arrows) > 0
        assert np.allclose(arrows[:, 4:7], arrows[:, :3], atol=1e-5)

    def test_surface_vectors_curved_order(self, webgpu_env):
        import ngsolve as ngs
        import webgpu.jupyter as wj
        from ngsolve_webgpu.mesh import MeshData
        from ngsolve_webgpu.cf import FunctionData
        from ngsolve_webgpu.vectors import SurfaceVectors

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_cube.GenerateMesh(maxh=0.5))
        mesh.Curve(5)
        cf = ngs.CF((ngs.x, ngs.y, ngs.z))
        function_data = FunctionData(MeshData(mesh), cf, order=2)
        renderer = SurfaceVectors(function_data, grid_size=20)
        # drive the real path so the mesh data (hence curve order) is built
        scene = wj.Draw([renderer], 600, 600)
        scene._use_js_engine = True
        webgpu_env.readback_texture(scene, webgpu_env.output_dir / "curved_order.png")

        defines = renderer._eval_order_defines()
        assert defines["MAX_EVAL_ORDER_VEC3"] >= 5, (
            f"shader vec3 order {defines['MAX_EVAL_ORDER_VEC3']} must cover the "
            f"mesh curve order (5); too small => curved corners degenerate => "
            f"zero arrows counted"
        )

    def test_clipping_vectors_direct(self, webgpu_env):
        import ngsolve as ngs
        import webgpu.jupyter as wj
        from ngsolve_webgpu.mesh import MeshData
        from ngsolve_webgpu.cf import FunctionData
        from ngsolve_webgpu.vectors import ClippingVectors
        from webgpu.clipping import Clipping

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_cube.GenerateMesh(maxh=0.5))
        mesh_data = MeshData(mesh)
        cf = ngs.CF((ngs.x, ngs.y, ngs.z))
        function_data = FunctionData(mesh_data, cf, order=2)
        clipping = Clipping()
        clipping.mode = clipping.Mode.PLANE
        clipping.center = [0.5, 0.5, 0.5]
        renderer = ClippingVectors(function_data, grid_size=20, clipping=clipping)
        scene = wj.Draw([renderer], 600, 600)

        webgpu_env.assert_matches_baseline(scene, "clipping_vectors_direct.png")

    def test_clipping_vectors_mixed_elements(self, webgpu_env):
        import ngsolve as ngs
        import webgpu.jupyter as wj
        from netgen.occ import Box, Pnt, OCCGeometry
        from netgen.meshing import BoundaryLayerParameters
        from ngsolve_webgpu.mesh import MeshData
        from ngsolve_webgpu.cf import FunctionData
        from ngsolve_webgpu.vectors import ClippingVectors
        from webgpu.clipping import Clipping

        webgpu_env.ensure_canvas(600, 600)
        box = Box(Pnt(0, 0, 0), Pnt(1, 1, 1))
        geo = OCCGeometry(box)
        blayer = [
            BoundaryLayerParameters(boundary=".*", thickness=[0.05], domain=".*", outside=False)]
        ngmesh = geo.GenerateMesh(maxh=0.3, boundary_layers=blayer)
        mesh = ngs.Mesh(ngmesh)
        assert sum(1 for el in mesh.Elements() if el.type == ngs.ET.PRISM) > 0, "Mesh should contain prism elements"
        mesh_data = MeshData(mesh)
        cf = ngs.CF((ngs.x, ngs.y, ngs.z))
        function_data = FunctionData(mesh_data, cf, order=2)
        clipping = Clipping()
        clipping.mode = clipping.Mode.PLANE
        clipping.center = [0.5, 0.5, 0.5]
        renderer = ClippingVectors(function_data, grid_size=30, clipping=clipping)
        scene = wj.Draw([renderer], 600, 600)

        webgpu_env.assert_matches_baseline(scene, "clipping_vectors_mixed_elements.png")

    def test_fieldlines(self, webgpu_env):
        import ngsolve as ngs
        import webgpu.jupyter as wj
        from ngsolve_webgpu.cf import FieldLines

        webgpu_env.ensure_canvas(600, 600)
        mesh = ngs.Mesh(ngs.unit_cube.GenerateMesh(maxh=0.5))
        cf = ngs.CF((ngs.x, ngs.y, ngs.z))
        renderer = FieldLines(cf, mesh, num_lines=20, seed=42)
        scene = wj.Draw([renderer], 600, 600)

        webgpu_env.assert_matches_baseline(scene, "fieldlines.png")
