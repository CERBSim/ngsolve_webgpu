"""Draw applies webgui style viewing arguments through ViewSettings."""

import numpy as np
import pytest


def _draw(webgpu_env, obj, mesh=None, **kwargs):
    from ngsolve_webgpu.jupyter import Draw

    webgpu_env.ensure_canvas(300, 300)
    return Draw(obj, mesh, width=300, height=300, **kwargs)


def _find(scene, cls):
    return [o for o in scene.render_objects if isinstance(o, cls)]


@pytest.fixture
def cube():
    import ngsolve as ngs

    return ngs.Mesh(ngs.unit_cube.GenerateMesh(maxh=0.5))


def test_colormap_kwargs(webgpu_env, cube):
    import ngsolve as ngs
    from ngsolve_webgpu.isolines import IsolineRenderer

    scene = _draw(webgpu_env, ngs.x, cube, min=0.2, max=0.8, settings={"Colormap": {"ncolors": 5}})
    cmap = _find(scene, IsolineRenderer)[0].colormap
    assert (cmap.minval, cmap.maxval, cmap.autoscale, cmap.n_colors) == (0.2, 0.8, False, 5)
    assert scene.view_settings.colormap.n_colors == 5


def test_colorbar_and_wireframe_toggles(webgpu_env, cube):
    import ngsolve as ngs
    from webgpu.colormap import Colorbar
    from ngsolve_webgpu.mesh import MeshWireframe2d

    scene = _draw(webgpu_env, ngs.x, cube)
    assert _find(scene, Colorbar) and _find(scene, MeshWireframe2d)
    scene = _draw(webgpu_env, ngs.x, cube, settings={"Objects": {"Colorbar": False, "Wireframe": False}})
    assert not _find(scene, Colorbar) and not _find(scene, MeshWireframe2d)


def test_camera_kwargs(webgpu_env, cube):
    import ngsolve as ngs
    from webgpu.camera import Transform

    scene = _draw(webgpu_env, ngs.x, cube, euler_angles=[-60, 5, 30], center=(0, 0, 0), radius=2)
    t = scene.options.camera.transform
    ref = Transform()
    ref.init(np.zeros(3), np.ones(3), center=(0, 0, 0), radius=2, default_rotation=False)
    ref.rotate_euler((-60, 5, 30))
    assert np.allclose(t.mat, ref.mat)
    assert np.allclose(t.map_point((0, 0, 0)), 0)


def test_clipping_webgui_dict(webgpu_env, cube):
    import ngsolve as ngs
    from ngsolve_webgpu.isolines import ClippingIsolineRenderer

    scene = _draw(webgpu_env, ngs.x, cube, clipping={"x": 1, "y": 0, "z": 0, "dist": 0.3})
    clip = _find(scene, ClippingIsolineRenderer)[0]._clipping
    assert clip.mode == clip.Mode.PLANE
    assert np.allclose(clip.normal, (-1, 0, 0)) and clip.offset == 0.3
    assert np.allclose(clip.center, (0.5, 0.5, 0.5))

    scene = _draw(webgpu_env, ngs.x, cube, clipping={"function": False})
    assert not _find(scene, ClippingIsolineRenderer)


def test_isolines_and_unsupported_kwargs(webgpu_env, cube):
    import ngsolve as ngs
    from ngsolve_webgpu.isolines import IsolineRenderer

    with pytest.warns(UserWarning, match="not_an_option"):
        scene = _draw(webgpu_env, ngs.x, cube, isolines=7, not_an_option=False)
    assert _find(scene, IsolineRenderer)[0].isolines.n_lines == 7


@pytest.fixture
def two_materials():
    import ngsolve as ngs
    from netgen.occ import Box, Glue, OCCGeometry

    outer, inner = Box((0, 0, 0), (2, 1, 1)), Box((0.5, 0.25, 0.25), (1.5, 0.75, 0.75))
    outer.faces.name, inner.faces.name = "outer", "interface"
    shell = outer - inner
    shell.mat("outer")
    inner.mat("inner")
    return ngs.Mesh(OCCGeometry(Glue([shell, inner])).GenerateMesh(maxh=0.4))


def _n_els(mesh, vb, name):
    import ngsolve as ngs

    els = mesh.ngmesh.Elements3D() if vb == ngs.VOL else mesh.ngmesh.Elements2D()
    names = mesh.GetMaterials() if vb == ngs.VOL else mesh.GetBoundaries()
    return sum(names[e.index - 1] == name for e in els)


def test_region_list_selection(webgpu_env, two_materials):
    import ngsolve as ngs
    from ngsolve_webgpu.mesh import MeshWireframe2d

    m = two_materials
    scene = _draw(webgpu_env, ngs.x, [m.Materials("inner"), m.Boundaries("outer")])
    md = _find(scene, MeshWireframe2d)[0].data
    assert np.sum(md.el2d_bitarray) == _n_els(m, ngs.BND, "outer")
    assert np.sum(md.el3d_bitarray) == _n_els(m, ngs.VOL, "inner")

    scene = _draw(webgpu_env, ngs.x, [m.Materials("inner"), ngs.BND])
    md = _find(scene, MeshWireframe2d)[0].data
    assert np.sum(md.el2d_bitarray) == len(m.ngmesh.Elements2D())


def test_volume_region_filters_3d_elements(webgpu_env, two_materials):
    import ngsolve as ngs
    from ngsolve_webgpu.cf import FunctionData
    from ngsolve_webgpu.mesh import ElType, MeshData

    m = two_materials
    md = MeshData(m.Materials("inner"))
    fd = FunctionData(md, ngs.x, order=1)
    md.mesh_buffers.need_3d = True
    md.mesh_buffers._create_data()
    n3d = sum(md.mesh_buffers.num_elements.get(t, 0)
              for t in (ElType.TET, ElType.PYRAMID, ElType.PRISM, ElType.HEX))
    assert n3d == _n_els(m, ngs.VOL, "inner")
    values, vmin, vmax = fd.evaluate_3d(ngs.x, md.reg_or_mesh, 1)
    assert 0.5 - 1e-8 <= vmin[1] and vmax[1] <= 1.5 + 1e-8


def test_region_bounding_box(webgpu_env, two_materials):
    import ngsolve as ngs

    scene = _draw(webgpu_env, ngs.x, two_materials.Materials("inner"))
    pmin, pmax = scene.bounding_box
    assert np.allclose(pmin, (0.5, 0.25, 0.25)) and np.allclose(pmax, (1.5, 0.75, 0.75))


def test_region_colors(two_materials):
    from ngsolve_webgpu.jupyter import _region_colors

    m = two_materials
    names = m.GetBoundaries()
    colors = _region_colors(m, {"interface": (1, 0, 0)})
    assert len(colors) == len(names)
    for name, c in zip(names, colors):
        if name == "interface":
            assert c == [255, 0, 0, 255]
    assert _region_colors(m, [(0, 0, 1, 0.5)])[0] == [0, 0, 255, 128]
    assert _region_colors(m, [(0, 128, 255)])[0] == [0, 128, 255, 255]
    with pytest.raises(ValueError, match="unknown regions"):
        _region_colors(m, {"nope": (1, 0, 0)})


@pytest.fixture
def square():
    import ngsolve as ngs

    return ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.3))


def _gui_vars(scene, label):
    from webgpu.export.capture import capture_scene

    for inter in capture_scene(scene).interactions:
        if inter.type == "gui" and inter.config.get("label") == label:
            return inter.config["vars"]
    return None


def test_component_kwarg(webgpu_env, square):
    import ngsolve as ngs
    from ngsolve_webgpu.isolines import IsolineRenderer

    v = ngs.CF((ngs.x, ngs.y))
    scene = _draw(webgpu_env, v, square, eval=1)
    r = _find(scene, IsolineRenderer)[0]
    assert r.component == 1 and r.data.component_param.default == 1
    with pytest.raises(ValueError, match="out of range"):
        _draw(webgpu_env, v, square, eval=2)


def test_complex_kwargs(webgpu_env, square):
    import ngsolve as ngs
    from ngsolve_webgpu.cf import ComplexSettings
    from ngsolve_webgpu.isolines import IsolineRenderer

    c = ngs.exp(1j * ngs.x) * (1 + ngs.y)
    scene = _draw(webgpu_env, c, square, eval="imag")
    cs = _find(scene, IsolineRenderer)[0].gpu_objects.complex_settings
    assert cs.mode == ComplexSettings.PHASE_ROTATE and np.isclose(cs.phase, -np.pi / 2)
    assert _gui_vars(scene, "Function")["cmode"] == 1

    scene = _draw(webgpu_env, c, square, eval=3)
    assert _find(scene, IsolineRenderer)[0].gpu_objects.complex_settings.mode == ComplexSettings.ABS
    assert _gui_vars(scene, "Function")["cmode"] == 2

    scene = _draw(webgpu_env, c, square, animate_complex=True, settings={"Complex": {"speed": 3}})
    gui = _gui_vars(scene, "Function")
    assert gui["animate"] is True and gui["speed"] == 3


def test_complex_mode_colormap_writes(webgpu_env, square):
    """Mode and Component share the Function folder; both rewrite the autoscaled range."""
    import ngsolve as ngs
    from webgpu.export.capture import capture_scene

    scene = _draw(webgpu_env, ngs.CF((ngs.exp(1j * ngs.x), 2j * ngs.y)), square)
    gui = next(i.config for i in capture_scene(scene).interactions
               if i.type == "gui" and i.config["label"] == "Function")
    assert {"component", "cmode"} <= set(gui["vars"])
    cmap_triggers = {w["trigger"] for w in gui["writes"] if str(w.get("expr", "")).startswith("[[[")}
    assert cmap_triggers == {"cmode", "component", "animate"}
    expr = next(w["expr"] for w in gui["writes"] if str(w.get("expr", "")).startswith("[[["))
    arg_range = eval(expr.replace("animate ? 0 : cmode", "3").replace("component + 1", "2"))
    assert np.isclose(arg_range, -np.pi)


def test_vectors_offset(webgpu_env, square):
    import ngsolve as ngs
    from ngsolve_webgpu.vectors import SurfaceVectors

    scene = _draw(webgpu_env, ngs.CF((ngs.y, -ngs.x)), square, vectors={"offset": 0.5})
    vec = _find(scene, SurfaceVectors)[0]
    assert np.allclose(vec._grid_uniform_data(), [vec.grid_spacing, 0.5])


def test_complex_value_range(square):
    import ngsolve as ngs
    from ngsolve_webgpu.cf import ComplexSettings, FunctionData
    from ngsolve_webgpu.mesh import MeshData

    fd = FunctionData(MeshData(square), ngs.exp(1j * 6 * ngs.x) * (0.5 + ngs.y), order=2)
    fd._create_data()
    lo, hi = fd.value_range(0, ComplexSettings.PHASE_ROTATE)
    assert np.isclose(lo, -hi) and np.isclose(hi, 1.5)
    lo, hi = fd.value_range(0, ComplexSettings.ABS)
    assert np.isclose(lo, 0.5) and np.isclose(hi, 1.5)
    assert fd.value_range(0, ComplexSettings.ARG) == (-np.pi, np.pi)


def test_deformation_kwargs(webgpu_env, square):
    import ngsolve as ngs
    from ngsolve_webgpu.isolines import IsolineRenderer

    u = ngs.CF((0.1 * ngs.y, 0.1 * ngs.x))
    scene = _draw(webgpu_env, u, square, deformation=True, scale=2.5)
    md = _find(scene, IsolineRenderer)[0].data.mesh_data
    assert md.deformation_data.cf.dim == 3 and md.deformation_scale == 2.5

    with pytest.warns(UserWarning, match="deformation=True"):
        scene = _draw(webgpu_env, 1j * ngs.x, square, deformation=True)
    assert _find(scene, IsolineRenderer)[0].data.mesh_data.deformation_data is None


def _deformation_slider(scene):
    from webgpu.export.capture import capture_scene

    cfg = next((i.config for i in capture_scene(scene).interactions
                if i.type == "gui" and i.config.get("label") == "Function"), None)
    if cfg is None or "scale" not in cfg["vars"]:
        return None
    return {"vars": cfg["vars"], "controls": [c for c in cfg["controls"] if c["var"] == "scale"]}


def test_z_deformation(webgpu_env, square, cube):
    import ngsolve as ngs
    from ngsolve_webgpu.isolines import IsolineRenderer

    f = 0.5 * ngs.x * ngs.y
    scene = _draw(webgpu_env, f, square)  # flat, lift available on the slider
    md = _find(scene, IsolineRenderer)[0].data.mesh_data
    assert md.deformation_data is not None and md.deformation_scale == 0
    cfg = _deformation_slider(scene)
    assert cfg["vars"]["scale"] == 0 and cfg["controls"][0]["max"] == 2
    assert np.allclose(scene.bounding_box[1][2], 0)

    scene = _draw(webgpu_env, f, square, deformation=True, scale=2)
    md = _find(scene, IsolineRenderer)[0].data.mesh_data
    assert md.deformation_scale == 2 and _deformation_slider(scene)["vars"]["scale"] == 2
    assert np.isclose(scene.bounding_box[1][2], 1.0)  # max f * scale
    t = scene.options.camera.transform.mat
    assert not np.allclose(t[:3, :3] / t[0, 0], np.eye(3))  # tilted 3D view

    scene = _draw(webgpu_env, ngs.x, cube)
    md = _find(scene, IsolineRenderer)[0].data.mesh_data
    assert md.deformation_data is None and _deformation_slider(scene) is None

    scene = _draw(webgpu_env, ngs.x, square, deformation=ngs.CF((0.1 * ngs.y, 0)))
    assert _deformation_slider(scene)["vars"]["scale"] == 1


def test_panel_folders(webgpu_env, cube):
    """Renderers put their controls into the fixed top-level folders (D1)."""
    import ngsolve as ngs
    from webgpu.export.capture import capture_scene

    scene = _draw(webgpu_env, ngs.CF((ngs.x, 1j * ngs.y, ngs.z)), cube, vectors=True)
    labels = {i.config["label"] for i in capture_scene(scene).interactions if i.type == "gui"}
    allowed = {"Function", "Time", "Colormap", "Display", "Clipping", "View", "Settings"}
    assert {label.split("/")[0] for label in labels} <= allowed, labels


def test_view_subdivision(webgpu_env, square):
    """The View subdivision slider resizes every pass drawing the subdivided elements."""
    import ngsolve as ngs
    from webgpu.export.capture import capture_scene
    from ngsolve_webgpu.mesh import BaseMeshElements2d

    scene = _draw(webgpu_env, ngs.x, square)
    view = next(i.config for i in capture_scene(scene).interactions
                if i.type == "gui" and i.config["label"] == "View")
    counts = {t["buffer_id"]: eval(w["expr"], {"subdivision": 4})
              for w in view["writes"] if w.get("trigger") == "subdivision"
              for t in w["targets"] if t.get("dtype") == "vertex_count"}
    renderers = _find(scene, BaseMeshElements2d)
    assert len(renderers) > 1
    for r in renderers:
        getattr(r.data, "mesh_data", r.data).subdivision = 4
        r.update(scene.options)
        assert counts[f"render_{r._id}"] == r.n_vertices


def test_export_keeps_select_shaders(webgpu_env, cube):
    """Ctrl+double click centers the clipping plane by picking, also in exported HTML."""
    import ngsolve as ngs
    from webgpu.export.capture import capture_scene
    from webgpu.export.serialize import deserialize_scene, serialize_scene

    from ngsolve_webgpu.clipping import ClippingCF

    drawn = _draw(webgpu_env, ngs.x, cube)
    scene = deserialize_scene(serialize_scene(capture_scene(drawn)))
    assert any(p.select_shader for p in scene.render_passes)
    # the plane is off at Draw time but can be switched on in the panel
    assert f"render_{_find(drawn, ClippingCF)[0]._id}" in {p.id for p in scene.render_passes}
    gui = next(i.config for i in scene.interactions if i.type == "gui" and i.config["label"] == "Clipping")
    assert {"cx", "cy", "cz"} <= set(gui["vars"])


def test_colorbar_labels_follow_range(webgpu_env, square):
    """The Colormap folder regenerates the colorbar tick glyphs from min/max in the engine."""
    import ngsolve as ngs
    from webgpu.colormap import Colorbar
    from webgpu.export.capture import capture_scene

    scene = _draw(webgpu_env, ngs.x, square)
    gui = next(i.config for i in capture_scene(scene).interactions
               if i.type == "gui" and i.config["label"] == "Colormap")
    expr = next(w["expr"] for w in gui["writes"] if w["expr"].startswith("(() => {") and "fmt" in w["expr"])
    data = webgpu_env.page.evaluate(
        "(e) => Array.from(new Uint8Array(new Function('min', 'max', 'return ' + e)(-0.5, 12345)))", expr)
    raw = bytes(data)
    labels = _find(scene, Colorbar)[0]._labels
    inv = {v: chr(k) for k, v in labels.font.atlas.char_map.items()}
    n = int(np.frombuffer(raw[:4], np.uint32)[0])
    lengths = np.frombuffer(raw[4:4 + 32 * n], np.uint32).reshape(n, 8)[:, 3] & 0xFFFF
    chars = np.frombuffer(raw[4 + 32 * n:], dtype=[("itext", np.uint32), ("ichar", np.uint16), ("char", np.uint16)])
    text = ["".join(inv[c["char"]] for c in chars if c["itext"] == i and inv[c["char"]] != " ") for i in range(n)]
    assert text == ["-0.5", "3.09e+03", "6.17e+03", "9.26e+03", "1.23e+04"]
    assert list(lengths) == [len(t) for t in text]


def test_region_panel(webgpu_env):
    """Display/Regions rewrites the region alphas like RegionState; isolines only on request."""
    import ngsolve as ngs
    from netgen.occ import Box, Glue, OCCGeometry
    from webgpu.export.capture import capture_scene
    from ngsolve_webgpu.region_visibility import RegionState

    outer, inner = Box((0, 0, 0), (2, 1, 1)), Box((0.5, 0.25, 0.25), (1.5, 0.75, 0.75))
    outer.faces.name, inner.faces.name = "outer", "interface"
    shell = outer - inner
    shell.mat("shell")
    inner.mat("core")
    mesh = ngs.Mesh(OCCGeometry(Glue([shell, inner])).GenerateMesh(maxh=0.5))
    guis = {i.config["label"]: i.config for i in capture_scene(_draw(webgpu_env, ngs.x, mesh)).interactions
            if i.type == "gui"}
    assert "Display/Isolines" not in guis
    gui = guis["Display/Regions"]
    vars = dict(gui["vars"], m0=False)
    alphas = webgpu_env.page.evaluate(
        "([e, v]) => Array.from(new Function(...Object.keys(v), 'return ' + e)(...Object.values(v)))",
        [gui["writes"][0]["expr"], vars])
    state = RegionState(mesh)
    state.hidden.add(state.unique_materials[0])
    assert alphas == list(state.vol_alphas()) + list(state.surf_alphas())


def test_panel_setting_paths(webgpu_env, cube):
    """Every panel control tagged for "Copy as Python" names an existing ViewSettings field."""
    import dataclasses

    import ngsolve as ngs
    from webgpu.export.capture import capture_scene
    from ngsolve_webgpu.view_settings import ViewSettings

    fes = ngs.H1(cube, order=1)
    gf = ngs.GridFunction(fes, multidim=0)
    for k in range(2):
        g = ngs.GridFunction(fes)
        g.Set(k * ngs.x)
        gf.AddMultiDimComponent(g.vec)
    paths = []
    for obj, kw in ((ngs.CF((ngs.x, 1j * ngs.y, ngs.z)), dict(vectors=True, isolines=5, clipping=True,
                         objects=[{"type": "points", "position": [0, 0, 0], "name": "p"}])),
                    (gf, {})):
        for i in capture_scene(_draw(webgpu_env, obj, cube, **kw)).interactions:
            if i.type == "time_animation":
                paths.append([i.config["settings"], "t"])
            paths += [c["setting"] for c in i.config.get("controls", []) if "setting" in c]
    assert len(paths) > 30
    for path in paths:
        keys = path.split(".") if isinstance(path, str) else path
        section = getattr(ViewSettings(), keys[0])
        assert keys[1] in {f.name for f in dataclasses.fields(section)}, path
        assert len(keys) == 2 or isinstance(getattr(section, keys[1]), dict), path


def test_objects(webgpu_env, square):
    """webgui ``objects=`` overlays: points, lines, text and field lines; a named one hidden
    via settings."""
    import ngsolve as ngs
    from ngsolve.webgui import FieldLines

    np.random.seed(0)  # FieldLines picks random start points
    fieldlines = FieldLines(ngs.CF((0.5 - ngs.y, ngs.x - 0.5, 0)), square.Materials(".*"), num_lines=10,
                            length=0.5, thickness=0.01)
    objects = [fieldlines,
        {"type": "points", "position": [0, 0, 0, 1, 1, 0], "color": "red", "size": 20},
        {"type": "lines", "position": [0, 1, 0, 1, 0, 0], "color": 0x0000FF, "width": 4},
        {"type": "text", "text": "A", "position": [0.5, 0.5, 0]},
        {"type": "lines", "position": [0, 0, 0, 1, 1, 0], "color": "green", "name": "diag"},
    ]
    scene = _draw(webgpu_env, square, objects=objects, settings={"Objects": {"diag": False}})
    webgpu_env.assert_matches_baseline(scene, "objects.png")


def test_surface_mesh_export(webgpu_env):
    """Surface meshes in 3D (no volume elements, no segments) draw and export as 2D manifolds;
    netgen meshes are accepted."""
    import ngsolve as ngs
    from netgen.csg import CSGeometry, Pnt, Sphere
    from netgen.meshing import MeshingStep
    from webgpu.export.capture import capture_scene

    geo = CSGeometry()
    geo.Add(Sphere(Pnt(0, 0, 0), 1))
    ngmesh = geo.GenerateMesh(maxh=0.5, perfstepsend=MeshingStep.MESHSURFACE)
    capture_scene(_draw(webgpu_env, ngmesh))
    capture_scene(_draw(webgpu_env, ngs.x, ngs.Mesh(ngmesh)))
