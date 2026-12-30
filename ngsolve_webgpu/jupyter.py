import inspect
import os
import warnings

import numpy as np
import ngsolve as ngs
import webgpu.jupyter as wj
from webgpu import Renderer, Scene, platform
from webgpu.camera import Camera
from webgpu.canvas import Canvas
from webgpu.clipping import Clipping
from webgpu.colormap import Colorbar, Colormap
from webgpu.light import Light
from webgpu.utils import init_device_sync, max_bounding_box
from webgpu.view_settings import CameraSettings
import netgen.occ as ngocc
import netgen.meshing as ngmeshing

from .cf import FunctionData
from .mesh import MeshData, MeshElements2d, MeshSegments, MeshWireframe2d
from .geometry import GeometryRenderer
from .isolines import IsolineRenderer, ClippingIsolineRenderer
from .view_settings import split_draw_kwargs

_local_path = None  # change this to local path of pyodide compiled zip files

if False and not wj._is_pyodide:
    from IPython.display import Javascript, display

    def run_on_pyodide_ready(code):
        display(
            Javascript(
                f"""
function waitTillPyodideReady() {{
        window.webgpu_ready = new Promise((resolve, reject) => {{
            if(window.pyodide_ready === undefined) {{
               window.setTimeout(waitTillPyodideReady, 100);
            }} else {{
                window.pyodide_ready.then(() => {{
                window.pyodide.runPythonAsync(`{code}`).then(() => {{
                    resolve();
                }});
                }});
            }}
        }});
}}
waitTillPyodideReady();
"""
            )
        )

    if _local_path is None:
        run_on_pyodide_ready(
            """
        _NGSOLVE_BASE_URL = "https://ngsolve.org/files/pyodide-0.27.2/master/"
        print("run code")
        import micropip
        from pyodide.http import pyfetch
        import pyodide_js
        from pyodide._package_loader import unpack_buffer

        await micropip.install("scipy")
        import scipy

        for module in ["pyngcore", "netgen", "ngsolve"]:
            response = await pyfetch(f"{_NGSOLVE_BASE_URL}/{module}.zip")
            data = await response.buffer()
            dynlibs = list(
                unpack_buffer(
                    data, format="zip", filename=f"{module}.zip", calculate_dynlibs=True
                )
            )
            for lib in dynlibs:
                await pyodide_js._api.loadDynlib(lib, True, [])
            print("loaded ", module)
        """
        )
    else:

        def local_install(local_packages):
            packages = []
            for package in local_packages:
                with open(_local_path + f"/{package}.zip", "rb") as f:
                    data = f.read()
                packages.append((package, data))
            packages = wj._encode_data(packages)
            run_on_pyodide_ready(
                f"""
    import shutil
    from pyodide._package_loader import get_dynlibs
    import pyodide_js
    from pathlib import Path
    import webgpu.jupyter as wj
    import micropip
    await micropip.install('scipy')
    import scipy
    for package, data in wj._decode_data('{packages}'):
        with open(package + '.zip', 'wb') as f:
                f.write(data)
        import os
        print("local files = ", os.listdir('.'))
        shutil.unpack_archive(package + '.zip', '.', 'zip')
        print("after local files = ", os.listdir('.'))
        libs = get_dynlibs(package + '.zip', '.zip', Path('.'))
        print('got libs = ', libs)
        for lib in libs:
            await pyodide_js._api.loadDynlib(lib, True, [])
        import importlib
        print('import package = ', package)
        importlib.import_module(package)
    """
            )

        local_install(["pyngcore", "netgen", "ngsolve"])


def _manifold_dim(mesh):
    if isinstance(mesh, ngs.Region):
        return _manifold_dim(mesh.mesh) - int(mesh.VB())
    # surface mesh in 3D: no volume elements
    return 2 if mesh.dim == 3 and mesh.ne == 0 else mesh.dim


def _region_selection(regions):
    """Mesh and surface/volume element bitarrays drawing exactly the given regions
    (``ngsolve.Region`` or ``VOL``/``BND`` for all of them), as ``ngsolve.webgui``."""
    mesh = next((r.mesh for r in regions if isinstance(r, ngs.Region)), None)
    if mesh is None:
        raise ValueError("a list of regions needs at least one ngsolve.Region")
    masks = {}
    for r in regions:
        if isinstance(r, ngs.comp.VorB):
            r = mesh.Materials(".*") if r == ngs.VOL else mesh.Boundaries(".*") if r == ngs.BND else None
        elif not isinstance(r, ngs.Region):
            raise TypeError(f"expected ngsolve.Region or VorB in region list, got {type(r).__name__}")
        if r is None or r.VB() not in (ngs.VOL, ngs.BND):
            continue
        m = np.array(r.Mask(), dtype=bool)
        masks[r.VB()] = masks[r.VB()] | m if r.VB() in masks else m

    def select(els, vb):
        if vb not in masks:
            return np.zeros(len(els), dtype=bool)
        return np.isin(els["index"], np.flatnonzero(masks[vb]) + 1)

    el2d = select(mesh.ngmesh.Elements2D().NumPy(), ngs.BND if mesh.dim == 3 else ngs.VOL)
    el3d = select(mesh.ngmesh.Elements3D().NumPy(), ngs.VOL) if mesh.dim == 3 else None
    return mesh, el2d, el3d


def _region_colors(mesh, colors):
    """Surface region colors as 0..255 rgba: ``colors`` is a list (per face descriptor,
    webgui) or a dict region name -> color; rgb(a) in [0, 1] or 0..255."""
    fds = mesh.ngmesh.FaceDescriptors()
    result = [list(fd.color) for fd in fds]
    if isinstance(colors, dict):
        names = mesh.GetBoundaries() if mesh.dim == 3 else mesh.GetMaterials()
        unknown = set(colors) - set(names)
        if unknown:
            raise ValueError(f"unknown regions {sorted(unknown)} in colors, available: {sorted(set(names))}")
        for i, name in enumerate(names):
            if name in colors and i < len(result):
                result[i] = list(colors[name])
    else:
        for i, c in enumerate(colors[: len(result)]):
            result[i] = list(c)

    def to_rgba8(c):
        scale = 1 if any(v > 1 for v in c) else 255
        c = [int(round(min(max(v * scale, 0), 255))) for v in c]
        return c + [255] if len(c) == 3 else c

    return [to_rgba8(c) for c in result]


def _apply_function_settings(fs, function_data, renderers):
    """Initial component and complex mode of the function renderers (and their GUI)."""
    from .cf import ComplexSettings

    if function_data.num_components > 1:
        if not -1 <= fs.component < function_data.num_components:
            raise ValueError(f"component {fs.component} out of range for a "
                             f"{function_data.num_components} component function (-1: norm)")
        function_data.component_param.default = fs.component
        for r in renderers:
            if hasattr(r, "set_component") and getattr(r, "data", None) is function_data:
                r.set_component(fs.component)
    if not function_data.is_complex:
        return
    modes = {
        "real": (ComplexSettings.PHASE_ROTATE, fs.phase),
        "imag": (ComplexSettings.PHASE_ROTATE, fs.phase - np.pi / 2),
        "abs": (ComplexSettings.ABS, 0.0),
        "arg": (ComplexSettings.ARG, 0.0),
    }
    if fs.complex_mode not in modes:
        raise ValueError(f"unknown complex mode '{fs.complex_mode}', use {', '.join(modes)}")
    mode, phase = modes[fs.complex_mode]
    if fs.animate:
        mode = ComplexSettings.PHASE_ROTATE
    for r in renderers:
        cs = (getattr(getattr(r, "gpu_objects", None), "complex_settings", None)
              or getattr(r, "_complex_settings", None))
        if cs is None:
            continue
        cs.mode, cs.phase = mode, phase
        cs.animate, cs.speed = fs.animate, fs.speed


def _z_deformable(obj, mesh_data):
    """Real scalar field on a 2D mesh: can be lifted in z (webgui z-deformation)."""
    return (isinstance(obj, ngs.CoefficientFunction) and not obj.is_complex and obj.dim == 1
            and mesh_data.ngs_mesh.dim == 2)


def _self_deformation(obj, mesh_data):
    """``deformation=True``: deform by the drawn vector field, or lift a scalar field
    on a 2D mesh in z (webgui)."""
    dim = mesh_data.ngs_mesh.dim
    if _z_deformable(obj, mesh_data):
        return ngs.CF((0, 0, obj))
    if isinstance(obj, ngs.CoefficientFunction) and not obj.is_complex and obj.dim == dim:
        return obj
    warnings.warn(f"Draw: deformation=True needs a real {dim}-component function, ignored",
                  stacklevel=3)
    return None


def _vertex_range(cf, mesh):
    """(min, max) of a scalar CoefficientFunction at the mesh vertices."""
    pts = mesh.ngmesh.Coordinates()
    vals = np.asarray(cf(mesh(pts[:, 0], pts[:, 1]))).ravel()
    return float(vals.min()), float(vals.max())


def _build(obj, mesh, order, deformation, contact, kwargs, stacklevel=3):
    """Render objects of a ``Draw`` call; returns (render_objects, settings, pmin, pmax)."""
    settings, rest = split_draw_kwargs(kwargs)
    vector_options = rest.pop("vectors", {})
    colors = rest.pop("colors", None)
    objects = rest.pop("objects", None) or []
    contact_options = {k: rest.pop(k) for k in ("thickness", "color") if contact and k in rest}
    if rest:
        warnings.warn(f"Draw: ignoring unsupported arguments {sorted(rest)}", stacklevel=stacklevel)

    render_objects = []
    clipping = Clipping()
    colormap = Colormap()
    settings.colormap.apply(colormap)
    display = settings.display
    if isinstance(obj, ngmeshing.Mesh):
        obj = ngs.Mesh(obj)
    if isinstance(mesh, ngmeshing.Mesh):
        mesh = ngs.Mesh(mesh)
    draw_mesh = isinstance(obj, ngs.Mesh | ngs.Region | list)
    if draw_mesh:
        mesh = obj
    if isinstance(obj, ngocc.TopoDS_Shape):
        obj = ngocc.OCCGeometry(obj)
    if isinstance(obj, ngmeshing.NetgenGeometry) and (obj.faces or obj.edges):
        render_objects.append(GeometryRenderer(obj, clipping=clipping))

    if isinstance(obj, ngs.GridFunction):
        mesh = mesh or obj.space.mesh

    if isinstance(obj, ngs.CoefficientFunction) and mesh is None:
        raise ValueError("If obj is a CoefficientFunction, mesh is required.")

    dim = 3
    if isinstance(mesh, list):
        mesh, el2d, el3d = _region_selection(mesh)
        mesh_data = MeshData(mesh, el2d, el3d)
        dim = 3 if el3d is not None and el3d.any() else 2
    elif mesh is not None:
        mesh_data = MeshData(mesh)
        dim = _manifold_dim(mesh)

    if mesh is not None and display.wireframe:
        render_objects.append(MeshWireframe2d(mesh_data, clipping=clipping))

    if mesh is not None and display.edges:
        edges = MeshSegments(mesh_data, clipping=clipping)
        edges.line_width = display.line_thickness or 1.5
        render_objects.append(edges)

    if draw_mesh and display.surface:
        region_colors = None if colors is None else _region_colors(mesh_data.ngs_mesh, colors)
        render_objects.append(MeshElements2d(mesh_data, clipping=clipping, colors=region_colors))

    if isinstance(obj, ngs.CoefficientFunction):
        function_data = FunctionData(mesh_data, obj, order)
        n_lines = display.isolines
        if display.surface:
            r_cf = IsolineRenderer(function_data, n_lines=n_lines, thickness=display.isoline_thickness,
                                   show_field=True, clipping=clipping, colormap=colormap)
            render_objects.append(r_cf)
        if settings.colormap.show_colorbar:
            render_objects.append(Colorbar(colormap=colormap))
        if display.vectors:
            from .vectors import SurfaceVectors, ClippingVectors

            options = {"grid_size": display.vectors_grid_size, "offset": display.vectors_offset,
                       **vector_options}
            render_objects.append(
                SurfaceVectors(function_data, clipping=clipping, colormap=colormap, **options)
            )
            if dim == 3:
                render_objects.append(
                    ClippingVectors(function_data, clipping=clipping, colormap=colormap, **options)
                )
        if dim == 3 and settings.clipping.function:
            clipping_cf = ClippingIsolineRenderer(function_data, clipping=clipping,
                                                  n_lines=n_lines, thickness=display.isoline_thickness,
                                                  show_field=True, colormap=colormap)
            render_objects.append(clipping_cf)
        for r in render_objects:
            if isinstance(r, (IsolineRenderer, ClippingIsolineRenderer)):
                r.isoline_gui = display.isolines > 0
        _apply_function_settings(settings.function, function_data, render_objects)

    scale = settings.function.deformation_scale
    z_lift = mesh is not None and _z_deformable(obj, mesh_data)
    deformation_gf = deformation
    if deformation is True:
        deformation = _self_deformation(obj, mesh_data)
        deformation_gf = obj
    elif (deformation is None or deformation is False) and z_lift:
        # available on the deformation slider, flat until requested
        deformation, deformation_gf, scale = ngs.CF((0, 0, obj)), obj, 0.0
    else:
        z_lift = False
    if deformation is not None and deformation is not False:
        if deformation.dim < 3:
            deformation = ngs.CF((deformation, *[0.0] * (3 - deformation.dim)))
        mesh_data.deformation_data = FunctionData(mesh_data, deformation, order=min(order, 3))
        mesh_data.deformation_scale = scale
        mesh_data.deformation_scale_max = 2 * settings.function.deformation_scale

    if display.subdivision is not None:
        mesh_data.subdivision = display.subdivision

    if mesh is not None:
        _region_visibility(mesh_data, render_objects, display.regions)

    if contact:
        from .contact import ContactPairs

        render_objects.append(ContactPairs(mesh, contact, **contact_options))

    if objects:
        from .objects import webgui_objects

        fs = settings.function
        phase = fs.phase - (np.pi / 2 if fs.complex_mode == "imag" else 0.0)
        render_objects += webgui_objects(objects, display.objects, colormap, clipping, phase)

    if settings.view.gizmo:
        from webgpu.gizmo import CoordinateAxes

        render_objects.append(CoordinateAxes())
    animation = _multidim_animation(obj, deformation_gf, mesh_data if mesh is not None else None,
                                    render_objects, settings, colormap)
    if animation is not None:
        render_objects.append(animation)  # last: frames see what the others evaluate

    pmin, pmax = max_bounding_box([o.get_bounding_box() for o in render_objects])
    if z_lift and scale:
        lo, hi = _vertex_range(obj, mesh_data.ngs_mesh)
        pmin[2], pmax[2] = min(pmin[2], scale * lo), max(pmax[2], scale * hi)
    settings.clipping.apply(clipping, 0.5 * (np.asarray(pmin) + np.asarray(pmax)))
    return render_objects, settings, pmin, pmax


def _region_visibility(mesh_data, render_objects, regions):
    """Per-region visibility shared by the renderers (Display/Regions in the panel), for meshes
    with several materials or boundaries. ``regions`` maps region names to initial visibility."""
    from .region_visibility import RegionState, RegionVisibility

    state = RegionState(mesh_data)
    if len(state.unique_materials) < 2 and len(state.unique_boundaries) < 2:
        return
    for name, visible in regions.items():
        if name in state.materials and not visible:
            state.hidden.add(name)
        elif name in state.boundaries and not visible:
            state.overrides[name] = False
    rv = RegionVisibility(state.vol_alphas(), state.surf_alphas())
    rv.state = state
    for r in render_objects:
        if hasattr(r, "region_visibility"):
            r.region_visibility = rv


def _is_multidim(gf):
    return isinstance(gf, ngs.GridFunction) and len(gf.vecs) > 1


def _multidim_animation(obj, deformation, mesh_data, render_objects, settings, colormap):
    """Time animation over the vecs of multidim GridFunctions (drawn field, deformation)."""
    from .animate import MultidimAnimation

    entries, value_range = [], None
    if _is_multidim(obj):
        function_data = next(r.data for r in render_objects
                             if isinstance(getattr(r, "data", None), FunctionData))
        entries.append((function_data, obj))
        renderer = next((r for r in render_objects if isinstance(r, IsolineRenderer)), None)
        component = settings.function.component if function_data.num_components > 1 else 0

        def value_range():
            mode = renderer.gpu_objects.complex_settings.mode if renderer is not None else None
            return function_data.value_range(component, mode)
    if _is_multidim(deformation) and mesh_data is not None:
        if entries and len(deformation.vecs) != len(obj.vecs):
            warnings.warn("Draw: multidim deformation and function differ in length, "
                          "deformation is not animated", stacklevel=4)
        else:
            entries.append((mesh_data.deformation_data, deformation))
    if not entries:
        return None
    return MultidimAnimation(entries, settings.time, colormap, value_range)


class NGSolveScene(Scene):
    """Scene returned by ``Draw``, with the methods of the ``ngsolve.webgui`` scene."""

    def _set_draw(self, call, settings, size):
        self._draw_call = call  # arguments of Draw, reused by Redraw(**kwargs)
        self.view_settings = settings
        self._size = size
        for ro in self.render_objects:
            if hasattr(ro, "_scene"):
                ro._scene = self

    def Draw(self, width=None, height=None):
        """Show the scene in the notebook (again)."""
        width, height = width or self._size[0], height or self._size[1]
        self._size = (width, height)
        if self.canvas is None or os.environ.get("WEBGPU_EXPORTING"):
            return wj.Draw(self, width, height)
        _, id_ = wj._init_html(self, width, height)
        html_canvas = None
        while html_canvas is None:
            html_canvas = platform.js.document.getElementById(f"{id_}canvas")
        self.reconnect(Canvas(init_device_sync(html_canvas), html_canvas))
        self.render()
        return self

    def Redraw(self, *args, **kwargs):
        """Without arguments update the shown data (e.g. after changing a GridFunction).
        With arguments draw like ``Draw(*args, **kwargs)`` into this scene, keeping canvas
        and camera; only keyword arguments change the previous ``Draw`` call."""
        if not args and not kwargs:
            self.redraw()
            return
        if args:
            bound = _DRAW_SIGNATURE.bind(*args, **kwargs).arguments
            call = {k: v for k, v in bound.items() if k != "kwargs"} | bound.get("kwargs", {})
        else:
            call = {**self._draw_call, **kwargs}
        for key in ("name", "show", "width", "height", "filename"):
            call.pop(key, None)
        extra = dict(call)
        objs, settings, pmin, pmax = _build(
            extra.pop("obj"), extra.pop("mesh", None), extra.pop("order", 2),
            extra.pop("deformation", None), extra.pop("contact", None), extra)
        if settings.camera != CameraSettings():
            settings.camera.apply(self.options.camera, pmin, pmax)
        settings.light.apply(self.options.light)
        with self._update_lock:  # not during a render
            self.render_objects = objs
        self.bounding_box = (pmin, pmax)
        self._set_draw(call, settings, self._size)
        if self.canvas is not None:
            self.redraw()

    def _ensure_init(self):
        """Initialize on a hidden canvas if the scene was never shown (``show=False``)."""
        if self.canvas is not None:
            return
        width, height = (s if isinstance(s, int) else d for s, d in zip(self._size, (800, 600)))
        el = platform.js.document.createElement("canvas")
        el.style.cssText = f"position: fixed; left: -100000px; top: 0; width: {width}px; height: {height}px;"
        platform.js.document.body.appendChild(el)
        show_gui = self._show_gui_controls
        self._show_gui_controls = False  # no stray panel for the hidden canvas
        try:
            self.init(Canvas(init_device_sync(el), el))
        finally:
            self._show_gui_controls = show_gui

    def GenerateHTML(self, filename=None, template=None):
        """Standalone HTML page of the scene, written to *filename* if given."""
        if template is not None:
            warnings.warn("GenerateHTML: template is not supported and ignored", stacklevel=2)
        self._ensure_init()
        return self.to_html(filename, title="NGSolve WebGPU")

    def MakeScreenshot(self, filename, width=1200, height=600):
        """Save a screenshot with the given resolution (format from the file extension)."""
        self._ensure_init()
        self.save_screenshot(filename, width, height)

    def DownloadScreenshot(self, filename="image.png"):
        """Let the browser download a screenshot of the current view."""
        import base64
        import tempfile
        from IPython.display import Javascript, display

        self._ensure_init()
        suffix = "." + filename.rsplit(".", 1)[-1].lower()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "screenshot" + suffix)
            self.save_screenshot(path)
            data = base64.b64encode(open(path, "rb").read()).decode()
        mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else f"image/{suffix[1:]}"
        display(Javascript(
            f"const a = document.createElement('a'); a.href = 'data:{mime};base64,{data}';"
            f" a.download = {filename!r}; a.click();"
        ))


def Draw(
    obj: ngs.GridFunction | ngs.CoefficientFunction | ngs.Mesh | ngocc.OCCGeometry | ngocc.TopoDS_Shape | list[Renderer] | Renderer,
    mesh: ngs.Mesh | None = None,
    name: str | None = None,
    width=600,
    height=600,
    order: int = 2,
    deformation=None,
    contact: ngs.ContactBoundary | None = None,
    show: bool = True,
    filename: str | None = None,
    **kwargs,
):
    """
    NGSolve Draw command. Draws a CoefficientFunction or a Mesh with a set of options using the NGSolve webgpu framework.

    Parameters
    ----------

    obj : ngs.CoefficientFunction | ngs.Mesh | ngs.Region | list
        The CoefficientFunction, Mesh, Region or list of regions to draw.

    mesh : ngs.Mesh | ngs.Region | list | None
        The mesh to draw. If obj is a CoefficientFunction, mesh is required. A Region
        draws the region and its boundaries, a list of regions (or ``VOL``/``BND``)
        exactly these regions.

    width : int
        The width of the canvas.

    height : int
        The height of the canvas.

    order : int
        The order which is used to render the CoefficientFunction. Default is 2.

    settings : ViewSettings | dict
        View settings, also the ``settings`` dict of ``ngsolve.webgui.Draw``.

    colors : list | dict
        Surface region colors when drawing a mesh: a list per face descriptor or a dict
        region name -> color, rgb(a) in [0, 1] or 0..255.

    show : bool
        Display the scene in the notebook, else show it later with ``scene.Draw()``.

    filename : str
        Also write the scene as standalone HTML page to this file.

    objects : list
        Overlays as in ``ngsolve.webgui.Draw``: dicts of type ``points``, ``lines`` or
        ``text``, see ``ngsolve_webgpu.objects``.

    The viewing arguments of ``ngsolve.webgui.Draw`` are accepted as well, e.g. ``min``,
    ``max``, ``autoscale``, ``euler_angles``, ``center``, ``radius``, ``clipping``
    (``True`` or a dict with ``x, y, z`` normal, ``dist``, ``pnt``/``center``),
    ``vectors``, ``isolines``, ``subdivision``. See ``ngsolve_webgpu.view_settings``.
    """
    if isinstance(obj, Renderer):
        obj = [obj]

    if isinstance(obj, list) and any(isinstance(o, Renderer) for o in obj):
        return wj.Draw(obj, width, height)

    objs, settings, pmin, pmax = _build(obj, mesh, order, deformation, contact, kwargs)
    camera = Camera()
    settings.camera.apply(camera, pmin, pmax)
    light = Light()
    settings.light.apply(light)

    scene = NGSolveScene(objs, camera=camera, light=light)
    scene.bounding_box = (pmin, pmax)
    call = dict(obj=obj, mesh=mesh, order=order, deformation=deformation, contact=contact, **kwargs)
    scene._set_draw(call, settings, (width, height))
    if show:
        scene.Draw()
    if filename:
        scene.GenerateHTML(filename)
    return scene


_DRAW_SIGNATURE = inspect.signature(Draw)


__all__ = ["Draw", "NGSolveScene"]


# wj.add_zipped_module_on_export("ngsolve_webgpu")
# wj.install_wheels_on_export(
#     [
#         "https://cdn.jsdelivr.net/gh/mhochsteger/ngsolve_pyodide@0.27.5/pyngcore.zip",
#         "https://cdn.jsdelivr.net/gh/mhochsteger/ngsolve_pyodide@0.27.5/netgen.zip",
#         "https://cdn.jsdelivr.net/gh/mhochsteger/ngsolve_pyodide@0.27.5/ngsolve.zip",
#     ]
# )
# wj.add_init_js_code("await window.pyodide.loadPackage(['ngsolve'])")
