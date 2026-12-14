import warnings

import numpy as np
import ngsolve as ngs
import webgpu.jupyter as wj
from webgpu import Renderer, Scene
from webgpu.camera import Camera
from webgpu.clipping import Clipping
from webgpu.colormap import Colorbar, Colormap
from webgpu.light import Light
from webgpu.utils import max_bounding_box
import netgen.occ as ngocc

from .cf import FunctionData
from .mesh import MeshData, MeshElements2d, MeshWireframe2d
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
        return mesh.mesh.dim - int(mesh.VB())
    return mesh.dim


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
        "imag": (ComplexSettings.PHASE_ROTATE, -np.pi / 2),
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


def _self_deformation(obj, mesh_data):
    """``deformation=True``: deform by the drawn vector field (webgui)."""
    dim = mesh_data.ngs_mesh.dim
    if isinstance(obj, ngs.CoefficientFunction) and not obj.is_complex and obj.dim == dim:
        return obj
    warnings.warn(f"Draw: deformation=True needs a real {dim}-component function, ignored",
                  stacklevel=3)
    return None


def Draw(
    obj: ngs.GridFunction | ngs.CoefficientFunction | ngs.Mesh | ngocc.OCCGeometry | ngocc.TopoDS_Shape | list[Renderer] | Renderer,
    mesh: ngs.Mesh | None = None,
    name: str | None = None,
    width=600,
    height=600,
    order: int = 2,
    deformation=None,
    contact: ngs.ContactBoundary | None = None,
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

    The viewing arguments of ``ngsolve.webgui.Draw`` are accepted as well, e.g. ``min``,
    ``max``, ``autoscale``, ``euler_angles``, ``center``, ``radius``, ``clipping``
    (``True`` or a dict with ``x, y, z`` normal, ``dist``, ``pnt``/``center``),
    ``vectors``, ``isolines``, ``subdivision``. See ``ngsolve_webgpu.view_settings``.
    """
    if isinstance(obj, Renderer):
        obj = [obj]

    if isinstance(obj, list) and any(isinstance(o, Renderer) for o in obj):
        return wj.Draw(obj, width, height)

    settings, rest = split_draw_kwargs(kwargs)
    vector_options = rest.pop("vectors", {})
    colors = rest.pop("colors", None)
    contact_options = {k: rest.pop(k) for k in ("thickness", "color") if contact and k in rest}
    if rest:
        warnings.warn(f"Draw: ignoring unsupported arguments {sorted(rest)}", stacklevel=2)

    # create gui before calling render
    render_objects = []
    clipping = Clipping()
    colormap = Colormap()
    settings.colormap.apply(colormap)
    display = settings.display
    draw_mesh = isinstance(obj, ngs.Mesh | ngs.Region | list)
    if draw_mesh:
        mesh = obj
    if isinstance(obj, ngocc.TopoDS_Shape):
        obj = ngocc.OCCGeometry(obj)
    if isinstance(obj, ngocc.OCCGeometry):
        render_geo = renderer = GeometryRenderer(obj, clipping=clipping)
        render_objects.append(render_geo)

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

            options = {"grid_size": display.vectors_grid_size, **vector_options}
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
        _apply_function_settings(settings.function, function_data, render_objects)
        if display.vectors and display.vectors_offset:
            warnings.warn("Draw: vectors offset is not supported and ignored", stacklevel=2)

    if deformation is True:
        deformation = _self_deformation(obj, mesh_data)
    if deformation is not None and deformation is not False:
        if deformation.dim < 3:
            deformation = ngs.CF((deformation, *[0.0] * (3 - deformation.dim)))
        mesh_data.deformation_data = FunctionData(mesh_data, deformation, order=min(order, 3))
        mesh_data.deformation_scale = settings.function.deformation_scale

    if display.subdivision is not None:
        mesh_data.subdivision = display.subdivision

    if contact:
        from .contact import ContactPairs

        contact_renderer = ContactPairs(mesh, contact, **contact_options)
        render_objects.append(contact_renderer)

    pmin, pmax = max_bounding_box([o.get_bounding_box() for o in render_objects])
    settings.clipping.apply(clipping, 0.5 * (np.asarray(pmin) + np.asarray(pmax)))
    camera = Camera()
    settings.camera.apply(camera, pmin, pmax)
    light = Light()
    settings.light.apply(light)

    scene = wj.Draw(Scene(render_objects, camera=camera, light=light), width, height)
    scene.view_settings = settings

    # Give renderers a reference to the scene for animation
    for ro in render_objects:
        if hasattr(ro, '_scene'):
            ro._scene = scene

    return scene


__all__ = ["Draw"]


# wj.add_zipped_module_on_export("ngsolve_webgpu")
# wj.install_wheels_on_export(
#     [
#         "https://cdn.jsdelivr.net/gh/mhochsteger/ngsolve_pyodide@0.27.5/pyngcore.zip",
#         "https://cdn.jsdelivr.net/gh/mhochsteger/ngsolve_pyodide@0.27.5/netgen.zip",
#         "https://cdn.jsdelivr.net/gh/mhochsteger/ngsolve_pyodide@0.27.5/ngsolve.zip",
#     ]
# )
# wj.add_init_js_code("await window.pyodide.loadPackage(['ngsolve'])")
