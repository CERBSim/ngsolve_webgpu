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

    obj : ngs.CoefficientFunction | ngs.Mesh
        The CoefficientFunction or Mesh to draw.

    mesh : ngs.Mesh | None
        The mesh to draw. If obj is a CoefficientFunction, mesh is required.

    width : int
        The width of the canvas.

    height : int
        The height of the canvas.

    order : int
        The order which is used to render the CoefficientFunction. Default is 2.

    settings : ViewSettings | dict
        View settings, also the ``settings`` dict of ``ngsolve.webgui.Draw``.

    The viewing arguments of ``ngsolve.webgui.Draw`` are accepted as well, e.g. ``min``,
    ``max``, ``autoscale``, ``euler_angles``, ``center``, ``radius``, ``clipping``
    (``True`` or a dict with ``x, y, z`` normal, ``dist``, ``pnt``/``center``),
    ``vectors``, ``isolines``, ``subdivision``. See ``ngsolve_webgpu.view_settings``.
    """
    if isinstance(obj, Renderer):
        obj = [obj]

    if isinstance(obj, list):
        return wj.Draw(obj, width, height)

    settings, rest = split_draw_kwargs(kwargs)
    vector_options = rest.pop("vectors", {})
    contact_options = {k: rest.pop(k) for k in ("thickness", "color") if contact and k in rest}
    if rest:
        warnings.warn(f"Draw: ignoring unsupported arguments {sorted(rest)}", stacklevel=2)

    # create gui before calling render
    render_objects = []
    clipping = Clipping()
    colormap = Colormap()
    settings.colormap.apply(colormap)
    display = settings.display
    if isinstance(obj, ngs.Mesh | ngs.Region):
        mesh = obj
    if isinstance(obj, ngocc.TopoDS_Shape):
        obj = ngocc.OCCGeometry(obj)
    if isinstance(obj, ngocc.OCCGeometry):
        render_geo = renderer = GeometryRenderer(obj, clipping=clipping)
        render_objects.append(render_geo)

    if mesh is not None:
        dim = _manifold_dim(mesh)
    else:
        dim = 3

    if isinstance(obj, ngs.GridFunction):
        mesh = mesh or obj.space.mesh

    if isinstance(obj, ngs.CoefficientFunction):
        if mesh is None:
            if isinstance(mesh, ngs.GridFunction):
                mesh = mesh.space.mesh
            else:
                raise ValueError("If obj is a CoefficientFunction, mesh is required.")

    if mesh is not None:
        mesh_data = MeshData(mesh)
        if display.wireframe:
            render_objects.append(MeshWireframe2d(mesh_data, clipping=clipping))

    if isinstance(obj, ngs.Mesh | ngs.Region) and display.surface:
        render_objects.append(MeshElements2d(mesh_data, clipping=clipping))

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

    if deformation:
        mesh_data.deformation_data = FunctionData(mesh_data, deformation, order=min(order, 3))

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
