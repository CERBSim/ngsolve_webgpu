"""NGSolve view settings: webgpu ``ViewSettings`` plus function, time and display sections,
and translation of ``ngsolve.webgui.Draw`` style arguments."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from webgpu.view_settings import ClippingSettings as _ClippingSettings
from webgpu.view_settings import ColormapSettings
from webgpu.view_settings import ViewSettings as _ViewSettings


@dataclass
class ClippingSettings(_ClippingSettings):
    function: bool = True  # draw the function on the clipping plane


@dataclass
class FunctionSettings:
    component: int = -1  # -1: norm of a vector valued function
    complex_mode: str = "real"  # "real" | "imag" | "abs" | "arg"
    phase: float = 0.0
    animate: bool = False  # rotate the complex phase
    speed: float = 1.0
    deformation_scale: float = 1.0


@dataclass
class TimeSettings:
    """Multidim GridFunctions / recorded animations, ``t`` is the frame index."""

    t: float = 0.0
    animate: bool = False
    speed: float = 2.0  # frames per second
    interpolate: bool = False
    loop: bool = True


@dataclass
class DisplaySettings:
    surface: bool = True
    wireframe: bool = True
    edges: bool = True
    vectors: bool = False
    vectors_grid_size: int = 20
    vectors_offset: float = 0.0
    isolines: int = 0  # number of isolines, 0: off
    isoline_thickness: float = 1.5
    subdivision: int | None = None  # None: automatic
    line_thickness: float | None = None
    regions: dict = field(default_factory=dict)  # region name -> visible
    objects: dict = field(default_factory=dict)  # name of an ``objects=`` overlay -> visible


@dataclass
class ViewSettings(_ViewSettings):
    colormap: ColormapSettings = field(default_factory=lambda: ColormapSettings(discrete=True))
    clipping: ClippingSettings = field(default_factory=ClippingSettings)
    function: FunctionSettings = field(default_factory=FunctionSettings)
    time: TimeSettings = field(default_factory=TimeSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)


_SECTIONS = {"camera", "colormap", "clipping", "light", "view", "function", "time", "display"}

_WEBGUI_OBJECTS = {
    "Surface": ("display", "surface"),
    "Wireframe": ("display", "wireframe"),
    "Edges": ("display", "edges"),
    "Vectors": ("display", "vectors"),
    "Clipping Plane": ("clipping", "function"),
    "Colorbar": ("colormap", "show_colorbar"),
    "Axes": ("view", "gizmo"),
}

_WEBGUI_SECTIONS = {
    "Colormap": ("colormap", {"autoscale": "autoscale", "min": "min", "max": "max",
                              "ncolors": "n_colors"}),
    "Light": ("light", {"ambient": "ambient", "diffuse": "diffuse", "shininess": "shininess",
                        "specularity": "specular"}),
    "Vectors": ("display", {"show": "vectors", "grid_size": "vectors_grid_size",
                            "offset": "vectors_offset"}),
    "Misc": ("display", {"subdivision": "subdivision", "line_thickness": "line_thickness",
                         "fast_draw": None, "reduce_subdivision": None}),
    "Complex": ("function", {"phase": "phase", "speed": "speed", "animate": "animate"}),
    "Multidim": ("time", {"t": "t", "speed": "speed", "animate": "animate", "multidim": None}),
    "camera": ("camera", {"euler_angles": "euler_angles", "transformations": "transformations",
                          "reset": None}),
}

_WEBGUI_FLAT = {
    "autoscale": ("colormap", "autoscale"),
    "colormap_min": ("colormap", "min"),
    "colormap_max": ("colormap", "max"),
    "colormap_ncolors": ("colormap", "n_colors"),
    "subdivision": ("display", "subdivision"),
    "line_thickness": ("display", "line_thickness"),
    "edges": ("display", "edges"),
    "mesh": ("display", "wireframe"),
    "elements": ("display", "surface"),
    "deformation": ("function", "deformation_scale"),
}


def _ignored(name):
    warnings.warn(f"webgui setting '{name}' is not supported and ignored", stacklevel=4)


def _set(out, section, key, value):
    out.setdefault(section, {})[key] = value


def _eval_settings(value) -> dict:
    """webgui ``eval``: 0, 1, 2 component, 3 norm, 5 real, 6 imag (or the names)."""
    if isinstance(value, str):
        value = value.lower()
        if value == "norm":
            return {"component": -1, "complex_mode": "abs"}
        if value in ("real", "imag", "abs", "arg"):
            return {"complex_mode": value}
        raise ValueError(f"unknown eval '{value}', use norm, real, imag, abs, arg or an int")
    value = int(value)
    if value in (0, 1, 2):
        return {"component": value}
    if value == 3:
        return {"component": -1, "complex_mode": "abs"}
    if value in (5, 6):
        return {"complex_mode": "real" if value == 5 else "imag"}
    raise ValueError(f"unsupported eval {value}")


def _webgui_clipping(clip: dict) -> dict:
    """webgui keeps the side the normal points to, webgpu cuts it away: normal is negated."""
    out = {}
    if any(k in clip for k in ("x", "y", "z")):
        n = (clip.get("x", 0.0), clip.get("y", 0.0), clip.get("z", 1.0))
        out["normal"] = tuple(0.0 - float(v) for v in n)
    if "dist" in clip:
        out["offset"] = float(clip["dist"])
    if "enable" in clip:
        out["enable"] = bool(clip["enable"])
    if "function" in clip:
        out["function"] = bool(clip["function"])
    return out


def from_webgui_settings(settings: dict) -> dict:
    """Translate an ``ngsolve.webgui`` ``settings`` dict into a nested ViewSettings dict."""
    out = {}
    for key, value in settings.items():
        if key in _WEBGUI_FLAT:
            _set(out, *_WEBGUI_FLAT[key], value)
        elif key in _WEBGUI_SECTIONS:
            section, names = _WEBGUI_SECTIONS[key]  # name None: no effect here
            for k, v in value.items():
                if k not in names:
                    _ignored(f"{key}.{k}")
                elif names[k] is not None:
                    _set(out, section, names[k], v)
        elif key == "Clipping":
            unknown = set(value) - {"enable", "function", "x", "y", "z", "dist"}
            for k in sorted(unknown):
                _ignored(f"Clipping.{k}")
            out.setdefault("clipping", {}).update(_webgui_clipping(value))
        elif key in ("Objects", "objects"):  # lower case in the BiotSavart tutorial
            for name, visible in value.items():
                if name in _WEBGUI_OBJECTS:
                    _set(out, *_WEBGUI_OBJECTS[name], bool(visible))
                else:  # named overlay of the objects argument
                    out.setdefault("display", {}).setdefault("objects", {})[name] = bool(visible)
        elif key == "eval":
            out.setdefault("function", {}).update(_eval_settings(value))
        else:
            _ignored(key)
    return out


def _clipping_kwarg(clip) -> dict:
    """``clipping=`` of webgui (x, y, z, dist, pnt, vec, function) or ngsolve_webgpu
    (enable(d), nx, ny, nz, normal, center, offset)."""
    if isinstance(clip, bool):
        return {"enable": clip}
    clip = dict(clip)
    allowed = {"x", "y", "z", "dist", "function", "pnt", "vec", "enable", "enabled",
               "nx", "ny", "nz", "normal", "center", "offset"}
    unknown = set(clip) - allowed
    if unknown:
        raise ValueError(f"unknown clipping arguments {sorted(unknown)}, allowed: {sorted(allowed)}")
    if "vec" in clip:
        clip["x"], clip["y"], clip["z"] = clip.pop("vec")
    out = {"enable": bool(clip.pop("enable", clip.pop("enabled", True)))}
    out.update(_webgui_clipping({k: clip[k] for k in ("x", "y", "z", "dist", "function") if k in clip}))
    if any(k in clip for k in ("nx", "ny", "nz")):
        out["normal"] = (clip.get("nx", 0.0), clip.get("ny", -1.0), clip.get("nz", 0.0))
    for key in ("normal", "offset"):
        if key in clip:
            out[key] = clip[key]
    center = clip.get("center", clip.get("pnt"))
    if center is not None:
        out["center"] = tuple(center) + (0.0,) * (3 - len(center))
    return out


def _settings_kwarg(settings) -> dict:
    if isinstance(settings, _ViewSettings):
        return settings.to_dict()
    own = {k: v for k, v in settings.items() if k in _SECTIONS}
    webgui = from_webgui_settings({k: v for k, v in settings.items() if k not in _SECTIONS})
    for section, values in own.items():
        webgui.setdefault(section, {}).update(values)
    return webgui


def split_draw_kwargs(kwargs: dict, settings: ViewSettings | None = None):
    """Collect the viewing arguments of a ``Draw`` call into ViewSettings.

    Understands ``ngsolve.webgui.Draw`` arguments (``settings``, ``min``, ``max``,
    ``autoscale``, ``euler_angles``, ``center``, ``radius``, ``clipping``, ``vectors``,
    ``eval``, ``scale``, ``animate``, ``interpolate_multidim``, ``animate_complex``,
    ``draw_surf``, ``draw_vol``) and ``isolines``, ``subdivision``.
    Returns ``(settings, remaining_kwargs)``.
    """
    s = settings.copy() if settings is not None else ViewSettings()
    rest = dict(kwargs)
    upd = {}

    if "settings" in rest:
        upd = _settings_kwarg(rest.pop("settings"))

    def put(section, key, value):
        upd.setdefault(section, {})[key] = value

    vmin, vmax = rest.pop("min", None), rest.pop("max", None)
    autoscale = rest.pop("autoscale", None)
    if vmin is not None:
        put("colormap", "min", float(vmin))
    if vmax is not None:
        put("colormap", "max", float(vmax))
    if vmin is not None or vmax is not None:
        put("colormap", "autoscale", False)
    elif autoscale is not None:
        put("colormap", "autoscale", bool(autoscale))

    if "euler_angles" in rest:
        put("camera", "euler_angles", tuple(rest.pop("euler_angles")))
    if "center" in rest:
        c = tuple(float(v) for v in rest.pop("center"))
        put("camera", "center", c + (0.0,) * (3 - len(c)))
    if "radius" in rest:
        put("camera", "radius", float(rest.pop("radius")))

    if "clipping" in rest:
        clip = rest.pop("clipping")
        if clip is not None:
            upd.setdefault("clipping", {}).update(_clipping_kwarg(clip))

    if "vectors" in rest:
        vec = rest.pop("vectors")
        if isinstance(vec, dict):
            vec = dict(vec)
            put("display", "vectors", True)
            if "grid_size" in vec:
                put("display", "vectors_grid_size", vec.pop("grid_size"))
            if "offset" in vec:
                put("display", "vectors_offset", float(vec.pop("offset")))
            if vec:
                rest["vectors"] = vec  # renderer options, not view settings
        elif vec is not None:
            put("display", "vectors", bool(vec))

    if "isolines" in rest:
        iso = rest.pop("isolines")
        if iso is True:
            iso = 10
        put("display", "isolines", int(iso or 0))
    if "subdivision" in rest:
        put("display", "subdivision", rest.pop("subdivision"))
    if "draw_surf" in rest:
        put("display", "surface", bool(rest.pop("draw_surf")))
    if "draw_vol" in rest:
        put("clipping", "function", bool(rest.pop("draw_vol")))

    if "eval" in rest:
        upd.setdefault("function", {}).update(_eval_settings(rest.pop("eval")))
    if "scale" in rest:
        put("function", "deformation_scale", float(rest.pop("scale")))
    if "animate_complex" in rest:
        put("function", "animate", bool(rest.pop("animate_complex")))
    if "animate" in rest:
        put("time", "animate", bool(rest.pop("animate")))
    if "interpolate_multidim" in rest:
        put("time", "interpolate", bool(rest.pop("interpolate_multidim")))

    s.update(upd)
    return s, rest


__all__ = ["ViewSettings", "from_webgui_settings", "split_draw_kwargs"]
