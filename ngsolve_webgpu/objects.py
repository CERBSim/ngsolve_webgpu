"""Overlays from the ``objects=`` argument of ``ngsolve.webgui.Draw``: dicts with ``type``
``"points"`` (``position`` flat xyz, ``size`` px, ``color``), ``"lines"`` (``position`` flat
xyz of segment end point pairs, ``width`` px, ``color``), ``"text"`` (``text``, ``position``
xyz) or ``"fieldlines"`` (``ngsolve.webgui.FieldLines``). Objects with a ``name`` get a
Display toggle (settings ``display.objects``)."""

import ctypes as ct

import numpy as np
from webgpu.clipping import Clipping
from webgpu.colormap import Colormap
from webgpu.labels import Labels
from webgpu.renderer import Renderer
from webgpu.utils import BufferBinding, UniformBinding, buffer_from_array, read_shader_file, uniform_from_array
from webgpu.uniforms import UniformBase
from webgpu.webgpu_api import PrimitiveTopology

_COLORS = {
    "black": "#000000", "white": "#ffffff", "red": "#ff0000", "green": "#008000", "lime": "#00ff00",
    "blue": "#0000ff", "yellow": "#ffff00", "cyan": "#00ffff", "magenta": "#ff00ff", "gray": "#808080",
    "grey": "#808080", "orange": "#ffa500", "purple": "#800080", "brown": "#a52a2a", "pink": "#ffc0cb",
}


def parse_color(color, default):
    """RGBA in [0, 1] of a three.js color: int 0xRRGGBB, CSS name or hex string, or rgb(a)
    in [0, 1] or 0..255."""
    if color is None:
        color = default
    if isinstance(color, (int, np.integer)) and not isinstance(color, bool):
        return [((color >> s) & 255) / 255 for s in (16, 8, 0)] + [1.0]
    if isinstance(color, str):
        c = _COLORS.get(color.lower(), color)
        if c.startswith("#") and len(c) in (4, 7):
            c = c[1:] if len(c) == 7 else "".join(2 * ch for ch in c[1:])
            return [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)] + [1.0]
        try:
            from matplotlib.colors import to_rgba
        except ImportError:
            raise ValueError(f"unknown color '{color}'") from None
        return list(to_rgba(color))
    c = [float(v) for v in color]
    if any(v > 1 for v in c):
        c = [v / 255 for v in c]
    return c[:4] + [1.0] * (4 - len(c[:4]))


def _positions(data):
    p = np.asarray(data["position"], dtype=np.float32).reshape(-1, 3)
    return p


class _Toggle:
    """Named object: shown per ``visible``, a Display checkbox (var ``toggle_var``) switches it."""

    name = None
    toggle_var = None
    visible = True

    @property
    def exportable(self):
        return True

    def get_export_interactions(self, options, buffer_registry):
        from webgpu.export.gui import Checkbox, Target, Write, gui_interaction

        out = list(super().get_export_interactions(options, buffer_registry))
        if self.toggle_var is None:
            return out
        var = self.toggle_var
        ids = [f"render_{self._id}", f"render_{self._id}_transparent"]
        out.append(gui_interaction(
            "Display", [Checkbox(var, self.name, default=self.visible, setting=["display", "objects", self.name])],
            [Write([Target(i, dtype="pass_enable") for i in ids], expr=f"{var} ? 1 : 0", trigger=var, init=True)],
        ))
        return out


class PointsObject(_Toggle, Renderer):
    n_vertices: int = 4
    topology: PrimitiveTopology = PrimitiveTopology.triangle_strip

    def __init__(self, data: dict):
        super().__init__(label=f"Points {data.get('name', '')}")
        self.points = _positions(data)
        self.color = parse_color(data.get("color"), 0x808080)
        self.size = float(data.get("size", 15))
        self.n_instances = len(self.points)
        self._points_buffer = self._style = None

    def get_bounding_box(self):
        return self.points.min(axis=0), self.points.max(axis=0)

    def update(self, options):
        self._points_buffer = buffer_from_array(self.points.flatten(), label="object_points",
                                                reuse=self._points_buffer)
        self._style = uniform_from_array(np.array([*self.color, self.size, 0, 0, 0], dtype=np.float32),
                                         label="object_points_style", reuse=self._style)

    def get_shader_code(self):
        return read_shader_file("ngsolve/points.wgsl")

    def get_bindings(self):
        return [BufferBinding(90, self._points_buffer), UniformBinding(91, self._style)]


class LinesObject(_Toggle, Renderer):
    """Segments between consecutive pairs of points, drawn as screen space lines."""

    n_vertices: int = 4
    topology: PrimitiveTopology = PrimitiveTopology.triangle_strip

    def __init__(self, data: dict):
        from .pick import HighlightUniforms

        super().__init__(label=f"Lines {data.get('name', '')}")
        p = _positions(data)
        if len(p) % 2:
            raise ValueError("lines object: 'position' needs an even number of points (segment end points)")
        self.points = p
        self.color = parse_color(data.get("color"), 0x000000)
        self.width = float(data.get("width", 2))
        self.n_instances = len(p) // 2
        self.clipping = Clipping()
        self._highlight_uniforms = HighlightUniforms(owner_id=self._id)
        self._buffers = {}

    def get_bounding_box(self):
        return self.points.min(axis=0), self.points.max(axis=0)

    def update(self, options):
        self.clipping.update(options)
        b = self._buffers
        b["vertices"] = buffer_from_array(self.points.flatten(), label="object_lines", reuse=b.get("vertices"))
        b["colors"] = buffer_from_array(np.array(self.color, dtype=np.float32), label="object_lines_color",
                                        reuse=b.get("colors"))
        b["index"] = buffer_from_array(np.zeros(self.n_instances, dtype=np.uint32), label="object_lines_index",
                                       reuse=b.get("index"))
        b["width"] = uniform_from_array(np.array([0, self.width, 0, 0], dtype=np.float32),
                                        label="object_lines_width", reuse=b.get("width"))

    def get_shader_code(self):
        return read_shader_file("ngsolve/geo_edge.wgsl")

    def get_bindings(self):
        b = self._buffers
        return [
            *self.clipping.get_bindings(),
            BufferBinding(90, b["vertices"]),
            BufferBinding(91, b["colors"]),
            UniformBinding(92, b["width"]),
            BufferBinding(93, b["index"]),
            *self._highlight_uniforms.get_bindings(),
        ]


class TextObject(_Toggle, Labels):
    def __init__(self, data: dict):
        pos = list(np.asarray(data["position"], dtype=float).reshape(3))
        colors = [parse_color(data["color"], None)] if data.get("color") is not None else None
        super().__init__([str(data["text"])], [pos], apply_camera=True, font_size=float(data.get("size", 16)),
                         colors=colors)
        self._position = pos

    def get_bounding_box(self):
        return self._position, self._position


class FieldLineUniform(UniformBase):
    _binding = 93
    _fields_ = [
        ("phase", ct.c_float),
        ("max_phase_dist", ct.c_float),
        ("fade_dist", ct.c_float),
        ("thickness", ct.c_float),
        ("is_complex", ct.c_uint32),
        ("padding", ct.c_uint32 * 3),
    ]


class FieldLinesObject(_Toggle, Renderer):
    """Field lines of ``ngsolve.webgui.FieldLines``: cylinders along the traced segments,
    colored by the field norm with the scene colormap. Complex fields carry lines traced at
    several phases, the ones within ``max_phase_dist`` of the current phase are drawn (the
    Function folder phase / animation)."""

    n_vertices: int = 48  # 8 sides, 2 triangles each

    def __init__(self, data: dict, colormap=None, clipping=None, phase=0.0):
        super().__init__(label=f"FieldLines {data.get('name', '')}")
        self.segments = np.concatenate([np.asarray(data["pstart"], dtype=np.float32).reshape(-1, 3),
                                        np.asarray(data["pend"], dtype=np.float32).reshape(-1, 3)], axis=1)
        self.values = np.asarray(data["value"], dtype=np.float32)
        self.is_complex = "phase" in data
        n_points = data.get("num_points", [len(self.values)])
        line_phase = data["phase"] if self.is_complex else [0.0] * len(n_points)
        self.phases = np.repeat(np.asarray(line_phase, dtype=np.float32), n_points)
        self.value_range = (float(data.get("min", self.values.min())), float(data.get("max", self.values.max())))
        self.n_instances = len(self.values)
        self.colormap = colormap or Colormap()
        self.clipping = clipping or Clipping()
        self.uniforms = FieldLineUniform(
            phase=phase, max_phase_dist=float(data.get("max_phase_dist", 0.5)),
            fade_dist=float(data.get("fade_dist", 0.0)), thickness=float(data["thickness"]),
            is_complex=int(self.is_complex))
        self._buffers = {}

    def get_bounding_box(self):
        p = self.segments.reshape(-1, 3)
        return p.min(axis=0), p.max(axis=0)

    def update(self, options):
        self.clipping.update(options)
        if self.colormap.autoscale:
            self.colormap.widen_range(*self.value_range, getattr(options, "timestamp", None))
        self.colormap.update(options)
        self.uniforms.update_buffer()
        b = self._buffers
        b["segments"] = buffer_from_array(self.segments.flatten(), label="fieldlines", reuse=b.get("segments"))
        b["values"] = buffer_from_array(self.values, label="fieldline_values", reuse=b.get("values"))
        b["phases"] = buffer_from_array(self.phases, label="fieldline_phases", reuse=b.get("phases"))

    def get_shader_code(self):
        return read_shader_file("ngsolve/fieldlines.wgsl")

    def get_bindings(self):
        b = self._buffers
        return [
            *self.clipping.get_bindings(),
            *self.colormap.get_bindings(),
            *self.uniforms.get_bindings(),
            BufferBinding(90, b["segments"]),
            BufferBinding(91, b["values"]),
            BufferBinding(92, b["phases"]),
        ]

    def get_export_interactions(self, options, buffer_registry):
        out = super().get_export_interactions(options, buffer_registry)
        if self.is_complex:
            out += _fieldline_phase_interactions(self.uniforms, buffer_registry)
        return out


def _fieldline_phase_interactions(uniforms, registry):
    """Function folder phase / animation driving the phase of the drawn lines; merges with the
    complex function controls (an Imag mode shifts the phase as for the function)."""
    from webgpu.export.gui import Checkbox, Slider, Target, Write, gui_interaction

    try:
        target = [Target(registry.get_id(uniforms._buffer), 0, "f32")]
    except KeyError:
        return []
    phase = "(typeof cmode !== 'undefined' && cmode == 1 ? -Math.PI/2 : 0) + phase"
    writes = [Write(target, expr=phase, when="!animate", trigger=t) for t in ("phase", "animate", "cmode")]
    writes.append(Write(target, expr="(t*speed*2*Math.PI) % (2*Math.PI)", when="animate"))
    controls = [
        Slider("phase", "Phase", default=float(uniforms.phase) % (2 * np.pi), min=0.0, max=6.283, step=0.01,
               visible_if="!animate", setting="function.phase"),
        Checkbox("animate", "Animate phase", setting="function.animate"),
        Slider("speed", "Speed", default=1.0, min=0.1, max=5.0, step=0.1, visible_if="animate",
               setting="function.speed"),
    ]
    return [gui_interaction("Function", controls, writes)]


_TYPES = {"points": PointsObject, "lines": LinesObject, "text": TextObject, "fieldlines": FieldLinesObject}


def webgui_objects(objects, visible: dict, colormap=None, clipping=None, phase=0.0):
    """Renderers of webgui object dicts (or objects with ``_GetWebguiData``). ``visible`` maps
    object names to their initial visibility (default shown); field lines use ``colormap``,
    ``clipping`` and start at the complex ``phase``."""
    out, names = [], []
    for obj in objects:
        data = obj if isinstance(obj, dict) else obj._GetWebguiData()
        kind = data.get("type")
        if kind not in _TYPES:
            raise ValueError(f"unsupported object type '{kind}', supported: {', '.join(_TYPES)}")
        if kind == "fieldlines":
            r = FieldLinesObject(data, colormap, clipping, phase)
        else:
            r = _TYPES[kind](data)
        name = data.get("name")
        if name:
            if name not in names:
                names.append(name)
            r.name, r.toggle_var = name, f"object{names.index(name)}"
            r.visible = bool(visible.get(name, True))
            r.active = r.visible
        out.append(r)
    return out
