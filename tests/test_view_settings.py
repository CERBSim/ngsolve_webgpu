"""ngsolve ViewSettings and translation of ngsolve.webgui Draw arguments."""

import warnings

import numpy as np
import pytest

from ngsolve_webgpu.view_settings import (
    ViewSettings,
    from_webgui_settings,
    split_draw_kwargs,
)


def test_sections_and_defaults():
    s = ViewSettings()
    assert s.to_dict() == {}
    assert set(s.to_dict(only_changed=False)) == {
        "camera", "colormap", "clipping", "light", "view", "function", "time", "display",
    }
    assert s.clipping.function is True
    s2 = s.copy()
    s2.display.regions["outer"] = False
    assert s.display.regions == {}


def test_webgui_settings_dict():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d = from_webgui_settings({
            "Colormap": {"ncolors": 16, "autoscale": False, "min": -1, "max": 1},
            "Light": {"ambient": 0.3, "specularity": 0.5},
            "Misc": {"subdivision": 3, "line_thickness": 2, "fast_draw": True},
            "Vectors": {"show": True, "grid_size": 40, "offset": 0.1},
            "Complex": {"phase": 1.0, "animate": True, "speed": 2},
            "Multidim": {"t": 3, "animate": True, "speed": 4},
            "Objects": {"Wireframe": False, "Edges": False, "Clipping Plane": False, "Axes": False},
            "camera": {"euler_angles": [-60, 0, -20]},
            "eval": 6,
            "mesh": True,
            "colormap_ncolors": 4,
        })
    s = ViewSettings.from_dict(d)
    assert (s.colormap.min, s.colormap.max, s.colormap.autoscale) == (-1, 1, False)
    assert s.colormap.n_colors == 4  # flat shortcut is applied after the section
    assert (s.light.ambient, s.light.specular) == (0.3, 0.5)
    assert (s.display.subdivision, s.display.line_thickness) == (3, 2)
    assert (s.display.vectors, s.display.vectors_grid_size, s.display.vectors_offset) == (True, 40, 0.1)
    assert (s.function.phase, s.function.animate, s.function.speed) == (1.0, True, 2)
    assert (s.time.t, s.time.animate, s.time.speed) == (3, True, 4)
    assert s.display.wireframe is True  # "mesh" shortcut overrides Objects.Wireframe
    assert s.display.edges is False and s.clipping.function is False and s.view.gizmo is False
    assert s.camera.euler_angles == (-60, 0, -20)
    assert s.function.complex_mode == "imag"


def test_webgui_unsupported_warns():
    with pytest.warns(UserWarning, match="axes_labels"):
        from_webgui_settings({"axes_labels": ["x", "y", "z"]})
    with pytest.warns(UserWarning, match="camera.mat"):
        from_webgui_settings({"camera": {"mat": [1, 0, 0]}})


def test_webgui_objects_names():
    """Objects of webgui: built-in names map to sections, others are ``objects=`` overlays."""
    out = from_webgui_settings({"Objects": {"Wireframe": False, "fieldlines": False}})
    assert out == {"display": {"wireframe": False, "objects": {"fieldlines": False}}}


def _webgui_keeps(p, n, dist, center):
    n = np.asarray(n, float) / np.linalg.norm(n)
    return np.dot(n, p - center) >= -dist


def _webgpu_keeps(p, normal, offset, center):
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    return not np.dot(n, p - (center + offset * n)) > 0


def test_clipping_matches_webgui_geometry():
    rng = np.random.default_rng(0)
    center = np.array([0.5, 0.5, 0.5])
    for x, y, z, dist in [(1, 0, 0, 0.0), (0, 1, 1, 0.2), (0.3, -1, 0.5, -0.3)]:
        s, _ = split_draw_kwargs({"clipping": {"x": x, "y": y, "z": z, "dist": dist}})
        assert s.clipping.enable
        for p in rng.random((200, 3)):
            assert _webgui_keeps(p, (x, y, z), dist, center) == _webgpu_keeps(
                p, s.clipping.normal, s.clipping.offset, center)


def test_clipping_kwarg_variants():
    assert split_draw_kwargs({"clipping": True})[0].clipping.enable
    assert not split_draw_kwargs({"clipping": False})[0].clipping.enable
    s, _ = split_draw_kwargs({"clipping": {"vec": [0, 0, 1], "pnt": [0.2, 0.3], "function": False}})
    assert s.clipping.normal == (0.0, 0.0, -1.0)
    assert s.clipping.center == (0.2, 0.3, 0.0)
    assert s.clipping.function is False
    s, _ = split_draw_kwargs({"clipping": {"y": 1}})  # webgui fills missing with (0, 0, 1)
    assert s.clipping.normal == (0.0, -1.0, -1.0)
    s, _ = split_draw_kwargs({"clipping": {"enabled": False, "nx": 1}})
    assert not s.clipping.enable and s.clipping.normal == (1, -1.0, 0.0)
    s, _ = split_draw_kwargs({"clipping": {"normal": (0, 0, 1), "offset": 0.1, "center": (1, 2, 3)}})
    assert (s.clipping.normal, s.clipping.offset, s.clipping.center) == ((0, 0, 1), 0.1, (1, 2, 3))
    with pytest.raises(ValueError, match="unknown clipping"):
        split_draw_kwargs({"clipping": {"distance": 1}})


def test_colormap_kwargs():
    s, _ = split_draw_kwargs({"min": 0, "max": 2, "autoscale": True})
    assert (s.colormap.min, s.colormap.max, s.colormap.autoscale) == (0.0, 2.0, False)
    s, _ = split_draw_kwargs({"autoscale": False})
    assert s.colormap.autoscale is False and s.colormap.min is None


def test_function_time_display_kwargs():
    s, _ = split_draw_kwargs({"eval": 3, "scale": 0.5, "animate_complex": True,
                              "animate": True, "interpolate_multidim": True,
                              "isolines": True, "subdivision": 4})
    assert s.function.component == -1 and s.function.deformation_scale == 0.5
    assert s.function.animate and s.time.animate and s.time.interpolate
    assert s.display.isolines == 10 and s.display.subdivision == 4
    assert split_draw_kwargs({"eval": 1})[0].function.component == 1
    assert split_draw_kwargs({"eval": "real"})[0].function.complex_mode == "real"
    assert split_draw_kwargs({"isolines": 7})[0].display.isolines == 7
    with pytest.raises(ValueError):
        split_draw_kwargs({"eval": 4})


def test_camera_kwargs():
    s, _ = split_draw_kwargs({"euler_angles": [10, 20, 30], "center": (1, 2), "radius": 3})
    assert s.camera.euler_angles == (10, 20, 30)
    assert s.camera.center == (1.0, 2.0, 0.0) and s.camera.radius == 3.0


def test_remaining_kwargs_and_no_mutation():
    kwargs = {"order": 3, "deformation": True, "min": 1,
              "vectors": {"grid_size": 30, "scale_by_value": True}}
    s, rest = split_draw_kwargs(kwargs)
    assert rest == {"order": 3, "deformation": True, "vectors": {"scale_by_value": True}}
    assert kwargs["vectors"] == {"grid_size": 30, "scale_by_value": True}
    assert s.display.vectors and s.display.vectors_grid_size == 30


def test_settings_argument_forms():
    base = ViewSettings.from_dict(colormap={"n_colors": 3})
    s, _ = split_draw_kwargs({"max": 5}, settings=base)
    assert (s.colormap.n_colors, s.colormap.max) == (3, 5.0)
    assert base.colormap.max is None

    s, _ = split_draw_kwargs({"settings": base})
    assert s == base

    mixed = {"colormap": {"n_colors": 12}, "Light": {"ambient": 0.4}, "display": {"isolines": 3}}
    s, _ = split_draw_kwargs({"settings": mixed, "isolines": 5})
    assert (s.colormap.n_colors, s.light.ambient, s.display.isolines) == (12, 0.4, 5)

    round_trip, _ = split_draw_kwargs({"settings": s.to_dict()})
    assert round_trip == s


def test_draw_surf_vol_kwargs():
    s, rest = split_draw_kwargs({"draw_surf": False, "draw_vol": False})
    assert s.display.surface is False and s.clipping.function is False and rest == {}
