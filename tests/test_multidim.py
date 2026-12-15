"""Multidim GridFunctions are drawn as time animation (webgui multidim)."""

import numpy as np
import pytest


def _multidim(mesh, n, f):
    import ngsolve as ngs

    gf = ngs.GridFunction(ngs.H1(mesh, order=1))
    for k in range(1, n):
        gf.Set(f(k))
        gf.AddMultiDimComponent(gf.vec)
    gf.Set(f(0))
    return gf


@pytest.fixture
def square():
    import ngsolve as ngs

    return ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.25))


def _draw(webgpu_env, *args, **kwargs):
    from ngsolve_webgpu.jupyter import Draw

    webgpu_env.ensure_canvas(300, 300)
    return Draw(*args, width=300, height=300, **kwargs)


def _time_interaction(scene):
    from webgpu.export.capture import capture_scene

    return next(i for i in capture_scene(scene).interactions if i.type == "time_animation")


def test_multidim_frames_and_range(webgpu_env, square):
    import ngsolve as ngs
    from ngsolve_webgpu.animate import MultidimAnimation
    from ngsolve_webgpu.isolines import IsolineRenderer

    gf = _multidim(square, 4, lambda k: (k + 1) * ngs.x)
    v0 = np.array(gf.vec)
    scene = _draw(webgpu_env, gf, square)
    anim = scene.render_objects[-1]
    assert isinstance(anim, MultidimAnimation) and anim.n_frames == 4
    assert len(anim.frames[0]["data_2d"]) == 4
    assert np.allclose(np.array(gf.vec), v0)  # frame 0 restored

    cmap = next(o for o in scene.render_objects if isinstance(o, IsolineRenderer)).colormap
    assert np.isclose(cmap.minval, 0) and np.isclose(cmap.maxval, 4)

    frames = [np.frombuffer(b, dtype=np.float32) for b in anim.frames[0]["data_2d"]]
    assert np.allclose(frames[2][3:], 3 * frames[0][3:])  # values scale with k + 1


def test_multidim_interaction_config(webgpu_env, square):
    import ngsolve as ngs

    gf = _multidim(square, 3, lambda k: ngs.x + k)
    scene = _draw(webgpu_env, gf, square, interpolate_multidim=True,
                  settings={"Multidim": {"t": 1, "speed": 5}})
    inter = _time_interaction(scene)
    cfg = inter.config
    assert (cfg["t"], cfg["speed"], cfg["interpolate"], cfg["animate"]) == (1, 5, True, False)
    assert all(len(t["frames"]) == 3 for t in cfg["targets"])


def test_multidim_deformation(webgpu_env, square):
    import ngsolve as ngs

    u = ngs.GridFunction(ngs.VectorH1(square, order=1))
    for k in range(1, 3):
        u.Set((0.1 * k * ngs.y, 0))
        u.AddMultiDimComponent(u.vec)
    u.Set((0, 0))
    scene = _draw(webgpu_env, u, square, deformation=True)
    anim = scene.render_objects[-1]
    assert len(anim.entries) == 2 and anim.entries[1][1] is u  # field and deformation

    gf = _multidim(square, 4, lambda k: ngs.x * k)
    with pytest.warns(UserWarning, match="differ in length"):
        scene = _draw(webgpu_env, gf, square, deformation=u)
    assert len(scene.render_objects[-1].entries) == 1


def test_single_gridfunction_not_animated(webgpu_env, square):
    import ngsolve as ngs
    from ngsolve_webgpu.animate import MultidimAnimation

    gf = ngs.GridFunction(ngs.H1(square, order=1))
    gf.Set(ngs.x)
    scene = _draw(webgpu_env, gf, square)
    assert not any(isinstance(o, MultidimAnimation) for o in scene.render_objects)


def test_multidim_z_deformation(webgpu_env, square):
    import ngsolve as ngs

    gf = _multidim(square, 3, lambda k: ngs.x * k)
    scene = _draw(webgpu_env, gf, square)
    entries = scene.render_objects[-1].entries
    assert len(entries) == 2 and entries[1][1] is gf  # z-lift follows the frames
