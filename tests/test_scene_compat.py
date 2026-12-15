"""ngsolve.webgui compatible scene methods: show, Redraw, GenerateHTML, MakeScreenshot."""

import numpy as np
import pytest


@pytest.fixture
def square():
    import ngsolve as ngs

    return ngs.Mesh(ngs.unit_square.GenerateMesh(maxh=0.2))


def _draw(webgpu_env, *args, **kwargs):
    from ngsolve_webgpu.jupyter import Draw

    if kwargs.get("show", True):  # a prepared canvas is taken by the next shown scene
        webgpu_env.ensure_canvas(300, 300)
    return Draw(*args, width=300, height=300, **kwargs)


def _image(webgpu_env, scene, name):
    from PIL import Image

    path = webgpu_env.output_dir / name
    webgpu_env.readback_texture(scene, path)
    return np.asarray(Image.open(path)).astype(int)


def _changed(a, b):
    return (np.abs(a - b).sum(-1) > 30).mean()


def _cf_renderer(scene):
    from ngsolve_webgpu.isolines import IsolineRenderer

    return next(o for o in scene.render_objects if isinstance(o, IsolineRenderer))


def test_show_false_then_draw(webgpu_env, square):
    import ngsolve as ngs
    from ngsolve_webgpu.jupyter import NGSolveScene

    scene = _draw(webgpu_env, ngs.x, square, show=False)
    assert isinstance(scene, NGSolveScene) and scene.canvas is None
    webgpu_env.ensure_canvas(300, 300)
    scene.Draw()
    assert scene.canvas is not None
    assert _image(webgpu_env, scene, "compat_show.png")[:, :, :3].min() < 200


def test_redraw_updates_data(webgpu_env, square):
    import ngsolve as ngs

    gf = ngs.GridFunction(ngs.H1(square, order=2))
    gf.Set(ngs.x)
    scene = _draw(webgpu_env, gf, square, min=0, max=1)
    before = _image(webgpu_env, scene, "compat_redraw_0.png")
    gf.Set(ngs.x * ngs.x)
    scene.Redraw()
    assert _changed(before, _image(webgpu_env, scene, "compat_redraw_1.png")) > 0.1


def test_redraw_with_arguments(webgpu_env, square):
    import ngsolve as ngs

    scene = _draw(webgpu_env, ngs.x, square)
    mat = scene.options.camera.transform.mat.copy()
    first = _cf_renderer(scene)

    scene.Redraw(ngs.y, square, max=0.5)
    r = _cf_renderer(scene)
    assert r is not first and r.colormap.fixed_max == 0.5 and r._scene is scene
    assert np.allclose(scene.options.camera.transform.mat, mat)

    scene.Redraw(order=3, min=0.1)  # keyword arguments change the previous call
    r = _cf_renderer(scene)
    assert r.data.order == 3 and (r.colormap.minval, r.colormap.maxval) == (0.1, 0.5)
    assert scene.view_settings.colormap.min == 0.1

    scene.Redraw(ngs.x, square, euler_angles=[30, 0, 0])
    assert not np.allclose(scene.options.camera.transform.mat, mat)


def test_generate_html(webgpu_env, square, tmp_path):
    import ngsolve as ngs

    scene = _draw(webgpu_env, ngs.x, square)
    page = scene.GenerateHTML(tmp_path / "shown.html")
    assert (tmp_path / "shown.html").read_text() == page
    assert 'RenderEngine.create("scene_canvas"' in page and "Tweakpane" in page

    hidden = _draw(webgpu_env, ngs.y, square, show=False, filename=tmp_path / "hidden.html")
    assert hidden.canvas is not None and (tmp_path / "hidden.html").stat().st_size > 1000


def test_make_screenshot(webgpu_env, square, tmp_path):
    import ngsolve as ngs
    from PIL import Image

    scene = _draw(webgpu_env, ngs.x, square, show=False)
    scene.MakeScreenshot(tmp_path / "shot.png", 300, 300)
    img = np.asarray(Image.open(tmp_path / "shot.png"))
    assert img.shape[:2] == (300, 300) and img[:, :, :3].min() < 200
