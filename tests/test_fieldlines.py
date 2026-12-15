import numpy as np
import ngsolve as ngs


def _trace(webgpu_env, cf, mesh, **kwargs):
    from webgpu.testing import readback_scene
    from ngsolve_webgpu.fieldlines import FieldLines

    webgpu_env.ensure_canvas(300, 300)
    fl = FieldLines(cf, mesh, **kwargs)
    # the engine traces when it renders
    readback_scene(webgpu_env.wj.Draw([fl], 300, 300))
    return [line for line in fl.read_lines() if line is not None]


def test_fieldlines_constant_field(webgpu_env):
    mesh = ngs.Mesh(ngs.unit_cube.GenerateMesh(maxh=0.25))
    d = np.array([1.0, 0.3, 0.2])
    lines = _trace(webgpu_env, ngs.CF(tuple(d)), mesh, num_lines=10, seed=1, length=4)
    assert len(lines) == 10
    d /= np.linalg.norm(d)
    for line in lines:
        assert line["status"] == ("BOUNDARY", "BOUNDARY")
        r = line["points"] - line["points"][0]
        assert np.abs(r - np.outer(r @ d, d)).max() < 1e-5
        for end in (line["points"][0], line["points"][-1]):
            assert np.min(np.minimum(end, 1 - end)) < 1e-5


def test_fieldlines_rotation_prisms(webgpu_env):
    # structured prisms: quad faces split with different diagonals
    from ngsolve.meshes import MakeStructured3DMesh

    mesh = MakeStructured3DMesh(hexes=False, prism=True, nx=5)
    cf = ngs.CF((-(ngs.y - 0.5), ngs.x - 0.5, 0.1))
    lines = _trace(webgpu_env, cf, mesh, num_lines=10, seed=2, length=4, tolerance=1e-5)
    for line in lines:
        P, t = line["points"], line["t"]
        radius = np.linalg.norm(P[:, :2] - 0.5, axis=1)
        assert np.ptp(radius) < 1e-4
        i0 = np.argmin(np.abs(t))
        assert np.abs(P[:, 2] - (P[i0, 2] + 0.1 * t)).max() < 1e-4
