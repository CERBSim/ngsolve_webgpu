# Streamlines of a Stokes flow past a sphere, traced on the GPU.
# Writes a standalone fieldlines_demo.html, the tracing runs in the browser.
import os

os.environ["WEBGPU_EXPORTING"] = "1"

import numpy as np
from ngsolve import *
from netgen.occ import Box, Sphere, Pnt, OCCGeometry, X
from webgpu.colormap import Colormap
from webgpu.jupyter import Draw
from ngsolve_webgpu.mesh import MeshData, MeshElements2d
from ngsolve_webgpu.fieldlines import FieldLines

box = Box(Pnt(0, 0, 0), Pnt(3, 1, 1))
box.faces.name = "wall"
box.faces.Min(X).name = "inlet"
box.faces.Max(X).name = "outlet"
sphere = Sphere(Pnt(1, 0.5, 0.5), 0.2)
sphere.faces.name = "sphere"
mesh = Mesh(OCCGeometry(box - sphere).GenerateMesh(maxh=0.12))
mesh.Curve(2)

V = VectorH1(mesh, order=2, dirichlet="wall|sphere|inlet")
Q = H1(mesh, order=1)
fes = V * Q
(u, p), (v, q) = fes.TnT()
a = BilinearForm(InnerProduct(Grad(u), Grad(v)) * dx - div(u) * q * dx - div(v) * p * dx - 1e-8 * p * q * dx).Assemble()

# parabolic inflow with a swirl around the channel axis
profile = 16 * y * (1 - y) * z * (1 - z)
uin = CF((profile, -4 * (z - 0.5) * profile, 4 * (y - 0.5) * profile))
gf = GridFunction(fes)
gfu, gfp = gf.components
gfu.Set(uin, definedon=mesh.Boundaries("inlet"))
res = -a.mat * gf.vec
gf.vec.data += a.mat.Inverse(fes.FreeDofs(), inverse="pardiso") * res

# seeds on a grid in the inlet
s = np.linspace(0.06, 0.94, 14)
seeds = [(0.01, sy, sz) for sy in s for sz in s]

colormap = Colormap()
fieldlines = FieldLines(gfu, mesh, start_points=seeds, direction=1, length=4, max_points_per_line=800,
                        thickness=0.0012, tolerance=1e-4, colormap=colormap)
obstacle = MeshElements2d(MeshData(mesh.Boundaries("sphere")))
scene = Draw([fieldlines, obstacle], 1000, 600)
scene.options.camera.transform.rotate(-55, 25)
scene.options.camera.transform.scale(1.5)

scene.to_html("fieldlines_demo.html", title="GPU fieldlines: Stokes flow past a sphere")
