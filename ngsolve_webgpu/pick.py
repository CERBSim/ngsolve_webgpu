"""Interpret WebGPU pick events for NGSolve mesh renderers."""

import ctypes as ct
import numpy as np
from webgpu.uniforms import UniformBase


class HighlightUniforms(UniformBase):
    _binding = 57
    _fields_ = [
        ("renderer_id", ct.c_uint32),
        ("element_id", ct.c_uint32),
        ("region_index", ct.c_uint32),
        ("solid_index", ct.c_uint32),
        ("owner_id", ct.c_uint32),
        ("padding", ct.c_uint32 * 3),
    ]

    def __init__(self, owner_id=0, **kwargs):
        # owner_id: _id of the renderer the uniform belongs to, see highlight.wgsl
        super().__init__(renderer_id=0, element_id=0xFFFFFFFF, region_index=0xFFFFFFFF,
                         solid_index=0xFFFFFFFF, owner_id=owner_id, **kwargs)


class RegionSelection:
    """Selected regions of one renderer (binding 58, ``HAS_SELECTION`` in
    highlight.wgsl), by the region index the renderer draws with."""

    def __init__(self, mesh_data):
        mesh_data = getattr(mesh_data, "mesh_data", mesh_data)
        n = max(len(mesh_data.material_names), len(mesh_data.boundary_names), 1)
        self.flags = np.zeros(n, dtype=np.uint32)
        self._buffer = None

    def set(self, indices):
        self.flags[:] = 0
        for i in indices:
            if 0 <= i < len(self.flags):
                self.flags[i] = 1
        if self._buffer is not None:
            from webgpu.utils import write_array_to_buffer

            write_array_to_buffer(self._buffer, self.flags)

    def get_bindings(self):
        from webgpu.utils import BufferBinding, buffer_from_array

        self._buffer = buffer_from_array(self.flags, reuse=self._buffer, use_cache=False)
        return [BufferBinding(58, self._buffer)]


class MeshPickResult:
    """Rich pick result for mesh-based renderers.

    Decodes the raw SelectEvent user_data (2 x uint32) written by
    select2dElement / select3dElement / select_clipping shaders:

    * channel 2 = element number among the drawn ones (a quad once, not per half)
    * channel 3 = region index (0-based)
    """

    def __init__(self, event, mesh, options, kind="surface"):
        """*mesh* is a ``MeshData`` (or an ngsolve mesh, deprecated)."""
        self.event = event
        self.kind = kind  # "surface", "volume", or "clipping"
        self.element_nr = int(event.uint32[0])
        self.region_index = int(event.uint32[1])
        self.world_pos = event.calculate_position(options)

        # Derive region name: surface on 3D uses boundaries; on 2D surface=volume uses materials
        try:
            boundaries = kind == "surface" and mesh.dim == 3
            if hasattr(mesh, "material_names"):
                names = mesh.boundary_names if boundaries else mesh.material_names
            else:
                names = mesh.GetBoundaries() if boundaries else mesh.GetMaterials()
            self.region_name = names[self.region_index] if self.region_index < len(names) else f"region {self.region_index}"
        except Exception:
            self.region_name = f"region {self.region_index}"

    def evaluate(self, cf, mesh):
        """Evaluate a CoefficientFunction at the picked world position."""
        try:
            mip = mesh(*self.world_pos)
            return np.array(cf(mip))
        except Exception:
            return None

    @property
    def kind_label(self):
        """Short label for display."""
        return {"surface": "Surf", "volume": "Vol", "clipping": "Clip"}.get(self.kind, self.kind)

    def __repr__(self):
        pos = self.world_pos
        return (
            f"MeshPickResult(kind={self.kind}, el={self.element_nr}, "
            f"region={self.region_name}, "
            f"pos=({pos[0]:.4g}, {pos[1]:.4g}, {pos[2]:.4g}))"
        )


class GeoPickResult:
    """Pick result for geometry renderers (OCC faces/edges).

    Select texture encoding from geo shaders:

    * channel 2 (uint32[0]) = geo_type: 0=vertex, 1=edge, 2=face
    * channel 3 (uint32[1]) = index (face/edge descriptor index)
    """

    def __init__(self, event, geo, options):
        self.event = event
        self.geo_type = int(event.uint32[0])  # 0=vertex, 1=edge, 2=face
        self.index = int(event.uint32[1])
        self.world_pos = event.calculate_position(options)
        try:
            if self.geo_type == 2:
                self.name = geo.faces[self.index].name or ""
            elif self.geo_type == 1:
                self.name = geo.edges[self.index].name or ""
            else:
                self.name = ""
        except Exception:
            self.name = ""

    @property
    def kind_label(self):
        return {0: "Vertex", 1: "Edge", 2: "Face"}.get(self.geo_type, "?")
