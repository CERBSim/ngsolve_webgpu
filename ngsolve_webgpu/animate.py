import numpy as np
from webgpu.renderer import MultipleRenderer, Renderer


class Animation(MultipleRenderer):
    """Wrap a renderer and let users scrub through stored timesteps.

    The wrapper crawls the underlying CoefficientFunction tree for
    GridFunction and Parameter objects. Calling ``add_time()`` snapshots
    the current state.

    Frame switching is handled entirely by the JS engine's
    ``time_animation`` interaction handler (both in live and export modes).
    ``get_export_interactions()`` pre-bakes all frame data so the JS
    slider can upload the right snapshot without a Python round-trip.
    """

    def __init__(self, child):
        super().__init__([child])
        self.child = child
        self.data = child.data
        self.max_time = -1
        self.gfs = set()
        self.parameters = dict()
        self.crawl_function(self.data.cf)

    # ------------------------------------------------------------------ #
    # Pipeline plumbing
    # ------------------------------------------------------------------ #

    def get_bounding_box(self):
        return self.child.get_bounding_box()

    def _update_and_create_render_pipeline(self, options):
        # Delegate fully to the child so its gpu_objects get updated.
        self.child._update_and_create_render_pipeline(options)
        self._timestamp = options.timestamp

    @property
    def transparent(self):
        return self.child.transparent

    def select(self, options, x, y):
        self.child.select(options, x, y)

    # ------------------------------------------------------------------ #
    # Time control
    # ------------------------------------------------------------------ #

    def crawl_function(self, f):
        if f is None:
            return
        import ngsolve as ngs
        if isinstance(f, ngs.GridFunction):
            self.gfs.add(f)
        elif isinstance(f, (ngs.Parameter, ngs.ParameterC)):
            self.parameters[f] = []
        else:
            for c in f.data["childs"]:
                self.crawl_function(c)

    def add_time(self):
        """Snapshot the current GridFunction values and parameter values."""
        self.max_time += 1
        for gf in self.gfs:
            gf.AddMultiDimComponent(gf.vec)
        for par, vals in self.parameters.items():
            vals.append(par.Get())

    def _apply_time(self, time_index):
        for gf in self.gfs:
            gf.vec.data = gf.vecs[time_index + 1]
        for p, vals in self.parameters.items():
            p.Set(vals[time_index])

    # ------------------------------------------------------------------ #
    # Export integration
    # ------------------------------------------------------------------ #

    # Names of buffers on the child renderer that hold per-frame data.
    # CFRenderer caches its function-value buffers in `_buffers` under
    # these keys. Add more here as new renderers gain animation support.
    _ANIMATED_BUFFER_KEYS = ("data_2d", "data_3d")

    def get_export_interactions(self, options, buffer_registry):
        """Capture per-frame buffer contents and emit a time_animation interaction.

        Re-evaluates the child for every stored frame, reads back the
        affected GPU buffers, and stores them as raw frame buffers in the
        registry. The JS engine's ``time_animation`` handler uploads the
        right snapshot to the live buffer when the slider moves.
        """
        from webgpu.utils import read_buffer
        from webgpu.export.format import Interaction

        if self.max_time < 0:
            return []

        child_buffers = getattr(self.child, "_buffers", None)
        if not child_buffers:
            return []

        # Identify animated buffers that the child actually uses and that
        # the registry already knows about (i.e. they're bound somewhere).
        targets = []
        for key in self._ANIMATED_BUFFER_KEYS:
            buf = child_buffers.get(key)
            if buf is None:
                continue
            try:
                buf_id = buffer_registry.get_id(buf)
            except KeyError:
                continue
            targets.append({"key": key, "proxy": buf, "buffer_id": buf_id, "frames": []})

        if not targets:
            return []

        for i in range(self.max_time + 1):
            self._apply_time(i)
            self.child.data._timestamp = -1
            self.child.set_needs_update()
            self.child._update_and_create_render_pipeline(options)
            for t in targets:
                data = bytes(read_buffer(t["proxy"]))
                frame_id = buffer_registry.add_raw_buffer("frame", data)
                t["frames"].append(frame_id)

        return [
            Interaction(
                type="time_animation",
                buffer_id=targets[0]["buffer_id"],  # primary (also in `targets`)
                config={
                    "label": "Time",
                    "targets": [
                        {"buffer_id": t["buffer_id"], "frames": t["frames"]}
                        for t in targets
                    ],
                },
            )
        ]


class MultidimAnimation(Renderer):
    """Frames of multidim GridFunctions, one per entry of ``gf.vecs``, for function data
    drawn by other renderers. Draws nothing itself; the JS engine uploads (or blends)
    the frames into the shared function buffers.

    Place it after the renderers using the data, so it sees what they evaluate
    (e.g. volume data for clipping)."""

    n_vertices = 0
    n_instances = 0

    def __init__(self, entries, time_settings, colormap=None, value_range=None):
        """entries: [(FunctionData, GridFunction)], all GridFunctions with the same number
        of vecs. value_range: callable giving the shown (min, max) of the current data,
        used to fix the colormap to the range over all frames."""
        super().__init__(label="MultidimAnimation")
        self.entries = entries
        self.n_frames = len(entries[0][1].vecs)
        self.time_settings = time_settings
        self.colormap = colormap
        self.value_range = value_range
        self.frames = None  # per entry: {"data_2d": [bytes], "data_3d": [bytes]}

    def get_bounding_box(self):
        return None

    def _update_and_create_render_pipeline(self, options):
        if self.frames is None:
            self._compute_frames()
        self._timestamp = options.timestamp

    def render(self, options):
        pass

    def _compute_frames(self):
        self.frames = [{"data_2d": [], "data_3d": []} for _ in self.entries]
        saved = []
        for fd, gf in self.entries:
            vec = gf.vec.CreateVector()
            vec.data = gf.vec
            saved.append((fd.data_2d, fd.data_3d, fd.minval, fd.maxval, vec))
        lo, hi = np.inf, -np.inf
        try:
            for i in range(self.n_frames):
                for (fd, gf), frames, (*_, vec0) in zip(self.entries, self.frames, saved):
                    gf.vec.data = vec0 if i == 0 else gf.vecs[i]
                    fd._create_data()
                    for key in ("data_2d", "data_3d"):
                        data = getattr(fd, key)
                        if data is not None:
                            frames[key].append(np.asarray(data, dtype=np.float32).tobytes())
                if self.value_range is not None:
                    a, b = self.value_range()
                    lo, hi = min(lo, a), max(hi, b)
        finally:
            for (fd, gf), (d2, d3, mn, mx, vec0) in zip(self.entries, saved):
                gf.vec.data = vec0
                fd.data_2d, fd.data_3d, fd.minval, fd.maxval = d2, d3, mn, mx
        cmap = self.colormap
        if cmap is not None and cmap.autoscale and lo <= hi:
            lo = lo if cmap.fixed_min is None else cmap.fixed_min
            hi = hi if cmap.fixed_max is None else cmap.fixed_max
            cmap.fixed_min, cmap.fixed_max = lo, hi
            cmap.set_min_max(lo, hi, set_autoscale=False)

    def get_export_interactions(self, options, buffer_registry):
        from webgpu.export.format import Interaction

        if self.frames is None:
            self._compute_frames()
        targets = []
        for (fd, _), frames in zip(self.entries, self.frames):
            for key, buf in (("data_2d", fd.gpu_2d), ("data_3d", fd.gpu_3d)):
                if buf is None or len(frames[key]) != self.n_frames:
                    continue
                try:
                    buf_id = buffer_registry.get_id(buf)
                except KeyError:
                    continue
                ids = [buffer_registry.add_raw_buffer("frame", data) for data in frames[key]]
                targets.append({"buffer_id": buf_id, "frames": ids})
        if not targets:
            return []
        ts = self.time_settings
        return [Interaction(
            type="time_animation",
            buffer_id=targets[0]["buffer_id"],
            config={
                "label": "Time",
                "targets": targets,
                "t": float(ts.t),
                "animate": bool(ts.animate),
                "speed": float(ts.speed),
                "interpolate": bool(ts.interpolate),
                "loop": bool(ts.loop),
                "open": True,
                "settings": "time",
            },
        )]
