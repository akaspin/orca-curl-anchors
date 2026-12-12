# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "shapely>=2", "trimesh", "networkx", "manifold3d", "rtree"]
#
# [tool.orcaslicer.plugin]
# name = "Curl Anchors"
# description = "Anti-curl anchors: finds the overhanging edges that shrinkage lifts and writes drop-shaped ties with a brim under them into the G-code."
# author = "akaspin"
# version = "0.1.0"
# type = "slicing-pipeline"
# ///
"""Curl Anchors: the edges that curl up are found where the slicer's own support detection sees
overhangs (seams on the edges, intermediate lines between them), and a drop-shaped tie (tip on
the edge, bulb on the bed, brim around the bulb) is printed under each of them.

Two steps of the slicing pipeline:
  posSlice            per object: mesh -> overhangs layer by layer (OrcaSlicer's detect_overhangs)
                      -> seams and intermediate lines -> raw anchor shape, in the frame of the
                      object's slices (checked against the slices themselves). Seconds; cached
                      by geometry.
  psGCodePostProcess  the anchors are written into the G-code layer by layer (one loop or one
                      stroke per layer, own lift/travel/retract, `; FEATURE: Anchor`; on the
                      first layer a brim, width and gap from the plugin's config). On Bambu
                      printers this runs right after slicing on the file the preview shows.

Packed as one wheel (Orca refuses a plugin folder holding both a .py and a .whl): this file is
the package `curl_anchors`, the algorithm modules (anchor_trees, seam_lines,
gcode_anchors, overhangs, edge_chains) sit in its `core/` folder and import one
another as top-level modules.
"""
import contextlib
import hashlib
import io
import json
import os
import re
import sys
import time
import traceback

_CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "core")
if os.path.isdir(_CORE) and _CORE not in sys.path:
    sys.path.insert(0, _CORE)

import orca

# Orca audits every file a plugin opens and asks the user about anything outside its folders.
# These reads come from Python itself, not from us, and each opened that dialog mid-slice (on which
# Orca 2.5.3 crashed on macOS): a .pyc write on the first import of a module (open by file
# descriptor, no path to show), macOS's SystemVersion.plist read by sysconfig when scipy imports,
# and the import system and importlib.metadata (networkx asks it for backends) listing every
# sys.path entry: the working directory, the absent pythonXY.zip, the bundled site-packages.


def _foreign_path(p):
    if p in ("", "."):
        return True
    if not os.path.isdir(p):                          # pythonXY.zip: zipimport would open it
        return True
    return (os.path.basename(p) in ("site-packages", "dist-packages")
            and os.path.realpath(p).startswith(os.path.realpath(sys.base_prefix) + os.sep))


@contextlib.contextmanager
def _no_foreign_files():
    old = sys.dont_write_bytecode
    old_path = list(sys.path)
    sys.dont_write_bytecode = True
    sys.path[:] = [p for p in old_path if not _foreign_path(p)]
    try:
        if sys.platform == "darwin":
            import _osx_support
            if _osx_support._SYSTEM_VERSION is None:      # "" = unknown: only universal-build flags
                _osx_support._SYSTEM_VERSION = ""
        yield
    finally:
        sys.dont_write_bytecode = old
        sys.path[:] = old_path

_DEFAULTS = {"enabled": True,
             "brim_width": 5.0,       # mm of brim around each anchor base on the first layer, 0 = none
             "brim_gap": 0.1}         # mm between that brim and the anchor / the part
# The plugin's own settings page in Orca's plugin dialogs (instead of the raw JSON editor). Orca
# sandboxes it and hands it window.orca (getConfig/saveConfig/restoreDefaults/getContext/onConfig)
# and its theme as --orca-* CSS variables (resources/web/dialog/js/plugin-config-ui.js).
_CONFIG_UI = """
<style>
  body { font: 13px var(--orca-font, -apple-system, sans-serif); color: var(--orca-fg, #222);
         background: var(--orca-bg, #fff); margin: 0; padding: 4px 8px; }
  .row { display: grid; grid-template-columns: 160px 130px 1fr; align-items: center; gap: 10px;
         padding: 8px 0; border-bottom: 1px solid var(--orca-border, #ddd); }
  .row:last-of-type { border-bottom: 0; }
  label { font-weight: 600; }
  .hint { color: var(--orca-muted, #888); font-size: 12px; }
  input[type=number] { width: 70px; padding: 3px 6px; font: inherit; color: inherit;
         background: var(--orca-bg, #fff); border: 1px solid var(--orca-border, #ccc); border-radius: 4px; }
  input:disabled { opacity: .5; }
  .row > span:nth-child(2) { white-space: nowrap; }
  .unit { margin-left: 4px; color: var(--orca-muted, #888); }
  .bar { display: flex; justify-content: flex-end; gap: 10px; margin-top: 18px; }
  button { font: inherit; padding: 6px 18px; border-radius: 4px; border: 1px solid var(--orca-border, #ccc);
           background: var(--orca-bg, #eee); color: inherit; cursor: pointer; }
  button.main { background: var(--orca-accent, #009688); color: var(--orca-accent-fg, #fff); border-color: transparent; }
  button:disabled { opacity: .45; cursor: default; }
</style>
<div class="row"><label for="enabled">Anchors</label>
  <span><input type="checkbox" id="enabled"></span>
  <span class="hint">write anti-curl anchors under the overhanging edges</span></div>
<div class="row"><label for="brim_width">Anchor brim width</label>
  <span><input type="number" id="brim_width" min="0" max="30" step="0.5"><span class="unit">mm</span></span>
  <span class="hint">brim around each anchor base on the first layer; 0 = no brim</span></div>
<div class="row"><label for="brim_gap">Anchor brim gap</label>
  <span><input type="number" id="brim_gap" min="0" max="3" step="0.05"><span class="unit">mm</span></span>
  <span class="hint">gap between that brim and the anchor and the part</span></div>
<div class="bar">
  <button id="restore">Restore defaults</button>
  <button id="save" class="main" disabled>Save</button>
</div>
<script>
  var DEF = __DEFAULTS__;
  var $ = function (id) { return document.getElementById(id); };
  var saved = {};
  function read() {
    var c = { enabled: $("enabled").checked };
    ["brim_width", "brim_gap"].forEach(function (k) {
      var v = parseFloat($(k).value);
      c[k] = isFinite(v) && v >= 0 ? v : DEF[k];
    });
    return c;
  }
  function dirty() { return JSON.stringify(read()) !== JSON.stringify(saved); }
  function refresh() {
    var ctx = window.orca.getContext() || {};
    var ro = ctx.readOnly === true;
    ["enabled", "brim_width", "brim_gap"].forEach(function (k) { $(k).disabled = ro; });
    $("brim_width").disabled = ro || !$("enabled").checked;
    $("brim_gap").disabled = ro || !$("enabled").checked || read().brim_width === 0;
    $("save").disabled = ro || !dirty();
    $("restore").disabled = ro || (ctx.scope === "preset" && !ctx.hasPresetOverride);
  }
  function show(cfg) {
    var c = Object.assign({}, DEF, cfg || {});
    $("enabled").checked = c.enabled !== false;
    $("brim_width").value = c.brim_width;
    $("brim_gap").value = c.brim_gap;
    saved = read();
    refresh();
  }
  ["enabled", "brim_width", "brim_gap"].forEach(function (k) {
    $(k).addEventListener("input", refresh);
    $(k).addEventListener("change", refresh);
  });
  $("save").addEventListener("click", function () { window.orca.saveConfig(read()); });
  $("restore").addEventListener("click", function () { window.orca.restoreDefaults(); });
  window.orca.onConfig(show);
</script>
"""

_CACHE = {}          # geometry hash -> (part, body, lines) in the object frame (bed z=0)


def _cfg(self):
    try:
        c = json.loads(self.get_config() or "{}")
    except (TypeError, ValueError):
        c = {}
    return {**_DEFAULTS, **(c if isinstance(c, dict) else {})}


def _object_mesh(obj):
    """Model parts of a PrintObject through its trafo (object -> print), as one trimesh."""
    import numpy as np
    import trimesh
    T = np.asarray(obj.trafo(), float)
    parts = []
    for v in obj.model_object().volumes():
        if not v.is_model_part():
            continue
        m = v.mesh()
        V = np.asarray(m.vertices(), float); F = np.asarray(m.triangles(), np.int64)
        M = T @ np.asarray(v.matrix(), float)
        V = V @ M[:3, :3].T + M[:3, 3]
        parts.append(trimesh.Trimesh(V, F, process=False))
    if not parts:
        return None
    mesh = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
    mesh.apply_translation([0, 0, -mesh.bounds[0][2]])
    return mesh


def _islands_bbox(layer, k):
    import numpy as np
    pts = [np.array(ex.contour.as_array(), float) * k for ex in layer.lslices()]
    if not pts:
        return None
    P = np.vstack(pts)
    return P.min(axis=0), P.max(axis=0)


def _align_to_slices(obj, mesh):
    """Fit mesh XY to the object's own slices (offset and scale from the bbox of one layer):
    the slice frame is centred and may carry shrink compensation, neither is exposed."""
    import numpy as np
    k = orca.slicing.unscale(1000000) / 1e6
    layers = obj.layers()
    if not layers:
        return None
    L = layers[min(len(layers) - 1, max(1, len(layers) // 4))]
    bb = _islands_bbox(L, k)
    if bb is None:
        return None
    s = mesh.section(plane_origin=[0, 0, L.slice_z], plane_normal=[0, 0, 1])
    if s is None:
        return None
    P = s.vertices[:, :2]
    mlo, mhi = P.min(axis=0), P.max(axis=0)
    sc = (bb[1] - bb[0]) / np.maximum(mhi - mlo, 1e-9)
    M = np.eye(4); M[0, 0], M[1, 1] = sc
    M[:2, 3] = bb[0] - mlo * sc
    mesh.apply_transform(M)
    return dict(z=float(L.print_z), center=((bb[0] + bb[1]) / 2).tolist(), size=(bb[1] - bb[0]).tolist(),
                scale=sc.tolist())


def _geo_key(mesh):
    import numpy as np
    h = hashlib.sha1(np.round(mesh.vertices, 4).tobytes())
    h.update(np.asarray(mesh.faces).tobytes())
    return h.hexdigest()


def _gcode_objects(lines, z_ref):
    """Bbox centre and size of the outer walls of each `; OBJECT_ID:` on the layer z_ref
    (no ids: the whole layer as one object)."""
    import numpy as np
    z = None; oid = "all"; feat = ""; x = y = 0.0; boxes = {}
    for ln in lines:
        if ln.startswith("; Z_HEIGHT:"):
            z = float(ln.split(":")[1])
        elif ln.startswith("; OBJECT_ID:"):
            oid = ln.split(":")[1].strip()
        elif ln.startswith("; start printing object, unique label id:"):      # Orca, Bambu printers
            oid = ln.rsplit(":", 1)[1].strip()
        elif ln.startswith("; stop printing object"):
            oid = "all"
        elif ln.startswith("; FEATURE:"):
            feat = ln[10:].strip()
        elif ln.startswith("G1") or ln.startswith("G0"):
            mx = re.search(r"X([-\d.]+)", ln); my = re.search(r"Y([-\d.]+)", ln); me = re.search(r"E([-\d.]+)", ln)
            nx = float(mx.group(1)) if mx else x; ny = float(my.group(1)) if my else y
            if z is not None and abs(z - z_ref) < 1e-4 and feat == "Outer wall" and me and float(me.group(1)) > 0:
                b = boxes.setdefault(oid, [np.inf, np.inf, -np.inf, -np.inf])
                b[0] = min(b[0], x, nx); b[1] = min(b[1], y, ny); b[2] = max(b[2], x, nx); b[3] = max(b[3], y, ny)
            x, y = nx, ny
    return {k: (np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]), np.array([b[2] - b[0], b[3] - b[1]]))
            for k, b in boxes.items()}


class CurlAnchors(orca.slicing.SlicingPipelineCapabilityBase):
    def __init__(self):
        super().__init__()
        self._objects = {}       # PrintObject id -> dict(part, body, lines, ref)

    def get_name(self):
        return "Curl Anchors"

    def get_default_config(self):
        return _DEFAULTS

    def has_config_ui(self):
        return True

    def get_config_ui(self):
        return _CONFIG_UI.replace("__DEFAULTS__", json.dumps(_DEFAULTS))

    def execute(self, ctx):
        try:
            cfg = _cfg(self)
            if not cfg["enabled"]:
                return orca.ExecutionResult.skipped("Curl Anchors: disabled")
            with _no_foreign_files():
                if ctx.step == orca.slicing.Step.posSlice and ctx.object is not None:
                    return self._on_slice(ctx, cfg)
                if ctx.step == orca.slicing.Step.psGCodePostProcess and ctx.gcode_path:
                    return self._on_gcode(ctx, cfg)
            return orca.ExecutionResult.success()
        except Exception:
            # fatal: a recoverable failure is only logged, and a G-code without the anchors the
            # user expects must not pass silently
            return orca.ExecutionResult.failure(orca.PluginResult.FatalError,
                                                "Curl Anchors failed:\n" + traceback.format_exc())

    def _on_slice(self, ctx, cfg):
        import anchor_trees
        obj = ctx.object
        mesh = _object_mesh(obj)
        if mesh is None:
            return orca.ExecutionResult.skipped("Curl Anchors: no model part")
        ref = _align_to_slices(obj, mesh)
        if ref is None:
            return orca.ExecutionResult.skipped("Curl Anchors: no slices to align to")
        key = _geo_key(mesh)
        t = time.time()
        if key not in _CACHE:
            with contextlib.redirect_stdout(io.StringIO()):             # the fit prints per point
                body, lines, info = anchor_trees.build_object(mesh, log=lambda *_: None)
            _CACHE[key] = (body, lines, info)
        body, lines, info = _CACHE[key]
        self._objects[obj.id()] = dict(part=mesh, body=body, lines=lines, ref=ref)
        return orca.ExecutionResult.success(
            f"Curl Anchors: object {obj.id()}: seams {info['seams']}, intermediate {info['lines']}, "
            f"grid {info['grid']} mm, {time.time() - t:.1f} s")

    def _on_gcode(self, ctx, cfg):
        import numpy as np
        import trimesh
        import gcode_anchors as G
        objs = [o for o in self._objects.values() if o["body"] is not None]
        if not objs:
            return orca.ExecutionResult.success("Curl Anchors: nothing to anchor")
        with open(ctx.gcode_path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        lw = next((float(l.split(":")[1]) for i, l in enumerate(lines) if l.startswith("; LINE_WIDTH:")
                   and i and lines[i - 1].startswith("; FEATURE: Outer wall")), None)
        if lw:
            G.LW = lw
        parts, bodies, seams, used = [], [], [], 0
        cache_g = {}
        for o in objs:
            zr = round(o["ref"]["z"], 4)
            if zr not in cache_g:
                cache_g[zr] = _gcode_objects(lines, zr)
            want = np.array(o["ref"]["size"]) - G.LW            # walls sit lw/2 inside the slice
            for gid, (c, sz) in cache_g[zr].items():
                if np.all(np.abs(sz - want) < max(0.3, 0.02 * want.max())):
                    d = np.r_[c - np.array(o["ref"]["center"]), 0.0]
                    p = o["part"].copy(); p.apply_translation(d); parts.append(p)
                    b = o["body"].copy(); b.apply_translation(d); bodies.append(b)
                    seams += [q + d for q in o["lines"]]
                    used += 1
        if not used:
            return orca.ExecutionResult.success("Curl Anchors: no object of the G-code matched the slices")
        part = trimesh.util.concatenate(parts) if len(parts) > 1 else parts[0]
        body = trimesh.util.concatenate(bodies) if len(bodies) > 1 else bodies[0]
        msg = []
        out = G.insert_anchors(lines, part, body, seams, log=msg.append,
                               brim=(cfg["brim_width"], cfg["brim_gap"]))
        with open(ctx.gcode_path, "w", encoding="utf-8") as f:
            f.write("\n".join(out) + "\n")
        return orca.ExecutionResult.success(f"Curl Anchors: {used} object(s); " + "; ".join(msg))


@orca.plugin
class CurlAnchorsPackage(orca.base):
    def register_capabilities(self):
        orca.register_capability(CurlAnchors)
