# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "scipy", "shapely>=2", "trimesh", "networkx", "manifold3d", "rtree"]
#
# [tool.orcaslicer.plugin]
# name = "Curl Anchors"
# description = "Anti-curl anchors: finds the overhanging edges that shrinkage lifts and writes drop-shaped ties with a brim under them into the G-code."
# author = "akaspin"
# version = "0.5.6"
# type = "slicing-pipeline"
# ///
"""Curl Anchors: the edges that curl up are found where the slicer's own support detection sees
overhangs (seams on the edges, intermediate lines between them), and a drop-shaped tie (tip on
the edge, bulb on the bed, brim around the bulb) is printed under each of them. An edge with the part
itself below gets one that stands on it (anchor_trees.stand).

Steps of the slicing pipeline:
  posSlice            per object: mesh -> overhangs layer by layer (OrcaSlicer's detect_overhangs)
                      -> seams and intermediate lines -> raw anchor shape, in the frame of the
                      object's slices (checked against the slices themselves). Seconds; cached
                      by geometry.
  posIroning          with supports on: the anchors are shown to Orca's support step as part of the
  posSupportMaterial  object, so the supports are built around them; then the outlines go back. Support
                      blockers, enforcers and paint are read again here: changing them redoes this step only.
  psGCodePostProcess  the anchors are written into the G-code layer by layer, each instance's
                      block right after its start marker (its nozzle and filament; one loop or
                      one stroke per layer, the machine left as found, tagged `Anchor`; on the
                      first layer a brim, width and gap from the plugin's config; the part's own brim is cut out around them). On Bambu
                      printers this runs right after slicing on the file the preview shows,
                      on the others when the G-code is exported. What is left of the supports on
                      an anchor is cut out of their lines: when only the supports were changed,
                      Orca redoes them without posIroning, so they do not know the anchors.

A panel under the 3D view shows the work and then the result, a notification repeats it after
slicing.

Which parts get anchors: those whose filament warps (_warps: the shrinkage set in its preset, or its
softening temperature where none is set). A support blocker part or blocker paint takes the anchors
away; an enforcer or enforcer paint asks for them on any filament, with the supports on or off; with
them on the supports there are left out of the G-code (merge_supports, support_swap.py). Orca only tells that a part is painted, not where: the paint is read from a copy
of the project written on the UI thread, which the panel's page is asked to reach (_Panel.on_ui).

Packed as one wheel (Orca refuses a plugin folder holding both a .py and a .whl): this file is
the package `curl_anchors`, the algorithm modules (anchor_trees, seam_lines, keels,
gcode_anchors, overhangs, edge_chains, zones) sit in its `core/` folder and import one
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
             "min_shrink": 0.4,       # %, filaments that shrink less get no anchors by themselves; 0 = any filament
             "merge_supports": True,    # where an enforcer or enforcer paint asks for anchors: no supports there
             "build_plate_only": False,   # as of the supports: True = no anchors that stand on the part itself
             "intermediate": True,    # the anchors between those at the edges and corners
             "spacing": -1.0,         # mm, widest gap between neighbouring anchors of an edge; -1 = by filament
             "weld_gap": -1.0,        # factor on the gaps of the dashed weld worked out from the shrinkage: 0 = a whole weld, -1 = as worked out
             "weld_dash": -1.0,       # factor on the welded stretches between them, -1 = as worked out
             "weld_mid": True,        # dashes on the anchors between the edges and corners
             "weld_edges": False,     # dashes on the anchors at the edges and corners
             "weld_feet": False,      # dashes under the anchors that stand on the part
             "weld_width": -1.0,      # mm, how wide the nose of an anchor is where it touches the part: -1 = one line, by the nozzle; two at the most
             "weld_one_line": False,  # the nose of an anchor at the part: False = two lines, there and back; True = one, shorter: on the trial plate it came off harder than two
             "weld_interface": 0.0,   # mm, width of the weld printed with the support interface filament, 0 = with the part's own
             "brim_width": 5.0}       # mm of brim around each anchor base on the first layer, fused to it, 0 = none
# The plugin's own settings page in Orca's plugin dialogs (instead of the raw JSON editor). Orca
# sandboxes it and hands it window.orca (getConfig/saveConfig/restoreDefaults/getContext/onConfig)
# and its theme as --orca-* CSS variables (resources/web/dialog/js/plugin-config-ui.js).
_CONFIG_UI = """
<style>
  body { font: 13px var(--orca-font, -apple-system, sans-serif); color: var(--orca-fg, #222);
         background: var(--orca-bg, #fff); margin: 0; padding: 4px 8px; }
  .row { display: grid; grid-template-columns: 170px 170px 1fr; align-items: center; gap: 10px;
         padding: 8px 0; border-bottom: 1px solid var(--orca-border, #ddd); }
  .row:last-of-type { border-bottom: 0; }
  h4 { margin: 18px 0 2px; font-size: 13px; color: var(--orca-accent, #009688); }
  h4:first-of-type { margin-top: 4px; }
  label { font-weight: 600; }
  label.more { cursor: pointer; justify-self: start; border-bottom: 1px dotted var(--orca-muted, #888); }
  label.more:hover, label.more.open { color: var(--orca-accent, #009688); border-color: currentColor; }
  label.more:focus-visible { outline: 2px solid var(--orca-accent, #009688); outline-offset: 2px; }
  .look { padding: 10px 0 14px; border-bottom: 1px solid var(--orca-border, #ddd); }
  .look img { display: block; width: 100%; max-width: 900px; border-radius: 4px; }
  .look div { margin-top: 8px; user-select: text; -webkit-user-select: text; }
  .hint { color: var(--orca-muted, #888); font-size: 12px; }
  input[type=number] { width: 70px; padding: 3px 6px; font: inherit; color: inherit;
         background: var(--orca-bg, #fff); border: 1px solid var(--orca-border, #ccc); border-radius: 4px; }
  select { width: 166px; padding: 3px 4px; font: inherit; color: inherit;
         background: var(--orca-bg, #fff); border: 1px solid var(--orca-border, #ccc); border-radius: 4px; }
  input:disabled, select:disabled { opacity: .5; }
  .row > span:nth-child(2) { white-space: nowrap; }
  .unit { margin-left: 4px; color: var(--orca-muted, #888); }
  .bar { display: flex; justify-content: flex-end; gap: 10px; margin-top: 18px; }
  button { font: inherit; padding: 6px 18px; border-radius: 4px; border: 1px solid var(--orca-border, #ccc);
           background: var(--orca-bg, #eee); color: inherit; cursor: pointer; }
  button.main { background: var(--orca-accent, #009688); color: var(--orca-accent-fg, #fff); border-color: transparent; }
  button:disabled { opacity: .45; cursor: default; }
  input.bad { border-color: #c62828; }
  #note { margin-right: auto; align-self: center; }
  #note.bad { color: #c62828; }
  input:focus-visible, button:focus-visible { outline: 2px solid var(--orca-accent, #009688); outline-offset: 1px; }
</style>
<h4>Anchors</h4>
<div class="row"><label for="enabled">Anchors</label>
  <span><input type="checkbox" id="enabled"></span>
  <span class="hint">write anti-curl anchors under the overhanging edges and corners</span></div>
<div class="row"><label for="min_shrink" data-plain="1">Least shrinkage</label>
  <span><input type="number" id="min_shrink" min="0" max="5" step="0.1"><span class="unit">%</span></span>
  <span class="hint">filaments that shrink less get no anchors: ABS set to 99.3 % shrinks 0.7 %. With 100 % in the filament preset the kind of plastic decides: ABS, ASA, PC, nylon, PP, PE, PPS get anchors, PLA, PETG and TPU do not, others by their softening temperature, from 85 °C up. 0 = any filament. For one part or place use Orca's support blockers, enforcers and support painting</span></div>
<div class="row"><label for="intermediate">Intermediate anchors</label>
  <span><input type="checkbox" id="intermediate"></span>
  <span class="hint">on = also anchors between those at the edges and corners; off = only at the edges and corners. A round part with no edge to hold it by keeps its anchors</span></div>
<div class="row"><label for="spacing">Intermediate spacing</label>
  <span><input type="number" id="spacing" min="-1" data-least="1" max="200" step="1"><span class="unit">mm</span></span>
  <span class="hint">an anchor at least this often between those at the edges and corners. -1 = by filament: ABS, ASA, PETG, PA 10, PLA 20, PC 5, TPU 100</span></div>
<div class="row"><label for="merge_supports">Merge with supports</label>
  <span><input type="checkbox" id="merge_supports"></span>
  <span class="hint">with supports on, where a support enforcer or enforcer painting gets anchors: on = the anchors hold the part there and the supports everywhere else; off = both are printed there, the supports around the anchors</span></div>
<div class="row"><label for="build_plate_only">On build plate only</label>
  <span><input type="checkbox" id="build_plate_only"></span>
  <span class="hint">as with supports: on = anchors stand on the build plate only; off = where the part itself is below, they stand on it and leave a scar at both ends</span></div>
<h4>Dashes: where an anchor touches the part along its line</h4>
<div class="row"><label for="dashes_on">Dashes on</label>
  <span><select id="dashes_on"><option value="none">None</option><option value="mid">Intermediate anchors</option>
    <option value="all">All anchors</option></select></span>
  <span class="hint">these anchors touch the part in dashes and break off easier, the others all along. The ones at the edges and corners are pulled the hardest and hold less with dashes</span></div>
<div class="row"><label for="weld_feet">Dashes on anchor feet</label>
  <span><input type="checkbox" id="weld_feet"></span>
  <span class="hint">where an anchor stands on the part, not on the plate: on = its foot is in dashes too, so that it breaks off at both ends; off = all along</span></div>
<div class="row"><label for="weld_gap">Dash gaps</label>
  <span><input type="number" id="weld_gap" min="-1" max="5" step="0.1"></span>
  <span class="hint">the gaps between the dashes, up to 3 mm: where the shrinkage pulls hard there are few, elsewhere more. -1 = worked out by the plugin, any other number multiplies what it worked out, 0 = no gaps anywhere</span></div>
<div class="row"><label for="weld_dash">Dash length</label>
  <span><input type="number" id="weld_dash" min="-1" max="5" step="0.1"></span>
  <span class="hint">the dashes themselves, about 2 mm. -1 = worked out by the plugin, any other number multiplies what it worked out</span></div>
<h4>Tip: how an anchor touches the part on a layer</h4>
<div class="row"><label for="weld_width">Tip width</label>
  <span><input type="number" id="weld_width" min="-1" max="2" step="0.1"><span class="unit">mm</span></span>
  <span class="hint">how wide the tip of an anchor is where it touches the part, under steep edges: wider holds more and leaves more of a scar. -1 = one line of the slicer, about 0.4 mm with a 0.4 mm nozzle; never less than one line or more than two</span></div>
<div class="row"><label for="weld_one_line">One-line tip</label>
  <span><input type="checkbox" id="weld_one_line"></span>
  <span class="hint">under steep edges: off = the tip is two lines, there and back; on = a single line, very short. In our trial print the single line was harder to break off than the two, so leave it off</span></div>
<div class="row"><label for="weld_interface">Interface tip width</label>
  <span><input type="number" id="weld_interface" min="0" max="3" step="0.1"><span class="unit">mm</span></span>
  <span class="hint">the tip is printed with the filament set as Support interface filament, wider and without dashes, on the layers where Orca prints support interface under this part (supports on, Top Z distance 0). 1.2 mm is three lines. 0 = with the filament of the part</span></div>
<h4>Brim around the anchors</h4>
<div class="row"><label for="brim_width">Brim width</label>
  <span><input type="number" id="brim_width" min="0" max="30" step="0.5"><span class="unit">mm</span></span>
  <span class="hint">brim around each anchor base on the first layer, fused to it; it keeps a line's width or more off the part. 0 = no brim</span></div>
<div class="bar">
  <span id="note" class="hint" role="status"></span>
  <button id="restore">Restore defaults</button>
  <button id="save" class="main" disabled>Save</button>
</div>
<script>
  var DEF = __DEFAULTS__;
  var $ = function (id) { return document.getElementById(id); };
  var saved = {};
  var KEYS = Object.keys(DEF).filter(function (k) { return k !== "weld_mid" && k !== "weld_edges"; }).concat("dashes_on");    // one list for the two
  function read() {
    var c = { enabled: $("enabled").checked, build_plate_only: $("build_plate_only").checked, merge_supports: $("merge_supports").checked,
              intermediate: $("intermediate").checked, weld_mid: $("dashes_on").value !== "none", weld_edges: $("dashes_on").value === "all", weld_feet: $("weld_feet").checked, weld_one_line: $("weld_one_line").checked };
    ["min_shrink", "spacing", "weld_gap", "weld_dash", "weld_width", "weld_interface", "brim_width"].forEach(function (k) {
      var v = parseFloat($(k).value);
      c[k] = isFinite(v) && (v >= +($(k).dataset.least || 0) || (v === -1 && $(k).min === "-1")) ? v : DEF[k];
    });
    return c;
  }
  // A decimal comma: WebKit drops it from a number field, and 0,35 became 35.
  function comma(e, t) {
    if (e.target.type !== "number" || t.indexOf(",") < 0) return;
    e.preventDefault();
    document.execCommand("insertText", false, t.trim().replace(",", "."));
  }
  document.addEventListener("keydown", function (e) { if (!e.metaKey && !e.ctrlKey) comma(e, e.key); });
  document.addEventListener("paste", function (e) { comma(e, e.clipboardData.getData("text/plain")); });
  // Save is off for a reason, and the page says which.
  var justSaved = false;
  function fault() {
    var text = "";
    document.querySelectorAll("input[type=number]").forEach(function (e) {
      var v = e.validity, own = e.min === "-1" && e.value > -1 && e.value < +(e.dataset.least || 0);
      var bad = !e.disabled && (v.badInput || v.rangeUnderflow || v.rangeOverflow || own || e.value === "");
      e.classList.toggle("bad", bad);
      if (bad && !text) text = document.querySelector("label[for=" + (e.id === "speed_max" ? "speed_min" : e.id) + "]").textContent + ": " +
        (e.min === "-1" ? "-1, or " + (e.dataset.least || 0) : e.min) + " to " + e.max;
    });
    return text;
  }
  function note(ro, dirty) {
    var f = ro ? "" : fault(), n = document.getElementById("note");
    if (dirty) justSaved = false;
    n.className = f ? "hint bad" : "hint";
    n.textContent = ro ? "These settings are read-only" : f || (dirty ? "Not saved yet" : justSaved ? "Saved" : "Nothing changed");
    document.getElementById("save").disabled = ro || !!f || !dirty;
  }
  function dirty() { return JSON.stringify(read()) !== JSON.stringify(saved); }
  function refresh() {
    var ctx = window.orca.getContext() || {};
    var ro = ctx.readOnly === true;
    KEYS.forEach(function (k) { $(k).disabled = ro; });
    $("merge_supports").disabled = $("min_shrink").disabled = ro || !$("enabled").checked;
    $("build_plate_only").disabled = ro || !$("enabled").checked;
    $("intermediate").disabled = ro || !$("enabled").checked;
    $("spacing").disabled = ro || !$("enabled").checked || !$("intermediate").checked;
    var c = read(), dashes = c.intermediate && c.weld_mid || c.weld_edges || c.weld_feet && !c.build_plate_only;
    $("weld_gap").disabled = ro || !c.enabled || !dashes;
    $("weld_dash").disabled = ro || !c.enabled || !dashes || c.weld_gap === 0;
    $("dashes_on").disabled = ro || !$("enabled").checked;
    $("weld_feet").disabled = ro || !$("enabled").checked || $("build_plate_only").checked;
    $("weld_one_line").disabled = ro || !$("enabled").checked;
    $("weld_width").disabled = ro || !$("enabled").checked || $("weld_one_line").checked;
    $("weld_interface").disabled = ro || !$("enabled").checked;
    $("brim_width").disabled = ro || !$("enabled").checked;
    note(ro, dirty());
    $("restore").disabled = ro || (ctx.scope === "preset" && !ctx.hasPresetOverride);
  }
  function show(cfg) {
    var c = Object.assign({}, DEF, cfg || {});
    $("enabled").checked = c.enabled !== false;
    $("build_plate_only").checked = c.build_plate_only === true || (cfg || {}).on_part === false;        // 0.5.4 and older: on_part
    $("merge_supports").checked = c.merge_supports !== false && (cfg || {}).replace_supports !== false;        // 0.5.4 and older: replace_supports
    $("intermediate").checked = c.intermediate !== false;
    $("dashes_on").value = c.weld_edges === true ? "all" : c.weld_mid !== false ? "mid" : "none";
    $("weld_feet").checked = c.weld_feet !== false;
    $("weld_one_line").checked = c.weld_one_line === true;
    $("min_shrink").value = c.min_shrink;
    $("spacing").value = c.spacing > 0 ? c.spacing : -1;                       // 0.5.4 and older: 0 = by filament
    $("weld_gap").value = c.weld_gap;
    $("weld_dash").value = c.weld_dash;
    $("weld_width").value = c.weld_width;
    $("weld_interface").value = c.weld_interface;
    $("brim_width").value = c.brim_width;
    saved = read();
    refresh();
  }
  KEYS.forEach(function (k) {
    $(k).addEventListener("input", refresh);
    $(k).addEventListener("change", refresh);
  });
  $("save").addEventListener("click", function () { var c = read(); justSaved = true; window.orca.saveConfig(c); });
  $("restore").addEventListener("click", function () { window.orca.restoreDefaults(); });
  // Orca lets no link out of this page, so the name of a setting opens its picture right here.
  var GUIDE = "github.com/akaspin/orca-curl-anchors", PICS = "https://raw.githubusercontent.com/akaspin/orca-curl-anchors/main/docs/img/settings/";
  document.querySelectorAll(".row label:not([data-plain])").forEach(function (name) {
    var slug = name.textContent.toLowerCase().replace(/ /g, "-");
    name.className = "more"; name.tabIndex = 0; name.title = "Show what it does";
    name.setAttribute("role", "button"); name.setAttribute("aria-expanded", "false");
    function toggle(e) {
      e.preventDefault();                                        // a click on a name must not switch its tick
      var was = document.querySelector(".look"), open = name.classList.contains("open");
      if (was) was.remove();
      document.querySelectorAll("label.open").forEach(function (n) { n.classList.remove("open"); n.setAttribute("aria-expanded", "false"); });
      if (open) return;
      name.classList.add("open"); name.setAttribute("aria-expanded", "true");
      var box = document.createElement("div"), img = new Image(), text = document.createElement("div");
      box.className = "look"; text.className = "hint"; img.alt = name.textContent;
      text.textContent = "All the settings with pictures: " + GUIDE + "#" + slug;
      img.onerror = function () { img.remove(); text.textContent = "The picture did not load, is there a network? It is at " + GUIDE + "#" + slug; };
      img.src = PICS + slug + ".png";
      box.append(img, text); name.parentNode.after(box);
    }
    name.addEventListener("click", toggle);
    name.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") toggle(e); });
  });
  window.orca.onConfig(show);
</script>
"""

_PANEL_HTML = """
<style>
  body { font: 13px var(--orca-font, -apple-system, sans-serif); color: var(--orca-fg, #222);
         background: var(--orca-bg, #fff); margin: 0; padding: 8px 12px; }
  .top { display: flex; justify-content: space-between; gap: 12px; }
  .text { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pct { color: var(--orca-muted, #888); }
  .bar { height: 6px; margin-top: 7px; border-radius: 3px; background: var(--orca-border, #ddd); overflow: hidden; }
  .fill { height: 100%; width: 0; background: var(--orca-accent, #009688); transition: width .2s; }
  .done .fill { background: var(--orca-muted, #888); }
</style>
<div id="box"><div class="top"><span class="text" id="text">Curl Anchors</span><span class="pct" id="pct"></span></div>
<div class="bar"><div class="fill" id="fill"></div></div></div>
<script>
  var timer = null, asked = 0;
  function show(s) {
    if (!s) return;
    if (s.ask && s.ask !== asked) { asked = s.ask; window.orca.postMessage({ask: s.ask}); }
    document.getElementById("text").textContent = s.text || "";
    document.getElementById("pct").textContent = s.done ? "" : Math.round(100 * (s.p || 0)) + " %";
    document.getElementById("fill").style.width = (100 * (s.p || 0)) + "%";
    document.getElementById("box").className = s.done ? "done" : "";
    if (timer) { clearTimeout(timer); timer = null; }
    if (s.done) timer = setTimeout(function () { window.orca.postMessage({hide: s.run}); }, s.hold_ms || 8000);
  }
  window.orca.onMessage(show);
  window.orca.postMessage({want: "state"});
</script>
"""


class _Panel:
    """A small panel under the 3D view while Curl Anchors works: stage and share done, then the
    result for a few seconds. Only the non-blocking calls (create_dock_panel, post, show, hide) are
    made from the slicing steps: a blocking one there can deadlock Orca (the window may be waiting
    for the slicing thread)."""

    def __init__(self):
        self.h = None
        self.state = {"p": 0.0, "text": "", "done": True, "run": 0}
        self.sent = None
        self.job = None                     # what on_ui waits for: [number, function, "asked" | "runs" | "done", result]
        self.jobs = 0

    def _ui(self):
        return getattr(getattr(orca, "host", None), "ui", None)

    def _on_message(self, data):            # the UI thread
        if not isinstance(data, dict) or self.h is None:
            return
        job = self.job
        if "ask" in data:
            if job is not None and data["ask"] == job[0] and job[2] == "asked":
                job[2] = "runs"
                try:
                    job[3] = job[1]()
                except Exception:
                    traceback.print_exc()
                job[2] = "done"
            return
        if data.get("want"):
            self.h.post(self.state)
        elif "hide" in data and data["hide"] == self.state["run"] and self.state["done"]:
            self.h.hide()

    def _on_close(self):
        self.h = None

    def start(self):
        self.state = {"p": 0.0, "text": "Curl Anchors: starting", "done": False, "run": self.state["run"] + 1}
        self.sent = None
        ui = self._ui()
        if ui is None:
            return
        try:
            if self.h is not None and self.h.is_open():
                self.h.show()
                self.h.post(self.state)
            else:
                self.h = ui.create_dock_panel(_PANEL_HTML, title="Curl Anchors", width=420, height=70,
                                              on_message=self._on_message, on_close=self._on_close, dock="bottom")
        except Exception:
            self.h = None

    def progress(self, p, text):
        if self.state["done"]:
            self.start()
        self.state.update(p=max(0.0, min(1.0, p)), text="Curl Anchors: " + text)
        key = (int(self.state["p"] * 100), text)
        if self.h is not None and key != self.sent:
            self.sent = key
            try:
                self.h.post(self.state)
            except Exception:
                pass

    def on_ui(self, fn, cancelled=lambda: False, wait=20.0):
        """fn() on Orca's UI thread, asked for from the slicing one; its result, or None if the page did not answer
        in time. The way there: the page gets the number with the state and posts it back, and its messages are
        handled on the UI thread. That thread may be waiting for the slice to stop: hence cancelled()."""
        if self.h is None:
            return None
        self.jobs += 1
        job = self.job = [self.jobs, fn, "asked", None]
        self.state["ask"] = job[0]
        try:
            t = time.monotonic()
            self.h.post(self.state)
            while job[2] != "done":
                if cancelled():
                    raise _Cancelled
                if job[2] == "asked" and time.monotonic() - t > wait:
                    return None
                time.sleep(0.02)
            return job[3]
        except _Cancelled:
            raise
        except Exception:
            return None
        finally:
            self.job = None
            self.state.pop("ask", None)

    def finish(self, text):
        self.state.update(p=1.0, text="Curl Anchors: " + text, done=True)
        if self.h is not None:
            try:
                self.h.post(self.state)
            except Exception:
                pass


_PANEL = _Panel()

_CACHE = {}          # geometry hash -> (part, body, lines) in the object frame (bed z=0)


def _cfg(self):
    try:
        c = json.loads(self.get_config() or "{}")
    except (TypeError, ValueError):
        c = {}
    c = c if isinstance(c, dict) else {}
    if c.get("on_part") is False:                    # saved by 0.5.4 and older
        c.setdefault("build_plate_only", True)
    if c.get("replace_supports") is False:
        c.setdefault("merge_supports", False)
    return {**_DEFAULTS, **c}


# 10 mm holds ABS (printed). The other plastics by the slicer's own measure of warping: the length at which a
# part of them curls as much as one of ABS, 100 mm (OrcaSlicer MaterialType.cpp, thermal length: PLA 200,
# PC 40, TPU 1000). Its table gives 200 to plastics it has no figure for: those keep 10 mm.
SPACING_MIN = 5.0
# %, the low end of what is given for moulded parts (fictiv.com, typical shrinkage values); not known: as ABS
SHRINKS = {"ABS": 0.7, "ASA": 0.6, "PC": 0.6, "PA": 1.0, "PA-CF": 0.4, "PET-CF": 0.4, "PETG": 0.4, "PLA": 0.3, "TPU": 0.5,
           "PP": 1.0, "PE": 1.5, "POM": 1.8, "PPA": 1.5, "PPS": 0.6, "PEEK": 1.2, "PEKK": 1.2}
SPACING = {"PLA": 20.0, "PLA-CF": 20.0, "PLA-AERO": 20.0, "PC": 5.0, "PC-PBT": 5.0, "PC-ABS": 8.0, "PC-CF": 8.0,
           "TPU": 100.0, "TPU-AMS": 100.0, "FLEX": 100.0, "TPS": 100.0}


def _per_filament(ctx, key):
    """[value] of a filament setting, one per filament of the project; [] if Orca does not give it."""
    try:
        v = ctx.config_value(key)
    except Exception:
        return []
    return [] if v is None else [t.strip().strip('"') for t in re.split("[;,]", str(v))]


def _wall_filaments(obj):
    """1-based filaments of the object's outer walls on its first layer; empty if not known."""
    out = set()
    try:
        for r in list(obj.layers())[0].regions():
            v = r.config_value("outer_wall_filament_id")
            out.add(int(float(v if v is not None else r.config_value("wall_filament"))))
    except Exception:
        return set()
    return out


SOFTENS = 85.0         # deg C
# The softening temperature of some presets is made up (ABS 75, PCTG 185), and what crystallises as it cools (nylon, PP,
# PE, PPS) pulls whatever it is: for these the kind of plastic decides.
WARP = {"ABS", "ASA", "PC", "PA", "PAHT", "PP", "PE", "POM", "PPA", "PPS", "PET", "PEEK", "PEKK", "PEI"}
CALM = {"PLA", "PETG", "PCTG", "PHA", "TPU"}


def _kind(name):
    """The plastic of a filament type: PA6-CF -> PA."""
    return (re.match(r"[A-Z]+", name.strip().upper()) or [""])[0]


def _warps(ctx, obj, cfg):
    """(does it need anchors, filament type) for the object's filaments. The shrinkage in the filament preset
    decides (100 % less filament_shrink). Nearly every stock preset leaves it at 100 %, ABS too: there the softening
    temperature does, for what builds the stress is the cooling from there down to the bed (ABS, ASA, PC and most
    nylons 90 and up; PLA, PETG, TPU 76 and less), save for the plastics of WARP and CALM."""
    try:
        least = float(cfg.get("min_shrink", _DEFAULTS["min_shrink"]))
    except (TypeError, ValueError):
        least = _DEFAULTS["min_shrink"]
    types = _per_filament(ctx, "filament_type")
    if least <= 0:
        return True, ""
    shrink, soft = _per_filament(ctx, "filament_shrink"), _per_filament(ctx, "temperature_vitrification")
    n = max(len(shrink), len(soft))
    if not n:
        return True, ""

    def one(i):
        try:
            s = 100.0 - float(shrink[i].rstrip("%"))
        except (IndexError, ValueError):
            s = 0.0
        if abs(s) > 1e-6:
            return s >= least - 1e-6
        kind = _kind(types[i]) if i < len(types) else ""
        if kind in WARP or kind in CALM:
            return kind in WARP
        try:
            return float(soft[i]) >= SOFTENS
        except (IndexError, ValueError):
            return True
    used = [i - 1 for i in sorted(_wall_filaments(obj)) if 0 < i <= n] or list(range(n))
    return any(one(i) for i in used), "+".join(dict.fromkeys(types[i].upper() for i in used if i < len(types)))


def _weld(cfg):
    """(factor on the gaps, factor on the welds) of the dashed weld, None = welded all along."""
    def one(k):
        try:
            v = float(cfg.get(k, _DEFAULTS[k]))
        except (TypeError, ValueError):
            v = _DEFAULTS[k]
        return 1.0 if v < 0 else v
    gap = one("weld_gap")
    return (gap, one("weld_dash") or 1.0) if gap > 0 and (cfg["weld_mid"] or cfg["weld_edges"] or cfg["weld_feet"]) else None


def _shrinks(ctx, obj):
    """%, how much the object's filaments shrink: the preset's setting, or the usual figure where it is left at 100 %."""
    types, shrink = _per_filament(ctx, "filament_type"), _per_filament(ctx, "filament_shrink")

    def one(i):
        try:
            s = 100.0 - float(shrink[i].rstrip("%"))
        except (IndexError, ValueError):
            s = 0.0
        if s > 0.05:
            return s
        name = types[i].strip().upper() if i < len(types) else ""
        # fibres take half of it and more (PEEK 1.2 %, with glass 0.4)
        return SHRINKS.get(name) or SHRINKS.get(_kind(name), 0.7) * (0.5 if re.search(r"-?[CG]F\d*$", name) else 1.0)
    n = max(len(types), len(shrink))
    used = [i - 1 for i in _wall_filaments(obj) if 0 < i <= n] or list(range(n))
    return min(max(map(one, used), default=0.7), 2.0)


def _spacing(ctx, obj, cfg):
    """(mm, the filaments it was taken for): the setting, or the smallest one of the object's filaments."""
    try:
        v = float(cfg.get("spacing") or 0)
    except (TypeError, ValueError):
        v = 0.0
    if v > 0:
        return max(SPACING_MIN / 2, v), ""
    types = [t.upper() for t in _per_filament(ctx, "filament_type")]
    if not types:
        return 10.0, ""
    types = [types[i - 1] for i in _wall_filaments(obj) if 0 < i <= len(types)] or types    # not known: all of them
    v, t = min((SPACING.get(t, 10.0), t) for t in types)
    return v, t


def _object_mesh(obj):
    """Model parts of a PrintObject through its trafo (object -> print), as one trimesh; how far it was
    lifted to z = 0 is in mesh.metadata["dz"]."""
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
    dz = -mesh.bounds[0][2]
    mesh.apply_translation([0, 0, dz])
    mesh.metadata["dz"] = dz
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
                scale=sc.tolist(), M=M)


def _geo_key(mesh):
    import numpy as np
    h = hashlib.sha1(np.round(mesh.vertices, 4).tobytes())
    h.update(np.asarray(mesh.faces).tobytes())
    return h.hexdigest()


def _summary(st, anchors):
    """'12 anchors on 3 objects: 3.4 m, 1.2 g' or why there are none."""
    if not st.get("blocks"):
        return "no edges to anchor" if not anchors else "no anchor fitted on this plate"
    n, k = st["instances"], st.get("anchors") or anchors
    obj = f" on {n} objects" if n > 1 else ""
    out = f" ({st['left_out']} left out: no room)" if st.get("left_out") else ""
    swap = ", in place of supports" if st.get("instead", 0) > 1 else ""
    return f"{k} anchor{'s' if k != 1 else ''}{obj}{out}: {st['length'] / 1000:.1f} m, {st['grams']:.1f} g{swap}"


def _flag(obj, key):
    try:
        return str(obj.config_value(key)).strip().lower() in ("1", "true")
    except Exception:
        return False


def _has_supports(obj):
    try:
        v = obj.config_value("enable_support")
    except Exception:
        return True
    return str(v).strip().lower() not in ("0", "false")


def _reserve(it, obj):
    """lslices (what the support step reads) = the object + its anchors, on each layer also what an anchor
    covers above it: no support grows under an anchor. The anchors' brim is not in it: a support that may not
    stand on it starts a layer gap above, on nothing; the brim fills what the supports leave free. The region
    slices stay as they were. Returns the number of layers changed."""
    import numpy as np
    import gcode_anchors as G
    from anchor_trees import outline, beyond
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    k = orca.slicing.unscale(1000000) / 1e6
    layers = list(obj.layers())
    secs = G.sections(it["body"], [L.slice_z for L in layers])
    seen = unary_union([outline(it["part"])] + [q for q, _ in beyond(it["lines"], it["bodies"], it.get("past"))])      # where an anchor is printed
    ring = lambda r: np.round(np.asarray(r.coords)[:-1, :2] / k).astype(np.int64)
    above, n = None, 0
    for L, s in zip(reversed(layers), reversed(secs)):
        if s is not None:
            s = s.intersection(seen)
            above = s if above is None else unary_union([above, s])
        if above is None or not L.regions():
            continue
        own = [Polygon(np.array(e.contour.as_array(), float) * k,
                       [np.array(h.as_array(), float) * k for h in e.holes]).buffer(0) for e in L.lslices()]
        above = above.difference(unary_union(own))      # what stands on the part does not cover what is below it
        if above.is_empty:
            above = None
            continue
        r0 = L.regions()[0]
        keep = []
        for q in r0.slices.surfaces:
            c = orca.host.Surface(q.surface_type, q.expolygon)
            c.thickness, c.bridge_angle, c.extra_perimeters = q.thickness, q.bridge_angle, q.extra_perimeters
            keep.append(c)
        r0.slices.set([orca.host.ExPolygon(ring(p.exterior), [ring(h) for h in p.interiors])
                       for p in G.polys(unary_union(own + [above])) if p.area > .01], orca.host.SurfaceType.stInternal)
        L.make_slices()
        r0.slices.set(keep)
        n += 1
    return n


def _painted(obj):
    try:
        return [bool(v.is_model_part() and v.is_fdm_support_painted()) for v in obj.model_object().volumes()]
    except Exception:
        return []


def _copy_project(path):
    """On the UI thread: a copy of the project -> (path, ids of its objects in order)."""
    orca.host.plater().export_3mf_copy(path)
    return path, [o.id() for o in orca.host.model().objects()]


class CurlAnchors(orca.slicing.SlicingPipelineCapabilityBase):
    def __init__(self):
        super().__init__()
        self._objects = {}       # PrintObject id -> dict(part, body, lines, ref, index, name, edges)
        self._last = None
        self._held = set()       # PrintObject ids whose layer outlines hold the anchors right now
        self._paint = None       # model object id -> support paint of its parts, from one copy of the project per slice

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
            if ctx.step == orca.slicing.Step.posSupportMaterial and ctx.object is not None:
                return self._after_supports(ctx, cfg)
            if not cfg["enabled"]:
                return orca.ExecutionResult.skipped("Curl Anchors: disabled")
            with _no_foreign_files():
                if ctx.step == orca.slicing.Step.posSlice and ctx.object is not None:
                    return self._on_slice(ctx, cfg)
                if ctx.step == orca.slicing.Step.posIroning and ctx.object is not None:
                    return self._before_supports(ctx, cfg)
                if ctx.step == orca.slicing.Step.psGCodePostProcess and ctx.gcode_path:
                    return self._on_gcode(ctx, cfg)
            return orca.ExecutionResult.success()
        except _Cancelled:
            _PANEL.finish("slicing cancelled")
            return orca.ExecutionResult.skipped("Curl Anchors: cancelled")
        except Exception:
            # fatal: a recoverable failure is only logged, and a G-code without the anchors the
            # user expects must not pass silently
            tb = traceback.format_exc()
            print("Curl Anchors failed:\n" + tb, file=sys.stderr, flush=True)   # Orca's message cuts it
            _PANEL.finish("failed, see the slicing error")
            return orca.ExecutionResult.failure(orca.PluginResult.FatalError, "Curl Anchors failed:\n" + tb)

    def _on_slice(self, ctx, cfg):
        import numpy as np
        obj = ctx.object
        pr = getattr(ctx, "print", None)
        ids = [o.id() for o in pr.objects()] if pr is not None else []
        if ids:                                  # objects gone from the print
            self._objects = {k: v for k, v in self._objects.items() if k in ids}
        index = ids.index(obj.id()) if obj.id() in ids else None
        where = f"object {index + 1} of {len(ids)}: " if index is not None and len(ids) > 1 else ""
        lo, hi = (index / len(ids), (index + 1) / len(ids)) if index is not None and ids else (0.0, 1.0)
        cancelled = getattr(ctx, "cancelled", lambda: False)

        def note(p, text):
            if cancelled():
                raise _Cancelled
            _PANEL.progress(0.9 * (lo + (hi - lo) * p), where + text)

        note(0.0, "reading the part")
        mesh = _object_mesh(obj)
        if mesh is None:
            return orca.ExecutionResult.skipped("Curl Anchors: no model part")
        ref = _align_to_slices(obj, mesh)
        if ref is None:
            return orca.ExecutionResult.skipped("Curl Anchors: no slices to align to")
        try:
            name = obj.model_object().name
        except Exception:
            name = None
        T = np.asarray(obj.trafo(), float)
        L = np.eye(4); L[2, 3] = mesh.metadata["dz"]
        it = self._objects[obj.id()] = dict(part=mesh, ref=ref, index=index, name=name, frame=ref.pop("M") @ L @ T,
                                            key=None, body=None, lines=[], bodies=None, anchors=0, too_many=0)
        t = time.time()
        it["zones"] = self._zones(obj, it, note, cancelled)
        it["fresh"] = True
        text = self._choose(ctx, it, cfg, note)
        note(1.0, f"{it['anchors']} anchors")
        return orca.ExecutionResult.success(f"Curl Anchors: object {obj.id()}: {text}, {time.time() - t:.1f} s")

    def _zones(self, obj, it, note, cancelled):
        """(forbidden, asked for): the support blockers and enforcers of the object, parts and paint."""
        import numpy as np
        import trimesh
        import zones as Z
        solid, paint = {Z.BLOCK: [], Z.ENFORCE: []}, {Z.BLOCK: [], Z.ENFORCE: []}
        try:
            mo = obj.model_object()
            vols = list(mo.volumes())
        except Exception:
            return Z.Zone(), Z.Zone()
        for v in vols:
            kind = next((k for k, f in ((Z.BLOCK, "is_support_blocker"), (Z.ENFORCE, "is_support_enforcer"))
                         if getattr(v, f, lambda: False)()), None)
            if kind is None:
                continue
            m = v.mesh()
            m = trimesh.Trimesh(np.asarray(m.vertices(), float), np.asarray(m.triangles(), np.int64), process=True)
            m.apply_transform(it["frame"] @ np.asarray(v.matrix(), float))
            solid[kind].append(m)
        marks = _painted(obj)
        it["unread"] = False
        if any(marks):
            note(0.0, "reading the support painting")
            parts = self._read_paint(cancelled).get(mo.id())
            if parts is None or len(parts) != len(vols):
                it["unread"] = True
            else:
                for v, p, on in zip(vols, parts, marks):
                    M = it["frame"] @ np.asarray(v.matrix(), float)
                    for kind in paint if on else ():
                        if kind in p:
                            paint[kind].append(p[kind] @ M[:3, :3].T + M[:3, 3])
        return tuple(Z.Zone(solid[k], np.concatenate(paint[k]) if paint[k] else None) for k in (Z.BLOCK, Z.ENFORCE))

    def _read_paint(self, cancelled):
        """{model object id: [{state: facets} per part]}, read once per slice; {} if it could not be had."""
        import zones as Z
        if self._paint is None:
            path = os.path.join(str(orca.host.plugin.storage()), "paint.3mf")     # told only to a step, not to the page
            got = _PANEL.on_ui(lambda: _copy_project(path), cancelled)
            self._paint = {}
            if got is not None:
                path, ids = got
                try:
                    parts = Z.read_paint(path)
                finally:
                    os.remove(path)
                if len(parts) == len(ids):
                    self._paint = dict(zip(ids, parts))
        return self._paint

    def _choose(self, ctx, it, cfg, note):
        """The anchors of one object by its filament and zones -> what was done, for the log. The search is cached by
        geometry, every anchor by its line; nothing is built in what the blockers forbid."""
        import anchor_trees
        import trimesh
        obj = ctx.object
        no, ask = it["zones"]
        supports = _has_supports(obj)
        warps, plastic = _warps(ctx, obj, cfg)
        gap, _ = _spacing(ctx, obj, cfg)
        stand = not cfg["build_plate_only"] and not (supports and _flag(obj, "support_on_build_plate_only"))
        swap = bool(cfg["merge_supports"]) and supports and bool(ask)
        mids = bool(cfg["intermediate"])
        key = (warps, gap, stand, mids, swap, no.key(), ask.key())
        if it["key"] == key:
            return "nothing changed"
        it.update(key=key, body=None, lines=[], bodies=None, anchors=0, too_many=0, why="", instead=None,
                  spacing=gap, shrink=_shrinks(ctx, obj), no=no or None)
        if not warps and not ask:
            it["why"] = f"{plastic or 'this filament'} hardly shrinks"
            return it["why"]

        def search(keep=None, tag="", close=()):
            k = f"{_geo_key(it['part'])}-{gap:g}-{stand:d}-{mids:d}-{tag}-{ask.key() if ask else ''}"
            k += "-close " + hashlib.sha1(b"|".join(sorted(close))).hexdigest() if close else ""
            if k not in _CACHE:
                made = _CACHE.setdefault(f"{_geo_key(it['part'])}-{gap:g}-{stand:d}-{mids:d}-made", {})
                with contextlib.redirect_stdout(io.StringIO()):         # the fit prints per point
                    _CACHE[k] = anchor_trees.build_object(it["part"], {**anchor_trees.P, "spacing": gap, "on_part": stand, "between": mids},
                                                          log=lambda *_: None, progress=None if close else note, keep=keep, made=made,
                                                          asked=ask.has if ask else None, no=no or None, close=close)
            return _CACHE[k]
        how = dict(tag=f"no {no.key()}" if no else "") if warps else dict(keep=ask.has, tag=f"{ask.key()} no {no.key()}")
        body, lines, info = search(**how)
        if info.get("too_many") and warps and ask:           # a lattice: only what was asked for
            how = dict(keep=ask.has, tag=f"{ask.key()} no {no.key()}"); body, lines, info = search(**how)
        bodies = info.get("bodies")
        if no and body is None and info.get("held") and not info.get("too_many"):
            it["why"] = "blocked by the support blockers"
        elif body is None and warps and info.get("small") and not lines:
            it["why"] = f"only shelves narrower than {anchor_trees.P['shelf']:g} mm"
        elif body is None and ask and not warps:
            it["why"] = "no edge that curls in the support enforcers"
        if swap and body is not None:
            it["instead"] = dict(lines=[q for q in lines if not warps or ask.has(q)], zone=ask, reach=min(gap, 10.0))

        def closer(close):
            b, _, i = search(**how, close=close)
            return b, i.get("bodies"), i.get("past")
        it.update(closer=closer, body=body, lines=lines, bodies=bodies, mid=info.get("mid", ()), feet=info.get("feet"), past=info.get("past"), anchors=len(lines), too_many=info.get("too_many", 0))
        return (f"seams {info['seams']}, intermediate {info['lines']}, lowest lines {info.get('keels', 0)}, "
                f"lower than 1 mm {info.get('low', 0)}, on small shelves {info.get('small', 0)}, over the part {info.get('closed', 0)}, standing on the part {info.get('stood', 0)}, tall and slim with no room for fins {info.get('limp', 0)}, "
                f"blocked {info.get('held', 0) if no else 0}, {'all edges' if warps else 'enforced only'}, {'in place of supports, ' if it['instead'] else ''}spacing {gap:g} mm{f' ({plastic})' if plastic else ''}, grid {info['grid']} mm")

    def _again(self, ctx, cfg, zones):
        """The filament or the zones may have changed after posSlice: choose anew. True if the anchors changed."""
        obj = ctx.object
        it = self._objects.get(obj.id())
        if not it or "frame" not in it or not cfg["enabled"]:
            return False
        cancelled = getattr(ctx, "cancelled", lambda: False)

        def note(p, text):
            if cancelled():
                raise _Cancelled
            _PANEL.progress(0.9 * p, text)
        if zones:
            it["zones"] = self._zones(obj, it, note, cancelled)
        old = it["key"]
        self._choose(ctx, it, cfg, note)
        return it["key"] != old

    def _before_supports(self, ctx, cfg):
        """Walls and infill are done, supports are next: show them the anchors as part of the object, so
        that Orca builds the supports around the anchors."""
        obj = ctx.object
        it = self._objects.get(obj.id())
        if it and not it.get("fresh"):
            with _no_foreign_files():
                self._again(ctx, cfg, zones=True)
            it["fresh"] = True
        if not it or it["body"] is None or not _has_supports(obj):
            return orca.ExecutionResult.success()
        self._held.add(obj.id())
        n = _reserve(it, obj)
        return orca.ExecutionResult.success(f"Curl Anchors: supports keep clear of the anchors on {n} layers")

    def _after_supports(self, ctx, cfg):
        """The outlines go back: brim and G-code read them too. A change of blockers, enforcers or paint redoes only
        this step, so they are read again unless posSlice has just done it."""
        obj = ctx.object
        held = obj.id() in self._held
        if held:
            for layer in obj.layers():
                layer.make_slices()
            self._held.discard(obj.id())
        it = self._objects.get(obj.id())
        if it:
            changed = False
            if not it.pop("fresh", False):
                with _no_foreign_files():
                    changed = self._again(ctx, cfg, zones=True)
            it["clear"] = held and not changed       # False: the supports do not know these anchors
        return orca.ExecutionResult.success("Curl Anchors: layer outlines put back" if held else "")

    def _on_gcode(self, ctx, cfg):
        import gcode_anchors as G
        with open(ctx.gcode_path, "r", encoding="utf-8", errors="surrogateescape", newline="") as f:
            text = f.read()
        if "; ANCHOR_START" in text:             # the hook fires again on export
            return orca.ExecutionResult.skipped("Curl Anchors: already applied")
        items = list(self._objects.values())
        anchors = sum(o["anchors"] for o in items if o["body"] is not None)
        if not any(o["body"] is not None for o in items):
            lat = max((o.get("too_many", 0) for o in items), default=0)
            why = list(dict.fromkeys(o["why"] for o in items if o.get("why")))
            self._last = (f"no anchors: {lat} overhang edges, a lattice or a texture" if lat else
                          "no anchors: " + ", ".join(why) if why else "no edges to anchor") + self._warn()
            _PANEL.finish(self._last)
            return orca.ExecutionResult.success("Curl Anchors: nothing to anchor")
        if _RAFT.search(text):               # the anchors stand on the bed, a raft is in their way
            self._last = None
            _PANEL.finish("stopped: the print has a raft")
            return orca.ExecutionResult.failure(orca.PluginResult.FatalError, _RAFT_ERROR)
        if _BELT.search(text):               # its layers are tilted: nothing stands on the bed
            self._last = None
            _PANEL.finish("stopped: belt printers are not supported")
            return orca.ExecutionResult.failure(orca.PluginResult.FatalError, "Curl Anchors: belt printers are not supported. Remove Curl Anchors from the process.")
        cancelled = getattr(ctx, "cancelled", lambda: False)

        def note(p, text):
            if cancelled():
                raise _Cancelled
            _PANEL.progress(0.9 + 0.1 * p, text)

        note(0.0, "writing the anchors")
        msg = []
        out, st = G.anchor_gcode(text.splitlines(), items, log=msg.append,
                                 brim=(cfg["brim_width"], 0.0), progress=note,
                                 dash=_weld(cfg), dash_mids=bool(cfg["weld_mid"]), dash_edges=bool(cfg["weld_edges"]), dash_feet=bool(cfg["weld_feet"]), one_line=bool(cfg["weld_one_line"]), width=cfg["weld_width"],
                                 interface=cfg["weld_interface"])
        if st.get("blocks"):
            with open(ctx.gcode_path, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
                f.write("\n".join(out) + "\n")
        self._last = _summary(st, anchors)
        if st.get("cut", 0) > 1 and any(o.get("clear") is False for o in items):
            self._last += "; supports were changed on their own and are cut around the anchors"
        self._last += self._warn()
        _PANEL.finish(self._last)
        return orca.ExecutionResult.success("Curl Anchors: " + "; ".join(msg))

    def _warn(self):
        return "; the support painting could not be read and was left out" if any(o.get("unread") for o in self._objects.values()) else ""

    def on_lifecycle_event(self, event, context):
        # SlicingJobComplete comes on the UI thread: a notification is safe there (not from the step)
        events = getattr(orca, "LifecycleEvent", None)
        if events is not None and event == getattr(events, "SliceStarted", None):      # on the slicing thread, before its steps
            self._paint = None
            for o in self._objects.values():
                o.pop("fresh", None)
            return
        if event != getattr(events, "SlicingJobComplete", None):
            return
        line, self._last = self._last, None
        ui = getattr(getattr(orca, "host", None), "ui", None)
        if line and ui is not None and hasattr(ui, "NotificationLevel"):
            try:
                ui.push_notification(ui.NotificationLevel.RegularNotificationLevel, "Curl Anchors: " + line)
            except Exception:
                pass


class _Cancelled(Exception):
    pass


_BELT = re.compile(r"^; belt_printer = 1", re.M)
_RAFT = re.compile(r"^; raft_layers = [1-9]", re.M)
_RAFT_ERROR = ("Curl Anchors: this print has a raft, and anchors have to stand on the bed. "
               "Turn the raft off, or remove Curl Anchors from the process.")


@orca.plugin
class CurlAnchorsPackage(orca.base):
    def register_capabilities(self):
        orca.register_capability(CurlAnchors)
