# Curl Anchors

An OrcaSlicer plugin against corner and edge curl on materials that shrink (ABS, ASA, PC, nylon).

Shrinkage lifts the edges that hang over the bed. The plugin finds those edges where the slicer's
own support detection sees overhangs; a smooth round underside, such as a lying cylinder, gets them
along its lowest line, and a wide flat one with rounded rims, such as a tray on a stem, around the flat. A nearly flat
underside that rises from the bed (5 to 30 degrees) gets ties across the slope as well as along its far edge. Under each one it prints a thin drop-shaped tie: the tip
on the part's edge, the bulb on the bed, with a brim around the bulb. An edge with the part itself below,
such as a shelf over a shelf, gets a tie that stands on the part. The ties go straight into
the G-code as their own line type, `Anchor`, so the model and the 3MF stay untouched.

![Anchors in the preview](docs/img/anchors-preview.png)

While it works, a small panel under the 3D view shows the step and the progress; at the end it
shows the result (how many anchors, their length and weight) and hides itself, and a
notification repeats it.

![Progress and result](docs/img/anchors-progress.png)

## Requirements

OrcaSlicer 2.5 or newer (tested on 2.5.3, 2.5.4 and 2.5.5). OrcaSlicer installs the plugin's Python
packages (numpy, scipy, shapely, trimesh, networkx, manifold3d, rtree) itself when it loads the
plugin the first time; that needs the internet once and takes about half a minute, and a slice
started before it is done goes without the anchors.

Belt printers are not supported: slicing stops with a message.

## Install

From Orca Cloud: subscribe to [Curl Anchors](https://cloud.orcaslicer.com/app/plugins/plugin-hub/3c436c9d-0af8-4eb7-a019-3a1c0c295f2b), sign in to OrcaSlicer with the
same account, File -> Plugins -> activate Curl Anchors, then step 3 below.

From a file:

1. Download `curl_anchors.whl` from the
   [latest release](https://github.com/akaspin/orca-curl-anchors/releases/latest).
2. In OrcaSlicer: **File -> Plugins -> Install local plugin**, pick `curl_anchors.whl`.
3. Process settings, **Others** tab, **Slicing Pipeline Plugin -> Add plugin -> Curl Anchors**.

Slice: the panel under the 3D view shows the progress and the result. To turn the plugin off,
remove it from the process again, or untick Anchors in its settings.

Building from the source: `python3 build.py` (the wheel goes to `dist/`), `python3 build.py --install`
puts it straight into OrcaSlicer's plugin folder (close OrcaSlicer first).

## Settings

File -> Plugins -> Curl Anchors -> Config, or Configure in the process's Plugin Configuration section:

![Settings](docs/img/anchors-settings.png)

| Setting | Default | Meaning |
|---|---|---|
| Anchors | on | write the anchors |
| Least shrinkage | 0.4 % | a filament that shrinks less gets no anchors by itself, see [Which parts get anchors](#which-parts-get-anchors); 0 = any filament |
| Replace supports | on | with supports on: where an enforcer or enforcer painting gets anchors, no supports are printed; off = both |
| Anchor spacing | 0 (by filament) | an anchor at least this often between the ends of an edge: 5 mm for PC, 8 for PC-ABS and PC-CF, 20 for PLA, 100 for TPU, 10 for all others (ABS, ASA, PETG, nylon); the least is 2.5 mm |
| Stand on the part | on | an edge with the part itself below gets an anchor from there; off = anchors only on the bed |
| Anchor brim width | 5 mm | brim around each anchor base on the first layer; 0 = no brim |
| Anchor brim gap | 0.1 mm | gap between that brim and the anchor and the part, and between an anchor and the part's own brim |

The part's own brim is OrcaSlicer's usual setting; where an anchor stands in it (or in a skirt), the brim is cut out around the anchor. The anchors print at 40 mm/s, 30 on the first
layer; their retraction, z-hop, travel speed and accelerations come from the printer and process profiles.

## Which parts get anchors

Only parts of a filament that shrinks. The plugin looks at the shrinkage in the filament preset (Filament settings,
Shrinkage XY): 99.3 % for ABS means it shrinks by 0.7 %, and that is over the least shrinkage of 0.4 %. Most stock presets
leave it at 100 %, ABS included; then the softening temperature of the preset decides, 85 °C and up gets anchors
(ABS, ASA, PC, most nylons do; PLA, PETG and TPU do not). Parts of different filaments on one plate are judged each by its own.

For one part or one place use OrcaSlicer's own support tools; they work with supports switched off too:

- **Support blocker** (right-click the part, Add support blocker) or **blocker painting**: no anchors there; they are not calculated either, so blockers
  also save time on a part with many edges.
- **Support enforcer** or **enforcer painting**: anchors there on any filament, PLA too, wherever the plugin finds an
  edge that curls, on small shelves as well. OrcaSlicer may warn that enforcers are used while supports are off: that is fine here.

An anchor belongs to the place when at least half of its edge line does.

## How it works

Three steps of the slicing pipeline:

1. After slicing (`posSlice`), per object: the mesh goes through the slicer's overhang
   detection layer by layer, the curling edges are turned into seams with intermediate lines
   between them, and the anchor shape is built and checked against the object's slices. An edge
   1 mm high or lower gets no anchor; an overhang that sticks out less than 1.5 mm (the lip of a groove, a thread, a marking)
   gets none either unless an enforcer asks for it; an object with over 1000 edges left is taken for a lattice or a texture
   and gets none. This takes seconds to a few minutes per object and is cached by geometry.
2. With supports on, right before they are built (`posIroning`): the places of the anchors are added to
   the layer outlines the supports are built from, and taken out again after them (`posSupportMaterial`).
3. After the G-code is written (`psGCodePostProcess`), the anchors go in layer by layer: one
   loop or one stroke per layer, and the brim on the first layer. Each copy of each object gets
   its anchors right where the printer starts that object on the layer, so they print with the
   object's own nozzle and filament (an ABS part next to a TPU one gets ABS anchors), and
   skipping the object on the printer skips its anchors too. An anchor block has its own travel
   and retraction and leaves the printer where it found it.

An anchor meets the edge with its tip only and does not reach past the part's outline from
above. A part that rests on or in another part is carried by it: parts of one object are
checked together, and an anchor that would run into another object on the plate is left out.
Where the tip is welded to the edge it leaves a small scar on the part.

An anchor that stands on the part is thin at both ends and wider in the middle: it is stiff, and it breaks
off at the ends. Its foot is two lines wide and needs a surface no steeper than 45 degrees, so it leaves
a scar there too. There are none in holes, windows and slots, where two opposite walls are closer than
40 mm: such a ceiling is carried at both ends, and nothing could be broken out of there. With supports on and
OrcaSlicer's "On build plate only" ticked, the anchors stand on the bed only as well.

On Bambu Lab printers OrcaSlicer runs the last step right after slicing on the file the preview
shows, so the anchors are in the preview. On other printers OrcaSlicer runs it when the G-code is
exported: the file has the anchors, the preview does not show them. Both G-code dialects
OrcaSlicer writes are supported.

OrcaSlicer keeps the print time and filament it estimated before the plugin, so they leave the
anchors out; the panel and the notification give the anchors' share.

The plugin runs in the OrcaSlicer window only; the command-line slicer does not call plugins.

## Works with

[Even Speed](https://github.com/akaspin/orca-even-speed): list Curl Anchors first, Even Speed
second, so that the speed analysis sees the anchors.
[Even Time](https://github.com/akaspin/orca-even-time) comes last.

## Supports

Anchors work together with supports, normal or tree, any style, with or without interface layers. Before
OrcaSlicer builds the supports, the plugin shows it the places of the anchors as if they were part of the object, so
the supports go around them. The anchors themselves are written into the finished G-code, after the supports, and a
support line that still touches an anchor is cut there. On the first layer the supports stand on the bed and
the anchors' brim fills what they leave free. The supports or their interface may be of
another filament: the anchors keep the filament of the part's walls.

An anchor has no interface layers and no gap, neither at the top nor at the bottom. A support carries from below and
has to come off clean, so it may stand a little apart; an anchor pulls the edge down and holds only where it is
fused to it, in the same plastic.

Where a support enforcer or enforcer painting gets anchors, they come in place of the supports: an anchor often does the job
better. Supports are taken out of the G-code there up to 10 mm from an anchor. What also carries an unmarked overhang
stays, a common trunk for one. Untick Replace supports to have both.

The supports go around the anchors only when the object is sliced from scratch. If supports are switched on, painted or changed after slicing,
OrcaSlicer redoes only the supports and builds them straight through the anchors. The plugin then only cuts them out of
the G-code around the anchors, so stubs of thin supports may be left, and says so in the notification. To avoid
that, load the project again and slice.

A raft does not work: anchors have to stand on the bed. The slice stops with an error.

## Tests

    python3 -m pytest tests

## License

MIT, see [LICENSE](LICENSE).
