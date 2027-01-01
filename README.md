# Curl Anchors

An OrcaSlicer plugin against corner and edge curl on materials that shrink (ABS, ASA, PC, nylon).

Shrinkage lifts the edges that hang over the bed. The plugin finds those edges where the slicer's
own support detection sees overhangs; a smooth round underside, such as a lying cylinder, gets them
along its lowest line, and a wide flat one with rounded rims, such as a tray on a stem, around the flat. A shelf, level
or sloped either way, a bridge and a plate leaning over the bed get ties along the edges and whole ties between them, from
the root to the free edge: they hold the surface against sagging as well as against lifting. On a cone, a ball or a
corner, where the ties would spread apart, there are more of them higher up. Under each one it prints a thin drop-shaped tie: the tip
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

The names in the settings window open the same pictures.

| Setting | Default | What it is |
|---|---|---|
| [Anchors](#anchors) | on | write the anchors |
| [Least shrinkage](#least-shrinkage) | 0.4 % | filaments that shrink less get no anchors |
| [Intermediate anchors](#intermediate-anchors) | on | anchors also between the edges and corners |
| [Intermediate spacing](#intermediate-spacing) | -1 | how often those stand |
| [Merge with supports](#merge-with-supports) | on | what happens where supports and anchors meet |
| [On build plate only](#on-build-plate-only) | off | whether an anchor may stand on the part |
| [Dashes on](#dashes-on) | Intermediate anchors | which anchors touch the part in dashes |
| [Dashes on anchor feet](#dashes-on-anchor-feet) | off | dashes where an anchor stands on the part |
| [Dash gaps](#dash-gaps) | -1 | the gaps between the dashes |
| [Dash length](#dash-length) | -1 | the dashes themselves |
| [Tip width](#tip-width) | -1 | how wide an anchor touches the part |
| [One-line tip](#one-line-tip) | off | a single line at the part instead of two; harder to break off in our trial |
| [Interface tip width](#interface-tip-width) | 0 mm | the tip in the support interface filament |
| [Brim width](#brim-width) | 5 mm | brim around the base of an anchor |

### Anchors

Write the anchors.

A slope of 45 degrees.

![Anchors](docs/img/settings/anchors.png)

### Least shrinkage

A filament that shrinks less gets no anchors by itself, see [Which parts get anchors](#which-parts-get-anchors); 0 = any filament.

### Intermediate anchors

Anchors also between those at the edges and corners, so that a wide surface is held all over; off = only at the edges and corners. A surface with no edge at all, such as the underside of a lying cylinder, keeps its anchors: nothing else holds it.

The anchors at the two ends stay.

![Intermediate anchors](docs/img/settings/intermediate-anchors.png)

### Intermediate spacing

An anchor at least this often between those at the edges and corners. -1 = by filament: 5 mm for PC, 8 for PC-ABS and PC-CF, 20 for PLA, 100 for TPU, 10 for all others (ABS, ASA, PETG, nylon); the least is 2.5 mm.

![Intermediate spacing](docs/img/settings/intermediate-spacing.png)

### Merge with supports

With supports on, where an enforcer or enforcer painting gets anchors: on = the anchors hold the part there and the supports everywhere else; off = both are printed there.

Two shelves with supports on, in green; the near one is marked with a support enforcer.

![Merge with supports](docs/img/settings/merge-with-supports.png)

### On build plate only

As of the supports: on = anchors stand on the build plate only; off = where the part itself is below an edge, the anchor stands on it.

![On build plate only](docs/img/settings/on-build-plate-only.png)

### Dashes on

These anchors touch the part in dashes and break off easier, the others all along: None, Intermediate anchors or All anchors. The ones at edges and corners, sharp or rounded, are pulled the hardest and hold less with dashes. See [How firmly an anchor holds](#how-firmly-an-anchor-holds).

The anchors from the side of the part, which is hidden; what touches the part is pink. The right-hand one stands at the corner.

![Dashes on](docs/img/settings/dashes-on.png)

### Dashes on anchor feet

For an anchor that stands on the part, not on the plate: on = its foot is in dashes too, so it breaks off at both ends.

The same anchors from below, without the part under them.

![Dashes on anchor feet](docs/img/settings/dashes-on-anchor-feet.png)

### Dash gaps

The gaps between the dashes. -1 = worked out by the plugin; any other number multiplies what it works out, 0.5 = half as long; 0 = no gaps anywhere.

Every picture has the dashes closer together towards the top, where the edge pulls the hardest.

![Dash gaps](docs/img/settings/dash-gaps.png)

### Dash length

The dashes themselves, worked out too; any other number multiplies them.

![Dash length](docs/img/settings/dash-length.png)

### Tip width

Under steep edges: how wide the tip of an anchor is where it touches the part, in mm. -1 = one line of the slicer, 0.42 mm with a 0.4 mm nozzle; wider holds more and leaves more of a scar. Never less than one line or more than two.

One layer from above: the walls of the part on the left, an anchor on the right.

![Tip width](docs/img/settings/tip-width.png)

### One-line tip

Under steep edges: off = the tip of an anchor is two lines, there and back; on = a single line, shorter. In our trial print the single line was harder to break off than the two, so leave it off.

One layer from above.

![One-line tip](docs/img/settings/one-line-tip.png)

### Interface tip width

The tip is printed with the support interface filament and is this wide; 0 = with the filament of the part.

The anchors without the part, by filament: blue is the support interface filament.

![Interface tip width](docs/img/settings/interface-tip-width.png)

### Brim width

Brim around each anchor base on the first layer, fused to it; 0 = no brim. To the part it always keeps a line's width or more; the part's own brim is cut 0.1 mm off the anchor.

![Brim width](docs/img/settings/brim-width.png)

### Settings of older versions

Settings saved by 0.5.4 and older keep their meaning: Stand on the part off is now On build plate only on, and an anchor spacing of 0 is -1.

Under a surface flatter than 30 degrees to the bed the ties are never more than 5 mm apart: between them the plastic has to
bridge. Such a surface gets no ties across it where no place is farther than 5 mm from a wall that carries it: a slot, the
seat of a bolt head, a narrow ledge. Nor does the ceiling of a blind pocket.

The part's own brim is OrcaSlicer's usual setting; where an anchor stands in it (or in a skirt), the brim is cut out around the anchor. The anchors print at 40 mm/s, 30 on the first
layer; their retraction, z-hop, travel speed and accelerations come from the printer and process profiles.

## Which parts get anchors

Only parts of a filament that shrinks. The plugin looks at the shrinkage in the filament preset (Filament settings,
Shrinkage XY): 99.3 % for ABS means it shrinks by 0.7 %, and that is over the least shrinkage of 0.4 %. Most stock presets
leave it at 100 %, ABS included; then the kind of plastic decides: ABS, ASA, PC, nylon, PP, PE, POM, PPA, PPS, PET, PEEK, PEKK and PEI get
anchors, PLA, PETG, PCTG, PHA and TPU do not. Any other plastic goes by the softening temperature of the preset, 85 °C and up gets anchors. Parts of different filaments on one plate are judged each by its own.

For one part or one place use OrcaSlicer's own support tools; they work with supports switched off too:

- **Support blocker** (right-click the part, Add support blocker) or **blocker painting**: nothing of an anchor there, neither its
  weld nor its body nor its brim. An edge that a blocker only grazes keeps its whole anchor, with a notch at the blocker. One that runs into a
  blocker keeps the anchor on its longest free stretch, if that is 5 mm or more.
  What hangs inside a blocker asks for no anchor beside it either.
- **Support enforcer** or **enforcer painting**: anchors there on any filament, PLA too, wherever the plugin finds an
  edge that curls, on small shelves as well. OrcaSlicer may warn that enforcers are used while supports are off: that is fine here.

An edge is asked for when at least half of it lies in the enforcer.

On a face steeper than 55° there are no ties across it. The edge between two such faces that both widen upwards still curls: it
gets an anchor when it starts within 3 mm of the bed, is 5 mm long or more and rises at 70° or less.
A straight edge that rises at less than 45° and is 5 mm long or more gets one wherever it starts.

## How firmly an anchor holds

An anchor is welded to the part along its line, in the part's own plastic, by a thin tip. It goes straight down in the shade of the
part, at 60° or more to the faces beside it where there is room for that. Where there is not, it leans out from under the part, a few millimetres at the
most and never flatter than 30° to a face: a sheet of plastic that lies along a face bakes onto it and does not come off. A bent anchor is the last
resort. An edge with no room for any of these gets no anchor, and the message after slicing counts it.

Under a steep edge the anchor is a loop that runs out into a tip a quarter of a millimetre long, square to the face of the part. The tip is two lines that run out into a sharp point at the part: the nozzle starts at the far side of the loop, goes to the part and comes back, so the plastic flows already where it has to weld, and the weld is still only one line wide. With **Tip width** above that the two lines stay apart at the part. The sizes are for a 0.4 mm nozzle and grow with the line width. With **One-line tip** on it is a single line, 0.15 mm long, and the nozzle starts at the part: on a trial plate in ABS it was harder to break off than the two lines.

Where edges run together in a sharp corner, as at the tip of a prow, only the one between the others is held up to the tip. The anchors of the others end 4 mm short of it:
close together they grow into one lump and bake onto the tip. Edges that meet at more than 55° and the lines under a shelf are not touched.

On the bed the anchor and its brim keep at least a line's width away from the part, while the brim itself is fused to the anchor.

By default the weld of the intermediate anchors, those between the edges, comes in dashes and breaks off easier. Those at the edges and corners are welded whole. **Dashes on** sets which come in dashes. The plugin works the dashes out for every place of every line:

- They are counted in layers: one layer welded, then one or two left out. Where the shrinkage pulls harder two or three layers in a row are
  welded for one left out, never more. Only a line that lies in one layer, such as the edge of a level shelf, is cut along the layer: 2 mm welded, up to
  3 mm left out.
- The pull is strongest at the free end of a line and fades towards its root, where the part or the bed holds the edge anyway. So the dashes
  are dense at the free end and thin out to the root. A line with two free ends is dense at both. The pull grows with the thickness of the part above, with the distance
  to the next anchor and with the shrinkage of the filament (its preset, or the usual figure where that is left at 100 %). A free end is always welded for 2 to 3 mm.
- Anchors at the edges and corners of the part, sharp or rounded, take about twice the pull. That is why they are welded whole, and closer than the others with dashes on them too.
- An anchor that stands on the part has a second weld, at its foot, whole or, with **Dashes on anchor feet** on, in dashes of the same kind. It gets no brim: the part under it is its brim.
- In a layer by layer shrinkage model such a weld covers 50 to 85 % of a line, and the edge lifts as much as with a whole weld (to 0.002 mm).
  The ends of a line carry the most, as much as those of a whole weld; between them the dashes carry up to 20 MPa instead of 12.

**Dash gaps** and **Dash length** are factors on what was worked out, the same for all kinds: 0.5 for the gaps holds more, 2 breaks off easier, 0 welds the whole line.

**Interface tip width**: the weld is printed with the filament set as Support interface filament, in the same tool change OrcaSlicer
  makes for it, so no change is added. It needs supports switched on for the part and Top Z distance 0, and works on the layers where OrcaSlicer
  prints support interface under this part; on the others the weld stays in the part's plastic. Such a weld holds less, so it is wider
  (1.2 mm is three lines) and has no gaps. The same goes for the foot of an anchor on the part.

Where anchors run into each other their walls meet in an arc and not in a corner, as in tree supports, so the nozzle keeps its speed there.
Each anchor under a wide surface goes down to the bed as a wall of its own.

Neither the dashes nor the interface weld has been compared on printed parts yet: start with a test piece.

## Tall anchors

A tall slim anchor gives when the nozzle pushes on the edge it holds. The plugin works out how far, as for a post one line thick in the wall,
and where it is more than 1 mm per newton it adds fins: upright walls that widen towards the bed and touch neither the part nor the space
outside its outline. A 90 mm anchor that gave 145 mm per newton gives 4 with them. Where there is no room for fins the anchor stays as it is,
and the message counts it as "tall and slim with no room for fins": look at those before a long print.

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
another filament: the anchors keep the filament of the part's walls, unless the interface weld is on.

An anchor has no interface layers and no gap, neither at the top nor at the bottom. A support carries from below and
has to come off clean, so it may stand a little apart; an anchor pulls the edge down and holds only where it is
fused to it. The exception is the interface weld, see [How firmly an anchor holds](#how-firmly-an-anchor-holds).

Where a support enforcer or enforcer painting gets anchors, they come in place of the supports: an anchor often does the job
better. Supports are taken out of the G-code there up to 10 mm from an anchor. What also carries an unmarked overhang
stays, a common trunk for one. Untick Merge with supports to have both.

The supports go around the anchors only when the object is sliced from scratch. If supports are switched on, painted or changed after slicing,
OrcaSlicer redoes only the supports and builds them straight through the anchors. The plugin then only cuts them out of
the G-code around the anchors, so stubs of thin supports may be left, and says so in the notification. To avoid
that, load the project again and slice.

A raft does not work: anchors have to stand on the bed. The slice stops with an error.

## Tests

    python3 -m pytest tests

## License

MIT, see [LICENSE](LICENSE).
