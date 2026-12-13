# Curl Anchors

An OrcaSlicer plugin against corner and edge curl on materials that shrink (ABS, ASA, PC, nylon).

Shrinkage lifts the edges that hang over the bed. The plugin finds those edges where the slicer's
own support detection sees overhangs. Under each one it prints a thin drop-shaped tie: the tip
on the part's edge, the bulb on the bed, with a brim around the bulb. The ties go straight into
the G-code as their own line type, `Anchor`, so the model and the 3MF stay untouched.

![Anchors in the preview](docs/img/anchors-preview.png)

## Requirements

- OrcaSlicer 2.5 with plugin support (tested on 2.5.3).
- Python dependencies (numpy, scipy, shapely, trimesh, networkx, manifold3d, rtree) are
  installed by OrcaSlicer when it loads the plugin.

## Install

Build the wheel and put it into OrcaSlicer's plugin folder:

    python3 build.py --install

Restart OrcaSlicer. Or build it with `python3 build.py` and install `dist/*.whl` through
Plugins -> Install plugin.

## Use

In the process settings, Others tab, add **Curl Anchors** to `slicing_pipeline_plugin`. Slice as
usual: the anchors show in the preview as the `Anchor` line type.

The plugin runs in the OrcaSlicer window only; the command-line slicer does not call plugins.
If the plugin fails to load, OrcaSlicer slices without it and says so only in its log.

## Settings

Plugins -> curl_anchors -> Config, or Configure in the process's Plugin Configuration section:

![Settings](docs/img/anchors-settings.png)

| Setting | Default | Meaning |
|---|---|---|
| Anchors | on | write the anchors |
| Anchor brim width | 5 mm | brim around each anchor base on the first layer; 0 = no brim |
| Anchor brim gap | 0.1 mm | gap between that brim and the anchor and the part |

The part's own brim is OrcaSlicer's usual setting and works as before.

## How it works

Two steps of the slicing pipeline:

1. After slicing (`posSlice`), per object: the mesh goes through the slicer's overhang
   detection layer by layer, the curling edges are turned into seams with intermediate lines
   between them, and the anchor shape is built and checked against the object's slices. This
   takes seconds and is cached by geometry.
2. After the G-code is written (`psGCodePostProcess`), the anchors go in layer by layer: one
   loop or one stroke per layer, with their own travel and retraction, and the brim on the
   first layer. On Bambu printers OrcaSlicer re-reads the edited file, so the preview shows it.

An anchor meets the edge with its tip only and does not reach past the part's outline from
above.

## Works with

[Even Speed](https://github.com/akaspin/orca-even-speed): list Curl Anchors first, Even Speed
second, so that the speed analysis sees the anchors.

## License

MIT, see [LICENSE](LICENSE).
