# layers

Written by ../generate.py (ezdxf, fixed metadata). Do not edit by hand: rerun the generator.

| File | What it holds |
|---|---|
| layer-frozen-001.dxf | line on a frozen layer |
| layer-noplot-001.dxf | line on a layer with the plot flag 0 |
| layer-off-001.dxf | line on an off layer (color < 0). LibreCAD draws it, AutoCAD doesn't |

Reference: LibreCAD 2.2.0.2 (librecad-reference.sh): frozen and no-plot layers draw the frame only (802 ink px at 800 wide), the off layer draws the line too (1810). Valid for frozen and no-plot, wrong for off (AutoCAD doesn't plot it).

Licence: the generator, these files and the tiny PNG and PDF inputs are ours, under the repository licence. ezdxf is MIT. No Autodesk font or drawing is included.
