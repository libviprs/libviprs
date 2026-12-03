# xclip

Written by ../generate.py (ezdxf, fixed metadata). Do not edit by hand: rerun the generator.

| File | What it holds |
|---|---|
| xclip-frame-001.dxf | XCLIPFRAME 1: the boundary is drawn |
| xclip-frame-plot-off-001.dxf | XCLIPFRAME 2: the boundary is shown on screen and not plotted |
| xclip-inverted-001.dxf | inverted clip: the SPATIAL_FILTER holds the outer box and the hole (the compare path) and its extension dictionary holds the ACAD_XREC_ROUNDTRIP xrecord with the original boundary. AutoCAD will not open ezdxf's inverted clips, so this is the layout, not a file AutoCAD wrote |
| xclip-polygon-001.dxf | polygonal clip |
| xclip-rectangle-001.dxf | two-corner rectangular clip on an ordinary block (not an xref), XCLIPFRAME 0 |

Reference: None. AutoCAD plots are the oracle.

Licence: the generator, these files and the tiny PNG and PDF inputs are ours, under the repository licence. ezdxf is MIT. No Autodesk font or drawing is included.
