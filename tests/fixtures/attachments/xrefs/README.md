# xrefs

Written by ../generate.py (ezdxf, fixed metadata). Do not edit by hand: rerun the generator.

| File | What it holds |
|---|---|
| xref-absolute-path-001.dxf | attach, stored as a Windows absolute path: found by its tail |
| xref-attach-001.dxf | attach, stored as the bare file name |
| xref-child-001.dxf | the drawing the host drawings attach (line); not a host itself |
| xref-child-002.dxf | the drawing the host drawings attach (circle); not a host itself |
| xref-child-003.dxf | the drawing the host drawings attach (overlay-of-2); not a host itself |
| xref-missing-001.dxf | attach whose file is not in the directory: a note with the stored path |
| xref-overlay-001.dxf | overlay at the first level: drawn |
| xref-overlay-nested-001.dxf | attach of a drawing that itself overlays child 2: the nested overlay is skipped |
| xref-unloaded-001.dxf | attach with the resolved bit (32) off: read as unloaded, skipped even though the file is there. DWG's own unloaded flag is only reachable in-test |

Reference: None: LibreCAD doesn't load xrefs. AutoCAD plots are the oracle.

Licence: the generator, these files and the tiny PNG and PDF inputs are ours, under the repository licence. ezdxf is MIT. No Autodesk font or drawing is included.
