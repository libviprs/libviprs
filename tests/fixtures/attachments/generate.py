#!/usr/bin/env python3
"""Attachment fixtures for EPIC D (libviprs#1745).

    python3 -I generate.py [OUTDIR]        (default: the directory this script is in)

Writes tests/fixtures/attachments/<family>/<family>-<case>-NNN.dxf with ezdxf (pinned in
check-reproducible.sh), the tiny PNG and PDF inputs some cases name, a README per family and
MANIFEST.sha256. Fixed metadata and no clock, so a rerun writes the same bytes. Everything here is
ours: no Autodesk font or drawing is read or copied.
"""
import hashlib
import os
import struct
import sys
import zlib

# ezdxf walks sets while it writes, so the object order follows the hash seed: pin it, whatever
# the caller passed (-I ignores PYTHONHASHSEED, so this re-runs the script with it set).
if os.environ.get("PYTHONHASHSEED") != "0":
    env = dict(os.environ, PYTHONHASHSEED="0")
    os.execve(sys.executable, [sys.executable] + sys.argv, env)

import ezdxf
from ezdxf.lldxf import const
from ezdxf.xclip import XClip

ezdxf.options.write_fixed_meta_data_for_testing = True

OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
FRAME = [(0, 0), (100, 0), (100, 100), (0, 100)]
README = {}  # family -> list of (file, text)


def path(family, name):
    d = os.path.join(OUT, family)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def new():
    doc = ezdxf.new("R2018", setup=False)
    doc.header["$TDCREATE"] = 2461000.0
    doc.header["$TDUCREATE"] = 2461000.0
    doc.header["$TDUPDATE"] = 2461000.0
    doc.header["$TDUUPDATE"] = 2461000.0
    doc.header["$TDINDWG"] = 0.0
    doc.header["$FINGERPRINTGUID"] = "{00000000-0000-0000-0000-000000001745}"
    doc.header["$VERSIONGUID"] = "{00000000-0000-0000-0000-000000001745}"
    doc.header["$INSUNITS"] = 4
    return doc


def frame(doc):
    doc.modelspace().add_lwpolyline(FRAME, close=True)


def save(doc, family, name, note):
    doc.saveas(path(family, name))
    README.setdefault(family, []).append((name, note))


def png(width=16, height=8):
    rows = b""
    for y in range(height):
        rows += b"\x00" + b"".join(bytes((x * 255 // (width - 1), y * 255 // (height - 1), 128)) for x in range(width))

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")


def pdf():
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << >> >>",
    ]
    stream = b"10 10 80 80 re S 10 10 m 90 90 l S"
    objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = b"%PDF-1.4\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


def write_bytes(family, name, data, note):
    with open(path(family, name), "wb") as f:
        f.write(data)
    README.setdefault(family, []).append((name, note))


# ---- xrefs -------------------------------------------------------------------------------------
def child(n, kind):
    doc = new()
    msp = doc.modelspace()
    if kind == "line":
        msp.add_line((10, 10), (60, 60))
    elif kind == "circle":
        msp.add_circle((50, 50), 20)
    else:  # a drawing that overlays child 2
        msp.add_line((20, 80), (80, 80))
        b = doc.add_xref_def("xref-child-002.dxf", "CHILD2", flags=const.BLK_XREF | const.BLK_EXTERNAL | const.BLK_XREF_OVERLAY | const.BLK_RESOLVED if hasattr(const, "BLK_RESOLVED") else 4 | 8 | 16 | 32)
        msp.add_blockref("CHILD2", (0, 0))
    save(doc, "xrefs", "xref-child-%03d.dxf" % n, "the drawing the host drawings attach (%s); not a host itself" % kind)


def host(name, stored, flags, note, ins=(0, 0)):
    doc = new()
    frame(doc)
    doc.add_xref_def(stored, "CHILD", flags=flags)
    doc.modelspace().add_blockref("CHILD", ins)
    save(doc, "xrefs", name, note)


ATTACH = 4 | 16 | 32
child(1, "line")
child(2, "circle")
child(3, "overlay-of-2")
host("xref-attach-001.dxf", "xref-child-001.dxf", ATTACH, "attach, stored as the bare file name")
host("xref-absolute-path-001.dxf", "C:\\Projects\\X\\xrefs\\xref-child-001.dxf", ATTACH, "attach, stored as a Windows absolute path: found by its tail")
host("xref-overlay-001.dxf", "xref-child-001.dxf", 8 | 16 | 32, "overlay at the first level: drawn")
host("xref-overlay-nested-001.dxf", "xref-child-003.dxf", ATTACH, "attach of a drawing that itself overlays child 2: the nested overlay is skipped")
host("xref-unloaded-001.dxf", "xref-child-001.dxf", 4 | 16, "attach with the resolved bit (32) off: read as unloaded, skipped even though the file is there. DWG's own unloaded flag is only reachable in-test")
host("xref-missing-001.dxf", "no-such-drawing.dxf", ATTACH, "attach whose file is not in the directory: a note with the stored path")

# ---- xclip -------------------------------------------------------------------------------------
def clip_doc(name, verts, inverted=False, frame_var=0, note=""):
    doc = new()
    frame(doc)
    blk = doc.blocks.new("CLIPPED")
    blk.add_line((0, 50), (100, 50))
    blk.add_line((50, 0), (50, 100))
    blk.add_circle((50, 50), 30)
    ins = doc.modelspace().add_blockref("CLIPPED", (0, 0))
    xc = XClip(ins)
    xc.set_block_clipping_path(verts)
    if inverted:
        xc.invert_clipping_path(ignore_acad_compatibility=True)
    if frame_var is not None:
        doc.header["$XCLIPFRAME"] = frame_var
    save(doc, "xclip", name, note)


clip_doc("xclip-rectangle-001.dxf", [(20, 20), (80, 80)], note="two-corner rectangular clip on an ordinary block (not an xref), XCLIPFRAME 0")
clip_doc("xclip-polygon-001.dxf", [(20, 20), (80, 30), (60, 85), (25, 70)], note="polygonal clip")
clip_doc("xclip-inverted-001.dxf", [(30, 30), (70, 70)], inverted=True, note="inverted clip: the SPATIAL_FILTER holds the outer box and the hole (the compare path) and its extension dictionary holds the ACAD_XREC_ROUNDTRIP xrecord with the original boundary. AutoCAD will not open ezdxf's inverted clips, so this is the layout, not a file AutoCAD wrote")
clip_doc("xclip-frame-001.dxf", [(20, 20), (80, 80)], frame_var=1, note="XCLIPFRAME 1: the boundary is drawn")
clip_doc("xclip-frame-plot-off-001.dxf", [(20, 20), (80, 80)], frame_var=2, note="XCLIPFRAME 2: the boundary is shown on screen and not plotted")

# ---- images ------------------------------------------------------------------------------------
write_bytes("images", "logo-001.png", png(), "16 x 8 gradient the image drawings name")


def image_doc(name, stored, note, adjust=None, clip=None):
    doc = new()
    frame(doc)
    d = doc.add_image_def(stored, size_in_pixel=(16, 8))
    img = doc.modelspace().add_image(d, (10, 10), size_in_units=(80, 40))
    if adjust:
        img.dxf.brightness, img.dxf.contrast, img.dxf.fade = adjust
    if clip:
        img.set_boundary_path(clip)
    save(doc, "images", name, note)


image_doc("image-placed-001.dxf", "logo-001.png", "stored as the bare file name")
image_doc("image-dotdot-001.dxf", "..\\4-Drawings Template\\logo-001.png", "stored with a ..\\ climb, like the owner's logo: found by the suffix walk")
image_doc("image-missing-001.dxf", "gone-001.png", "file not in the directory: image-not-placed")
image_doc("image-adjust-001.dxf", "logo-001.png", "brightness 20, contrast 70, fade 30", adjust=(20, 70, 30))

def frame_doc(name, mode, note):
    doc = new()
    frame(doc)
    d = doc.add_image_def("logo-001.png", size_in_pixel=(16, 8))
    doc.modelspace().add_image(d, (10, 10), size_in_units=(80, 40))
    doc.set_raster_variables(frame=min(mode, 1), quality=1, units="m")
    save(doc, "images", name, note)
    if mode == 2:  # ezdxf's helper only takes a bool and writes 1: patch the one value the object holds
        p = path("images", name)
        text = open(p, newline="").read()
        old = "AcDbRasterVariables\n 90\n0\n 70\n1\n"
        assert text.count(old) == 1
        with open(p, "w", newline="") as f:
            f.write(text.replace(old, old[:-2] + "2\n"))


frame_doc("image-frame-0-001.dxf", 0, "IMAGEFRAME 0 (RASTERVARIABLES frame 0): no frame")
frame_doc("image-frame-1-001.dxf", 1, "IMAGEFRAME 1: the frame is drawn and plotted")
frame_doc("image-frame-2-001.dxf", 2, "IMAGEFRAME 2: shown on screen, not plotted")
image_doc("image-clipped-001.dxf", "logo-001.png", "polygonal clip boundary on the image", clip=[(20, 15), (70, 15), (80, 45), (20, 45), (20, 15)])

# ---- underlays ---------------------------------------------------------------------------------
write_bytes("underlays", "underlay-page-001.pdf", pdf(), "one page, 100 x 100 pt, a box and a diagonal")


def underlay_doc(name, fmt, stored, note, clip=None):
    doc = new()
    frame(doc)
    d = doc.add_underlay_def(stored, fmt=fmt, name="1" if fmt == "pdf" else "")
    u = doc.modelspace().add_underlay(d, (0, 0), scale=(1, 1, 1))
    if clip:
        u.set_boundary_path(clip)
    save(doc, "underlays", name, note)


underlay_doc("underlay-pdf-001.dxf", "pdf", "underlay-page-001.pdf", "PDF underlay, page 1")
underlay_doc("underlay-pdf-clip-001.dxf", "pdf", "underlay-page-001.pdf", "PDF underlay with a rectangular clip", clip=[(20, 20), (80, 80)])

def pdf_content():
    """A 100 x 100 pt page: a red box, a blue filled square, text, a 2 x 2 image and a green line in an optional content layer."""
    stream = (
        b"1 0 0 RG 10 10 80 80 re S\n"
        b"0 0 1 rg 20 20 20 20 re f\n"
        b"BT /F1 12 Tf 50 60 Td (Plan) Tj ET\n"
        b"q 20 0 0 20 60 20 cm /Im1 Do Q\n"
        b"/OC /Lyr BDC 0 0.6 0 RG 10 95 m 90 95 l S EMC\n"
    )
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R /OCProperties << /OCGs [6 0 R] /D << /ON [6 0 R] /Order [6 0 R] >> >> >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 7 0 R >> /Properties << /Lyr 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /OCG /Name (Notes) >>",
        b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>\nstream\n" + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]) + b"\nendstream",
    ]
    out = b"%PDF-1.5\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


write_bytes("underlays", "underlay-page-002.pdf", pdf_content(), "one page, 100 x 100 pt: red box, blue filled square, text, a 2 x 2 image, a green line in the optional content layer Notes")


def pdf_fills():
    """A 100 x 100 pt page of fills (#1806): a brown square with a hole (even-odd), a green circle of four Beziers, a yellow rectangle filled and stroked blue, an axial shading pattern fill, a 2 x 2 image turned a quarter, and text turned a quarter."""
    stream = (
        b"0.8 0.4 0 rg 5 5 40 40 re 15 15 20 20 re f*\n"
        b"0.2 0.6 0.2 rg 90 25 m 90 33.28 83.28 40 75 40 c 66.72 40 60 33.28 60 25 c 60 16.72 66.72 10 75 10 c 83.28 10 90 16.72 90 25 c f\n"
        b"1 0.8 0 rg 0 0 1 RG 55 55 35 30 re B\n"
        b"/Pattern cs /P1 scn 5 55 30 30 re f\n"
        b"q 0 15 -15 0 50 50 cm /Im1 Do Q\n"
        b"BT /F1 10 Tf 0 1 -1 0 98 5 Tm (Up) Tj ET\n"
    )
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> /Pattern << /P1 7 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>\nstream\n" + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]) + b"\nendstream",
        b"<< /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [5 0 35 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >> >>",
    ]
    out = b"%PDF-1.5\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


write_bytes("underlays", "underlay-page-003.pdf", pdf_fills(), "one page, 100 x 100 pt: an even-odd square with a hole, a Bezier circle, a rectangle filled and stroked, a shading pattern fill, a 2 x 2 image turned a quarter, text turned a quarter")


def pdf_clips():
    """A 100 x 100 pt page of clip paths (#1742): a rectangle clip over a red stroke, blue fills and a run of text that crosses its right edge, a triangle clip over a brown fill, an L shaped clip over two green strokes and two fills, a form whose box cuts a purple stroke and a grey fill, and a picture wholly outside its clip."""
    stream = (
        b"q 10 10 30 30 re W n\n"
        b"1 0 0 RG 0 20 m 100 20 l S\n"
        b"0 0 1 rg 25 25 30 30 re f 5 80 4 4 re f\n"
        b"0 0 0 rg BT /F1 6 Tf 20 12 Td (WWWWiiii) Tj ET\n"
        b"Q\n"
        b"q 60 10 m 90 10 l 75 40 l h W n 0.8 0.4 0 rg 55 5 40 20 re f Q\n"
        b"q 10 50 m 40 50 l 40 65 l 25 65 l 25 90 l 10 90 l h W n\n"
        b"0 0.6 0 RG 0 60 m 100 60 l S 0 80 m 100 80 l S\n"
        b"1 0 1 rg 12 52 8 8 re f 0 1 1 rg 30 70 8 8 re f\n"
        b"Q\n"
        b"/Fm1 Do\n"
        b"q 0 0 5 5 re W n 20 0 0 20 70 20 cm /Im1 Do Q\n"
    )
    form = b"0.5 0 0.5 RG 0 55 m 100 55 l S 0.4 0.4 0.4 rg 50 70 20 25 re f"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R /Fm1 7 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>\nstream\n" + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]) + b"\nendstream",
        b"<< /Type /XObject /Subtype /Form /BBox [60 50 90 80] /Length %d >>\nstream\n" % len(form) + form + b"\nendstream",
    ]
    out = b"%PDF-1.5\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


write_bytes("underlays", "underlay-page-004.pdf", pdf_clips(), "one page, 100 x 100 pt: rectangle, triangle and L shaped clip paths over strokes, fills and a run of text, a form with a box, a picture outside its clip")


def pdf_patterns():
    """A 100 x 100 pt page of pattern fills (#1742): an axial shading, a radial shading, a coloured tiling of red squares and an uncoloured tiling of diagonals painted teal."""
    stream = (
        b"/Pattern cs /Ax scn 5 55 40 40 re f\n"
        b"/Pattern cs /Ra scn 55 55 40 40 re f\n"
        b"/Pattern cs /Dots scn 5 5 40 40 re f\n"
        b"/Tint cs 0 0.6 0.6 /Hatch scn 55 5 40 40 re f\n"
    )
    dots = b"1 0 0 rg 2 2 4 4 re f\n"
    hatch = b"1 w 0 0 m 8 8 l S\n"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << /ColorSpace << /Tint [/Pattern /DeviceRGB] >> /Pattern << /Ax 5 0 R /Ra 6 0 R /Dots 7 0 R /Hatch 8 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /PatternType 2 /Shading << /ShadingType 2 /ColorSpace /DeviceRGB /Coords [5 0 45 0] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 0 0] /C1 [0 0 1] /N 1 >> >> >>",
        b"<< /PatternType 2 /Shading << /ShadingType 3 /ColorSpace /DeviceRGB /Coords [75 75 0 75 75 20] /Extend [false true] /Function << /FunctionType 2 /Domain [0 1] /C0 [1 1 0] /C1 [0 0.4 0] /N 1 >> >> >>",
        b"<< /Type /Pattern /PatternType 1 /PaintType 1 /TilingType 1 /BBox [0 0 10 10] /XStep 10 /YStep 10 /Resources << >> /Length %d >>\nstream\n" % len(dots) + dots + b"endstream",
        b"<< /Type /Pattern /PatternType 1 /PaintType 2 /TilingType 1 /BBox [0 0 8 8] /XStep 8 /YStep 8 /Resources << >> /Length %d >>\nstream\n" % len(hatch) + hatch + b"endstream",
    ]
    out = b"%PDF-1.5\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


write_bytes("underlays", "underlay-page-005.pdf", pdf_patterns(), "one page, 100 x 100 pt: an axial shading fill, a radial shading fill, a coloured tiling fill and an uncoloured tiling fill")


def pdf_order():
    """A 100 x 100 pt page whose paint order matters (#1742): two overlapping fills, a stroke over them, a picture, a white mask over both, text on the mask, a rectangle filled and stroked, a stroke after it and a fill over that."""
    stream = (
        b"0 0 1 rg 10 10 40 40 re f\n"
        b"0 1 0 rg 20 20 40 40 re f\n"
        b"1 0 0 RG 0 30 m 100 30 l S\n"
        b"q 20 0 0 20 30 20 cm /Im1 Do Q\n"
        b"1 1 1 rg 25 25 30 10 re f\n"
        b"BT /F1 8 Tf 0 0 0 rg 28 28 Td (Mask) Tj ET\n"
        b"1 0 1 rg 0.4 0 0 RG 60 60 30 30 re B\n"
        b"0 1 1 RG 0 75 m 100 75 l S\n"
        b"1 1 0 rg 80 70 15 10 re f\n"
    )
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> /XObject << /Im1 6 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8 /Length 12 >>\nstream\n" + bytes([255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]) + b"\nendstream",
    ]
    out = b"%PDF-1.5\n"
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


write_bytes("underlays", "underlay-page-006.pdf", pdf_order(), "one page, 100 x 100 pt: fills, strokes, a picture, a white mask and text over each other, for the paint order")


def underlay_attrs_doc(name, note, pdf="underlay-page-002.pdf", **attrs):
    doc = new()
    frame(doc)
    d = doc.add_underlay_def(pdf, fmt="pdf", name="1")
    u = doc.modelspace().add_underlay(d, (0, 0), scale=(1, 1, 1))
    for k, v in attrs.items():
        setattr(u.dxf, k, v)
    save(doc, "underlays", name, note)


underlay_attrs_doc("underlay-pdf-content-001.dxf", "page 002 with strokes, a fill, an image, text and optional content, default contrast and fade")
underlay_attrs_doc("underlay-pdf-fills-001.dxf", "page 003 with an even-odd fill, a Bezier fill, a fill and stroke, a shading pattern fill, a turned image and turned text, default contrast and fade", pdf="underlay-page-003.pdf")
underlay_attrs_doc("underlay-pdf-contrast-001.dxf", "page 002 at contrast 80, fade 30", contrast=80, fade=30)
underlay_attrs_doc("underlay-pdf-mono-001.dxf", "page 002 monochrome, contrast 50, fade 0", flags=2 | 4)
underlay_doc("underlay-dwf-001.dxf", "dwf", "sheet-001.dwf", "DWF underlay: a note, never drawn")
underlay_doc("underlay-dgn-001.dxf", "dgn", "plan-001.dgn", "DGN underlay: a note, never drawn")

# ---- wipeouts and masks ------------------------------------------------------------------------
doc = new()
frame(doc)
h = doc.modelspace().add_hatch(color=1)
h.paths.add_polyline_path([(10, 10), (90, 10), (90, 90), (10, 90)])
doc.modelspace().add_wipeout([(30, 30), (70, 30), (70, 70), (30, 70)])
doc.modelspace().add_line((0, 0), (100, 100))
save(doc, "wipeouts", "wipeout-over-hatch-001.dxf", "a wipeout over a solid hatch, then a diagonal line after it in order")

doc = new()
frame(doc)
h = doc.modelspace().add_hatch(color=5)
h.paths.add_polyline_path([(10, 10), (90, 10), (90, 90), (10, 90)])
m = doc.modelspace().add_mtext("MASKED", dxfattribs={"insert": (20, 50), "char_height": 8, "width": 60})
m.set_bg_color(None, scale=1.5)
save(doc, "masks", "mtext-background-001.dxf", "MTEXT with the background mask (scale 1.5) over a hatch")

doc = new()
frame(doc)
doc.dimstyles.duplicate_entry("EZDXF", "TFILL") if "EZDXF" in doc.dimstyles else None
msp = doc.modelspace()
dim = msp.add_linear_dim(base=(50, 20), p1=(10, 10), p2=(90, 10), dimstyle="Standard", override={"dimtfill": 1})
dim.render()
save(doc, "masks", "dimension-tfill-001.dxf", "linear dimension with DIMTFILL 1 (background fill behind the text)")

# ---- draw order --------------------------------------------------------------------------------
doc = new()
frame(doc)
msp = doc.modelspace()
a = msp.add_hatch(color=1)
a.paths.add_polyline_path([(10, 10), (60, 10), (60, 60), (10, 60)])
b = msp.add_hatch(color=3)
b.paths.add_polyline_path([(40, 40), (90, 40), (90, 90), (40, 90)])
msp.set_redraw_order([(a.dxf.handle, 2), (b.dxf.handle, 1)])
save(doc, "draw-order", "draw-order-sortents-001.dxf", "two overlapping hatches; ACAD_SORTENTS puts the first above the second")

# ---- hyperlinks --------------------------------------------------------------------------------
doc = new()
frame(doc)
ln = doc.modelspace().add_line((10, 10), (90, 90))
ln.set_hyperlink("http://www.example.org/plan", description="Plan", location="")
doc.header["$HYPERLINKBASE"] = ""
save(doc, "hyperlinks", "hyperlink-http-001.dxf", "one LINE with an http hyperlink")

doc = new()
frame(doc)
ln = doc.modelspace().add_line((10, 10), (90, 90))
ln.set_hyperlink("javascript:alert(1)", description="Refused", location="")
save(doc, "hyperlinks", "hyperlink-refused-001.dxf", "a javascript: hyperlink: refused with a note")

# ---- fonts -------------------------------------------------------------------------------------
def font_doc(name, style, font, note, big=None):
    doc = new()
    frame(doc)
    st = doc.styles.add(style, font=font)
    if big:
        st.dxf.bigfont = big
    doc.modelspace().add_text("Sample 123", dxfattribs={"style": style, "height": 10, "insert": (10, 40)})
    save(doc, "fonts", name, note)


font_doc("font-shx-001.dxf", "SHXSTYLE", "romans.shx", "SHX style whose file is not supplied (we never ship Autodesk fonts)")
font_doc("font-ttf-001.dxf", "TTFSTYLE", "arial.ttf", "TrueType style by file name")
font_doc("font-bigfont-001.dxf", "BIGSTYLE", "txt.shx", "SHX with a big font", big="bigfont.shx")

# ---- linetypes ---------------------------------------------------------------------------------
doc = new()
frame(doc)
doc.linetypes.add("GASLINE", pattern='A,.5,-.2,["GAS",STANDARD,S=.1,U=0.0,X=-0.1,Y=-.05],-.25', description="gas line ---- GAS ----")
doc.linetypes.add("BOXLINE", pattern="A,.5,-.2,[132,ltypeshp.shx,S=.1,U=0.0,X=-0.1,Y=-.05],-.25", description="box shape ---- [] ----")
msp = doc.modelspace()
msp.add_line((5, 30), (95, 30), dxfattribs={"linetype": "GASLINE"})
msp.add_line((5, 70), (95, 70), dxfattribs={"linetype": "BOXLINE"})
save(doc, "linetypes", "linetype-complex-001.dxf", "a complex linetype with text (GASLINE) and one with a shape from ltypeshp.shx (BOXLINE)")

# ---- layers ------------------------------------------------------------------------------------
def layer_doc(name, note, **attrs):
    doc = new()
    frame(doc)
    lay = doc.layers.add("CASE", color=1)
    for k, v in attrs.items():
        setattr(lay.dxf, k, v)
    doc.modelspace().add_line((10, 10), (90, 90), dxfattribs={"layer": "CASE"})
    save(doc, "layers", name, note)


layer_doc("layer-off-001.dxf", "line on an off layer (color < 0). LibreCAD draws it, AutoCAD doesn't", color=-1)
layer_doc("layer-frozen-001.dxf", "line on a frozen layer", flags=1)
layer_doc("layer-noplot-001.dxf", "line on a layer with the plot flag 0", plot=0)

# ---- families with no DXF ----------------------------------------------------------------------
NO_DXF = {
    "tables": "ezdxf can't author ACAD_TABLE. The in-test DwgWriter drawing in tests/pvec_1748_table.rs (D2.3c) writes the TABLE with its *T block.",
    "proxy": "A proxy entity needs saved graphics bytes. The in-test DwgWriter drawing in tests/pvec_1749_proxy.rs (D2.3d) writes a synthetic metafile.",
    "ole": "OLE2FRAME needs an embedded EMF or WMF. tests/pvec_1705_owner_ole.rs and D2.3c write it in-test.",
}
for fam in NO_DXF:
    os.makedirs(os.path.join(OUT, fam), exist_ok=True)
    README.setdefault(fam, [])

# ---- READMEs and manifest ----------------------------------------------------------------------
REF = {
    "layers": "LibreCAD 2.2.0.2 (librecad-reference.sh): frozen and no-plot layers draw the frame only (802 ink px at 800 wide), the off layer draws the line too (1810). Valid for frozen and no-plot, wrong for off (AutoCAD doesn't plot it).",
    "images": "None verified: LibreCAD 2.2.0.2 drew only the frame for every file here in the container run (the probe in the EPIC D spec saw it place an image from an absolute path). Not a reference until that is sorted out.",
    "fonts": "None verified: LibreCAD 2.2.0.2 drew only the frame for these files in the container run.",
    "xrefs": "None: LibreCAD doesn't load xrefs. AutoCAD plots are the oracle.",
    "xclip": "None. AutoCAD plots are the oracle.",
    "underlays": "None.",
    "wipeouts": "None: LibreCAD draws no wipeout masking.",
    "masks": "None.",
    "draw-order": "None.",
    "hyperlinks": "None: LibreCAD writes no link.",
    "linetypes": "None.",
    "tables": "None.",
    "proxy": "None.",
    "ole": "None.",
}
for fam in sorted(README):
    lines = ["# " + fam, "", "Written by ../generate.py (ezdxf, fixed metadata). Do not edit by hand: rerun the generator.", ""]
    if README[fam]:
        lines += ["| File | What it holds |", "|---|---|"] + ["| " + n + " | " + t + " |" for n, t in sorted(README[fam])] + [""]
    else:
        lines += [NO_DXF[fam], ""]
    lines += ["Reference: " + REF[fam], "", "Licence: the generator, these files and the tiny PNG and PDF inputs are ours, under the repository licence. ezdxf is MIT. No Autodesk font or drawing is included.", ""]
    with open(os.path.join(OUT, fam, "README.md"), "w", newline="\n") as f:
        f.write("\n".join(lines))

skip = ("README.md", "MANIFEST.sha256", "generate.py")
files = []
for dp, _, fs in os.walk(OUT):
    for fn in fs:
        if fn in skip or fn.endswith(".sh") or fn.endswith(".py"):
            continue
        files.append(os.path.relpath(os.path.join(dp, fn), OUT).replace(os.sep, "/"))
files.sort()
with open(os.path.join(OUT, "MANIFEST.sha256"), "w", newline="\n") as f:
    for rel in files:
        f.write(hashlib.sha256(open(os.path.join(OUT, rel), "rb").read()).hexdigest() + "  " + rel + "\n")
print("wrote %d files" % len(files))
