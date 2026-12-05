#!/bin/sh
# LibreCAD as a second reader (#1745). Runs inside a container, never on a host:
#   dh.sh run <host> <job> debian:trixie-slim sh /work/tests/fixtures/attachments/librecad-reference.sh
# (push the repository root as the job tree). Installs librecad, xvfb, python3 and poppler-utils, renders every
# DXF of the families LibreCAD is a valid reference for, and prints ink pixel counts at
# pdftoppm -scale-to 800 (grey; ink is a pixel 64 or more away from the most common grey, because LibreCAD in a
# container renders white on black), one line per file, plus the frame-only baseline.
# Compare two renders with tools/plot_recall.py (ink recall and precision, PAGES DPI TOL).
#
# What LibreCAD can be trusted for is in each family's README ("Reference"). Notes from the probe on
# librecad 2.2.0.2: dxf2pdf is its only console command, -o and -p are ignored (the PDF lands beside the
# input, MediaBox about A3 x 1000, so use pdftoppm -scale-to, never -r), it can't write DWG.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
apt-get update -qq >/dev/null
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq librecad xvfb poppler-utils python3 >/dev/null 2>&1
work=${REF_OUT:-/tmp/librecad-ref}
rm -rf "$work"; mkdir -p "$work"
for fam in layers images fonts; do
  mkdir -p "$work/$fam"
  cp "$here/$fam/"* "$work/$fam/"
  for f in "$work/$fam/"*.dxf; do
    xvfb-run -a librecad dxf2pdf -a -m "$f" >/dev/null 2>&1 || { echo "$fam/$(basename "$f") librecad-failed"; continue; }
    pdf="${f%.dxf}.pdf"
    pdftoppm -scale-to 800 -gray -png "$pdf" "${f%.dxf}" 2>/dev/null
    png=$(ls "${f%.dxf}"*.png | head -1)
    python3 - "$png" "$fam/$(basename "$f")" <<'PY'
import sys, zlib, struct
data = open(sys.argv[1], "rb").read()
# minimal 8-bit grey PNG reader (pdftoppm -gray writes colour type 0, no interlace)
pos, idat, w, h = 8, b"", 0, 0
while pos < len(data):
    n, tag = struct.unpack(">I4s", data[pos:pos + 8])
    body = data[pos + 8:pos + 8 + n]
    if tag == b"IHDR": w, h = struct.unpack(">II", body[:8])
    if tag == b"IDAT": idat += body
    pos += 12 + n
raw = zlib.decompress(idat)
prev = bytearray(w); dark = 0; i = 0; rows = []
for _ in range(h):
    ft = raw[i]; row = bytearray(raw[i + 1:i + 1 + w]); i += 1 + w
    for x in range(w):
        a = row[x - 1] if x else 0; b = prev[x]; c = prev[x - 1] if x else 0
        if ft == 1: row[x] = (row[x] + a) & 255
        elif ft == 2: row[x] = (row[x] + b) & 255
        elif ft == 3: row[x] = (row[x] + (a + b) // 2) & 255
        elif ft == 4:
            p = a + b - c; pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            row[x] = (row[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
    rows.append(row); prev = row
hist = [0] * 256
for r in rows:
    for v in r: hist[v] += 1
bg = hist.index(max(hist))
dark = sum(1 for r in rows for v in r if abs(v - bg) >= 64)
print(sys.argv[2], "ink_px", dark)
PY
  done
done
