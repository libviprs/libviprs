#!/bin/sh
# Run in a python container (python:3.12-slim): generates twice and compares byte for byte.
#   dh.sh run <host> <job> python:3.12-slim sh /work/check-reproducible.sh
# Needs network for pip. ezdxf is pinned here and nowhere else.
set -eu
pip install -q ezdxf==1.4.1 2>&1 | tail -1
here=$(cd "$(dirname "$0")" && pwd)
rm -rf /tmp/a /tmp/b
python3 -I "$here/generate.py" /tmp/a
python3 -I "$here/generate.py" /tmp/b
diff -r /tmp/a /tmp/b && echo "rerun: identical"
diff -r /tmp/a "$here" -x generate.py -x check-reproducible.sh -x librecad-reference.sh -x ink-recall.sh -x '*.log' && echo "committed set: identical to a fresh run" || echo "committed set differs (expected before the first commit of the output)"
