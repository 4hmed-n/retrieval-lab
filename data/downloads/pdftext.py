"""Throwaway helper: extract text operators from a PDF without extra dependencies."""

from __future__ import annotations

import re
import sys
import zlib

with open(sys.argv[1], "rb") as source:
    data = source.read()
streams = []
for match in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):
    try:
        streams.append(zlib.decompress(match.group(1)))
    except Exception:
        continue
text = b"\n".join(streams).decode("latin-1")
chunks = re.findall(r"\((?:[^()\\]|\\.)*\)", text)
out = "".join(chunk[1:-1] for chunk in chunks)
out = out.replace("\\(", "(").replace("\\)", ")")
print(out)
