#!/usr/bin/env python3
"""Check add_seq with Python big integers (shares no code with the C side)."""
import sys
ok, lines = True, 0
for no, line in enumerate(open(sys.argv[1]), 1):
    a, b, r, c = line.split()
    nbits = 4 * len(a)
    total = int(a, 16) + int(b, 16)
    lines += 1
    if total & ((1 << nbits) - 1) != int(r, 16) or total >> nbits != int(c):
        print(f"FAIL line {no}"); ok = False
print(f"PASS: {lines} cases match Python big integers" if ok else "FAILED")
sys.exit(0 if ok else 1)
