"""reasoning off is the harness default (user 2026-12-08: "force thinking off everywhere ... to stay deterministic, comparing answers"). Checks: the
local cell sets nothink unless --think (or a best-prompt cell, PERF_PTOK); --think reaches the bench command and the remote path; the remote parser
defaults to off. run: python3 fork/tests/test_nothink_default.py"""
import os, re, sys
src = open(os.path.join(os.path.dirname(__file__), "..", "run.py")).read()
bad = []
if not re.search(r'if not getattr\(a, "think", False\) and not os\.environ\.get\("PERF_PTOK"\):\s*\n\s*OVR\.setdefault\("nothink", True\)', src):
    bad.append("local cells: nothink is not the default")
if '(["--think"] if getattr(a, "think", False) else [])' not in src:
    bad.append("the bench command does not forward --think")
if 'out += ["--think"]' not in src:
    bad.append("remote cells: --think not forwarded")
if 'rc.add_argument("--nothink", action="store_true", default=True)' not in src or 'rc.add_argument("--think", dest="nothink", action="store_false")' not in src:
    bad.append("remote parser: reasoning not off by default")
for b in bad: print("FAIL:", b)
sys.exit(1 if bad else print("test_nothink_default: OK") or 0)
