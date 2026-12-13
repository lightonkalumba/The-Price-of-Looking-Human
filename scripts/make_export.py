"""Build dist/the-price-of-looking-human/: the shareable folder (no private/, no raw data)."""
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "dist", "the-price-of-looking-human")
SKIP = {"private", "dist", ".git", "__pycache__", "raw", "wiki_unzipped"}
SKIP_FILES = {"calibration.pkl"}

if os.path.exists(DST):
    shutil.rmtree(DST)
for dp, dns, fns in os.walk(ROOT):
    dns[:] = [d for d in dns if d not in SKIP]
    for fn in fns:
        if fn in SKIP_FILES or fn.endswith(".pyc"):
            continue
        src = os.path.join(dp, fn)
        rel = os.path.relpath(src, ROOT)
        os.makedirs(os.path.dirname(os.path.join(DST, rel)), exist_ok=True)
        shutil.copy2(src, os.path.join(DST, rel))
assert not os.path.exists(os.path.join(DST, "private")), "private/ leaked into export"
print("export folder:", DST)
