"""Safely inspect the collusion.wiki export: verify SHA256SUMS, list files, and print column
/ key NAMES and row counts only. Never prints page text or values.

Run with:  python -I scripts/wiki_inspect.py <unzipped_dir>
"""
import csv
import hashlib
import json
import os
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(root):
    sums = None
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.upper().startswith("SHA256SUMS"):
                sums = os.path.join(dp, fn)
    ok = bad = 0
    if sums:
        base = os.path.dirname(sums)
        for line in open(sums, encoding="utf-8", errors="replace"):
            parts = line.strip().split(None, 1)
            if len(parts) != 2:
                continue
            digest, name = parts[0], parts[1].lstrip("*")
            p = os.path.join(base, name)
            if os.path.isfile(p) and sha256(p) == digest.lower():
                ok += 1
            else:
                bad += 1
                print("CHECKSUM MISMATCH OR MISSING:", name)
        print(f"SHA256SUMS: {ok} ok, {bad} bad")
    else:
        print("No SHA256SUMS file found")
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root)
            size = os.path.getsize(p)
            info = ""
            low = fn.lower()
            try:
                if low.endswith((".csv", ".tsv")):
                    with open(p, newline="", encoding="utf-8", errors="replace") as fh:
                        r = csv.reader(fh, delimiter="\t" if low.endswith(".tsv") else ",")
                        header = next(r)
                        nrows = sum(1 for _ in r)
                    info = f"columns={header} rows={nrows}"
                elif low.endswith((".jsonl", ".ndjson")):
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        first = json.loads(fh.readline())
                        nrows = 1 + sum(1 for _ in fh)
                    info = f"keys={sorted(first) if isinstance(first, dict) else type(first).__name__} rows={nrows}"
                elif low.endswith(".json"):
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        obj = json.load(fh)
                    if isinstance(obj, dict):
                        info = f"dict keys={sorted(obj)[:30]}"
                    elif isinstance(obj, list):
                        k = sorted(obj[0]) if obj and isinstance(obj[0], dict) else type(obj[0]).__name__ if obj else None
                        info = f"list len={len(obj)} item_keys={k}"
            except Exception as e:  # noqa: BLE001
                info = f"(unreadable: {type(e).__name__})"
            print(f"{rel}\t{size}\t{info}")


if __name__ == "__main__":
    main(sys.argv[1])
