"""F00: re-check a manifest produced by make_snapshot.py. Exit 1 on any drift.

--strict additionally reports UNLISTED eligible files (additive drift), using
the exact exclusion rules of make_snapshot.iter_files.
"""
import argparse
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_snapshot import iter_files  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="AIS-0 snapshot verifier")
    ap.add_argument("--root", default=".")
    ap.add_argument("--manifest", default="MANIFEST.sha256")
    ap.add_argument("--strict", action="store_true",
                    help="also fail on eligible files absent from the manifest")
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    if not os.path.isfile(args.manifest):
        print("manifest not found: {}".format(args.manifest))
        return 1
    bad, missing, listed = [], [], set()
    checked = 0
    with open(args.manifest, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            digest, rel = line.split("  ", 1)
            listed.add(rel)
            path = os.path.join(root, rel)
            if not os.path.isfile(path):
                missing.append(rel)
                continue
            checked += 1
            if sha256(path) != digest:
                bad.append(rel)
    unlisted = []
    if args.strict:
        unlisted = sorted(set(iter_files(root)) - listed)
    for rel in missing:
        print("MISSING  {}".format(rel))
    for rel in bad:
        print("CHANGED  {}".format(rel))
    for rel in unlisted:
        print("UNLISTED {}".format(rel))
    if missing or bad or unlisted:
        print("{} missing, {} changed, {} unlisted, {} checked".format(
            len(missing), len(bad), len(unlisted), checked))
        return 1
    print("OK: {} files verified{}".format(checked, " (strict)" if args.strict else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
