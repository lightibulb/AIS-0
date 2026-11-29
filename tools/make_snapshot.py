"""F00/C6/N4: reproducible repository snapshot with per-file SHA-256.

Evidence JSON under artifacts/ IS hashed. Scratch directories (.tmp), shell
scripts, backup markers, the manifest itself and prior snapshot dumps are
excluded, so the manifest is neither self-referential nor polluted by
transient files.
"""
import argparse
import hashlib
import os
import tarfile

EXCLUDE_DIRS = {".git", "__pycache__", ".venv", "venv", ".tmp", ".pytest_cache",
                ".hypothesis", ".mypy_cache", ".ruff_cache", "dist", "build", ".idea"}
EXCLUDE_SUFFIX = {".pyc", ".pyo", ".png", ".gz", ".log", ".egg-info", ".sh"}
EXCLUDE_NAMES = {"MANIFEST.sha256", "AIS-0.txt", "snapshot.txt"}


def iter_files(root):
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in EXCLUDE_DIRS and not d.endswith(".egg-info"))
        for name in sorted(filenames):
            if name.startswith(".ais0-") or name in EXCLUDE_NAMES:
                continue
            if os.path.splitext(name)[1] in EXCLUDE_SUFFIX:
                continue
            full = os.path.join(dirpath, name)
            out.append(os.path.relpath(full, root).replace(os.sep, "/"))
    return sorted(out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="AIS-0 snapshot writer")
    ap.add_argument("--root", default=".")
    ap.add_argument("--manifest", default="MANIFEST.sha256")
    ap.add_argument("--text", default=None)
    ap.add_argument("--tar", default=None)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    hashes = [(rel, sha256(os.path.join(root, rel))) for rel in iter_files(root)]
    os.makedirs(os.path.dirname(os.path.abspath(args.manifest)) or ".", exist_ok=True)
    with open(args.manifest, "w", encoding="utf-8") as fh:
        for rel, digest in hashes:
            fh.write("{}  {}\n".format(digest, rel))
    print("manifest: {} ({} files)".format(args.manifest, len(hashes)))
    if args.text:
        os.makedirs(os.path.dirname(os.path.abspath(args.text)) or ".", exist_ok=True)
        with open(args.text, "w", encoding="utf-8") as out:
            out.write("# AIS-0 -- Whole Project Repository Snapshot\n")
            out.write("# Root  : {}\n# Files : {}\n".format(root, len(hashes)))
            for rel, digest in hashes:
                out.write("\n" + "=" * 71 + "\n")
                out.write("FILE: {}\nSHA256: {}\n".format(rel, digest))
                out.write("=" * 71 + "\n")
                with open(os.path.join(root, rel), "r", encoding="utf-8", errors="replace") as fh:
                    out.write(fh.read())   # verbatim: indentation preserved
        print("text    : {}".format(args.text))
    if args.tar:
        os.makedirs(os.path.dirname(os.path.abspath(args.tar)) or ".", exist_ok=True)
        with tarfile.open(args.tar, "w:gz") as tf:
            for rel, _ in hashes:
                tf.add(os.path.join(root, rel), arcname=rel)
            tf.add(args.manifest, arcname="MANIFEST.sha256")
        print("archive : {}".format(args.tar))


if __name__ == "__main__":
    main()
