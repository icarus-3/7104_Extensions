"""Build the release from an exact snapshot, checking each file and unmodified wheel."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wheels", type=Path)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    with ZipFile(args.archive, "x") as bundle:
        def add(path, name, expected, stored=False):
            if path.is_symlink() or sha256(path) != expected:
                raise ValueError(f"Mismatch for {name}")
            zi = ZipInfo("7104_Q1/" + name, date_time=(2026, 12, 12, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            bundle.writestr(zi, path.read_bytes(), compress_type=ZIP_STORED if stored else ZIP_DEFLATED)
        manifest = ROOT / "SHA256SUMS.txt"
        add(manifest, manifest.name, sha256(manifest))
        for line in manifest.read_text().splitlines():
            digest, name = line.split("  ", 1)
            add(ROOT / name, name, digest)
        for rec in json.loads((ROOT / "reproduce/wheels.json").read_text()):
            add(args.wheels / rec["file"], "offline/wheels/" + rec["file"], rec["sha256"], stored=True)
    with ZipFile(args.archive) as bundle:
        bad = bundle.testzip()
        if bad:
            raise ValueError(bad)
    print(sha256(args.archive), args.archive.name)


if __name__ == "__main__":
    main()
