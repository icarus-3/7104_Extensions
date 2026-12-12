"""Prepare pinned upstream assets without git submodules or Windows symlinks.

Supports a downloaded GitHub ZIP / existing source directory and offline weights.
Only files enumerated in upstream_manifest.json can be installed.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from q1_demo.config import CHECKPOINT, CHECKPOINT_ID, COMMIT, REPOSITORY


def git_blob_sha(content):
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def safe_destination(root, relative):
    rel = PurePosixPath(relative)
    if rel.is_absolute() or ".." in rel.parts or "\\" in relative or ":" in relative:
        raise ValueError(f"Unsafe asset path: {relative}")
    path = (Path(root) / Path(*rel.parts)).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f"Asset escaped project: {relative}")
    return path


def install_files(entries, read_source, root=ROOT):
    installed = 0
    for entry in entries:
        destination = safe_destination(root, entry["local"])
        if destination.is_file() and git_blob_sha(destination.read_bytes()) == entry["sha"]:
            continue
        # Never silently overwrite user modifications.
        if destination.exists():
            raise ValueError(f"Existing file differs from pinned source: {destination}. Back it up before replacing it.")
        content = read_source(entry["source"])
        if git_blob_sha(content) != entry["sha"]:
            raise ValueError(f"Upstream hash mismatch: {entry['source']}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(content)
        temporary.replace(destination)
        installed += 1
    return installed


def download_source(destination):
    url = f"https://codeload.github.com/{REPOSITORY}/zip/{COMMIT}"
    print("Downloading pinned source:", url, flush=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Q1-Soccer-Demo/0.1"})
    temporary = destination.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output)
    if not zipfile.is_zipfile(temporary):
        raise ValueError("Source download is not a ZIP archive")
    temporary.replace(destination)


def prepare_source(args, manifest):
    if args.repo_dir:
        source = Path(args.repo_dir).expanduser().resolve()
        return install_files(manifest["files"], lambda name: safe_destination(source, name).read_bytes())
    missing = any(not (ROOT / entry["local"]).is_file() for entry in manifest["files"])
    if not missing:
        # Still verify all hashes; the reader should not be needed.
        return install_files(manifest["files"], lambda name: (_ for _ in ()).throw(FileNotFoundError(name)))
    archive = Path(args.source_zip).expanduser().resolve() if args.source_zip else ROOT / "downloads" / f"source-{COMMIT}.zip"
    if not archive.is_file():
        if args.source_zip:
            raise FileNotFoundError(archive)
        archive.parent.mkdir(parents=True, exist_ok=True)
        download_source(archive)
    with zipfile.ZipFile(archive) as package:
        # Locate one unambiguous GitHub archive root; never extract arbitrary entries.
        suffix = "/shared/supermimic/expert/runtime.py"
        roots = [name[:-len(suffix)] for name in package.namelist() if name.endswith(suffix)]
        if len(roots) != 1:
            raise ValueError("ZIP does not contain exactly one upstream source tree")
        return install_files(manifest["files"], lambda name: package.read(roots[0] + "/" + name))


def validate_checkpoint(path, expected_sha=None):
    import torch
    import yaml
    sys.path.insert(0, str(ROOT / "vendor"))
    from expert.policy import ActorCritic
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha and digest.lower() != expected_sha.lower():
        raise ValueError("Checkpoint SHA-256 does not match the supplied hash")
    cfg = yaml.safe_load((ROOT / "vendor/expert/configs/Q1.yaml").read_text(encoding="utf-8"))
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "model" not in saved:
        raise ValueError("Expected the upstream expert checkpoint with a 'model' state dict")
    model = ActorCritic(cfg)
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    with torch.inference_mode():
        actions = model(torch.zeros(1, 79), torch.zeros(1, 50, 79))
    if actions.shape != (1, 22) or not torch.isfinite(actions).all():
        raise ValueError("Checkpoint did not produce a finite 22-joint action")
    return digest


def prepare_checkpoint(args):
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    if CHECKPOINT.is_file():
        if args.checkpoint and Path(args.checkpoint).resolve() != CHECKPOINT.resolve():
            raise ValueError("A checkpoint already exists. Move it aside before selecting another.")
        digest = validate_checkpoint(CHECKPOINT, args.checkpoint_sha256)
    else:
        temporary = CHECKPOINT.with_suffix(".download.pth")
        if args.checkpoint:
            shutil.copyfile(Path(args.checkpoint).expanduser().resolve(), temporary)
        else:
            import gdown
            print("Downloading the repository's official expert weights from Google Drive.", flush=True)
            result = gdown.download(id=CHECKPOINT_ID, output=str(temporary), quiet=False)
            if result is None:
                raise RuntimeError("Weight download failed. Download it in your browser and pass --checkpoint PATH.")
        digest = validate_checkpoint(temporary, args.checkpoint_sha256)
        temporary.replace(CHECKPOINT)
    provenance = {"upstream_commit": COMMIT, "drive_file_id": CHECKPOINT_ID,
                  "checkpoint_sha256": digest, "verified_against_published_hash": bool(args.checkpoint_sha256),
                  "architecture_validation": "strict state dict and finite (1,22) inference"}
    (CHECKPOINT.parent / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print("Checkpoint SHA-256:", digest)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--source-zip", help="Offline ZIP for the pinned upstream commit")
    source.add_argument("--repo-dir", help="Existing checkout matching the pinned upstream commit")
    cli.add_argument("--checkpoint", help="Locally downloaded model_17800.pth")
    cli.add_argument("--checkpoint-sha256", help="Optional independently supplied trusted SHA-256")
    cli.add_argument("--source-only", action="store_true")
    args = cli.parse_args(argv)
    try:
        manifest = json.loads((ROOT / "upstream_manifest.json").read_text(encoding="utf-8"))
        count = prepare_source(args, manifest)
        print(f"Source verified; {count} files installed.")
        if not args.source_only:
            prepare_checkpoint(args)
        return 0
    except Exception as error:
        print(f"SETUP FAILED: {error}", file=sys.stderr)
        print("Retry when connected, or use --source-zip / --repo-dir and --checkpoint for offline setup.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
