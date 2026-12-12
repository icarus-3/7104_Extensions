import hashlib
import importlib.util
import json
from pathlib import Path
import sys

from .config import ROOT, EXPERT, CHECKPOINT


def problems(checkpoint=CHECKPOINT):
    errors = []
    for module in ("numpy", "torch", "mujoco", "yaml"):
        if importlib.util.find_spec(module) is None:
            errors.append(f"Missing Python package: {module}")
    manifest = json.loads((ROOT / "upstream_manifest.json").read_text(encoding="utf-8"))
    missing, invalid = [], []
    for entry in manifest["files"]:
        path = ROOT / entry["local"]
        if not path.is_file():
            missing.append(entry["local"])
            continue
        content = path.read_bytes()
        digest = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if digest != entry["sha"]:
            invalid.append(entry["local"])
    if missing:
        errors.append(f"{len(missing)} upstream files missing (first: {missing[0]}). Run setup.")
    if invalid:
        errors.append(f"{len(invalid)} upstream files changed (first: {invalid[0]}). Restore pinned source.")
    if not Path(checkpoint).is_file():
        errors.append(f"Expert checkpoint not found: {checkpoint}")
    return errors


def doctor():
    print("Python:", sys.executable)
    print("Project:", ROOT)
    errors = problems()
    if errors:
        for error in errors:
            print("NOT READY:", error)
        return 1
    try:
        sys.path.insert(0, str(EXPERT.parent))
        import torch
        import mujoco
        import numpy as np
        from expert.control import BoundedSoccerPlayer
        torch.set_num_threads(2)
        player = BoundedSoccerPlayer(str(CHECKPOINT), seed=100021, reset_mode="default")
        player.step(auto_reset=False)
        if not np.isfinite(player.actions).all() or player.actions.shape != (22,):
            raise ValueError("Policy did not produce 22 finite actions")
        print(f"READY: torch={torch.__version__}; mujoco={mujoco.__version__}; CPU inference checked.")
        print("This check does not establish that any episode scores a goal.")
        return 0
    except Exception as error:
        print(f"NOT READY: model initialization failed: {error}")
        return 1
