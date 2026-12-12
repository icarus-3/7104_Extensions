"""One entry point for the Git checkout and the offline distribution. No global installs."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import venv

ROOT = Path(__file__).resolve().parents[1]
MOD = "experiments/dribble_target_zone_shoot_modular/src"
DS = "experiments/dsps_gpu_rl_amp_slalom_shoot"
RS = "experiments/dribble_target_zone_shoot_gpu_rl"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(root):
    for line in (ROOT / "SHA256SUMS.txt").read_text().splitlines():
        expected, name = line.split("  ", 1)
        dst = root / name
        if not dst.resolve().is_relative_to(root):
            raise ValueError(name)
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / name, dst)
        if digest(dst) != expected:
            raise RuntimeError(f"SHA-256 mismatch for {name}. Please extract a fresh copy.")


def wheelset(root, out, emit):
    lock = json.loads((root / "reproduce/wheels.json").read_text())
    directory = ROOT / "offline/wheels"
    bundled = directory.is_dir()
    if not bundled:
        directory = ROOT / ".q1-cache"
        directory.mkdir(exist_ok=True)
    emit("Using bundled, SHA-256 checked wheels." if bundled else "Preparing locked wheels from PyPI and PyTorch.")
    for rec in lock:
        path = directory / rec["file"]
        if not path.exists() and not bundled:
            emit("Downloading " + rec["package"])
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(rec["url"], timeout=75) as response, \
                            tempfile.NamedTemporaryFile(dir=out, delete=False) as f:
                        shutil.copyfileobj(response, f)
                    if digest(Path(f.name)) != rec["sha256"]:
                        raise RuntimeError("Downloaded wheel failed SHA-256")
                    os.replace(f.name, path)
                    break
                except OSError:
                    if attempt == 2:
                        raise
                    time.sleep(2)
        if not path.is_file() or digest(path) != rec["sha256"]:
            raise RuntimeError(f"Invalid or missing wheel {path.name}. Download the complete offline ZIP.")
        yield rec, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rebuild", action="store_true", help="Build papers from recorded episodes only")
    modes.add_argument("--check", action="store_true", help="Run tests and graphics preflight only")
    parser.add_argument("--workers", type=int, default=max(1, min(len(os.sched_getaffinity(0)) - 1, 16)))
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("Choose 1 to 32 workers")
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12 on Linux x86-64 (Ubuntu 24.04, including WSL 2).")
    if not args.rebuild:
        for lib in ("libEGL.so.1", "libEGL_mesa.so.0", "libGL.so.1"):
            try:
                ctypes.CDLL(lib)
            except OSError as error:
                raise RuntimeError("Install missing Ubuntu components as described in START_HERE.txt") from error
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=runs, prefix=time.strftime("%Y%m%d-%H%M%S-")))
    print(f"Results and log in {out}", flush=True)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="q1-", dir="/tmp") as tmp, \
            (out / "run.log").open("w", encoding="utf-8") as log:
        work = Path(tmp)
        root = work / "repo"
        root.mkdir()
        dst = work / "results"
        dst.mkdir()
        env = {k:v for k,v in os.environ.items() if not k.startswith(("PYTHON", "PIP_", "CONDA_", "MESA_", "GALLIUM_"))
               and k not in ("VIRTUAL_ENV", "LD_LIBRARY_PATH", "LD_PRELOAD", "OPENBLAS_CORETYPE", "MKL_DEBUG_CPU_TYPE")}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", LP_NUM_THREADS="1",
                   NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe",
                   MUJOCO_GL="egl", MESA_GL_VERSION_OVERRIDE="4.5", XDG_CACHE_HOME=str(work / "cache"),
                   MPLCONFIGDIR=str(work / "mpl"), SOURCE_DATE_EPOCH="1797033600", LC_ALL="C.UTF-8", TZ="UTC",
                   PIP_DISABLE_PIP_VERSION_CHECK="1")

        def emit(message):
            print(message, flush=True)
            print(message, file=log, flush=True)

        def run(*cmd, quiet=False, **overrides):
            with subprocess.Popen(cmd, cwd=root, env={**env, **overrides}, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace") as child:
                for line in child.stdout:
                    if quiet:
                        print(line, end="", file=log, flush=True)
                    else:
                        emit(line.rstrip())
                if child.wait():
                    raise RuntimeError(f"{Path(cmd[0]).name} {cmd[1]} exited with status {child.returncode}. See {out/'run.log'}")

        try:
            emit("[1/6] Checking source, checkpoints, course assets and reference traces")
            stage(root)
            emit("[2/6] Creating isolated Python 3.12 environment")
            venv.EnvBuilder(with_pip=False, symlinks=True).create(work / "env")
            py = work / "env/bin/python"
            wheels = list(wheelset(root, out, emit))
            bootstrap = next(p for rec,p in wheels if rec["package"].startswith("pip=="))
            req = work / "lock.txt"
            req.write_text("".join(f"{p.as_uri()} --hash=sha256:{r['sha256']}\n" for r,p in wheels))
            def pip(*cmd):
                run(py, "-m", "pip", "--isolated", "--disable-pip-version-check", *cmd, PYTHONPATH=str(bootstrap))
            pip("install", "-q", "--no-index", "--no-deps", "--no-cache-dir", "--no-compile", "--require-hashes", "-r", req)
            pip("check")
            run(py, "-c", "import importlib.metadata as m,sys,json,platform,pathlib;"
                "v={r['package'].split('==')[0]:m.version(r['package'].split('==')[0]) for r in json.load(open('reproduce/wheels.json'))};"
                "pathlib.Path(sys.argv[1]).write_text(json.dumps(dict(python=sys.version,system=platform.platform(),packages=v),indent=2))",
                dst / "environment.json")
            run("bash", "scripts/setup_upstream_assets.sh")
            src = root / "reproduce/reference" if args.rebuild else dst
            if args.rebuild:
                emit("[3–5/6] REBUILD ONLY. Using saved reference episodes. No simulation or tests.")
            else:
                emit("[3/6] Running module and reproduction tests")
                run(py, "-m", "pytest", "-q", MOD + "/tests", "reproduce/tests", "--junitxml", dst / "tests.xml",
                    PYTHONPATH=f"{root/MOD}:{root/MOD/'vendor'}:{root/DS/'src'}:{root/RS/'src'}:{root/'reproduce'}")
                run(py, "-c", "import sys;sys.path.insert(0,sys.argv[1]);from accept_shoot_stage2 import probe_renderer;print(probe_renderer(True))", DS + "/src")
                if args.check:
                    emit("CHECK ONLY. Tests and EGL preflight passed. No scores generated.")
                    return 0
                emit("[4/6] Dribble to Target Zone and Shoot. Evaluating V3 Power-Stop (60) + V2 Anchor (60) Mode A/B episodes")
                run(py, RS + "/src/evaluate_zone_shoot_student.py",
                    "--checkpoint", RS + "/checkpoints/zone_shoot_student_v3_power_stop.pt",
                    "--split", "all60", "--workers", str(min(args.workers, 12)),
                    "--output", dst / "receive_v3.json")
                run(py, RS + "/src/evaluate_zone_shoot_student.py",
                    "--checkpoint", RS + "/checkpoints/zone_shoot_student_final.pt",
                    "--split", "all60", "--workers", str(min(args.workers, 12)),
                    "--output", dst / "receive_v2.json")
                emit(f"[5/6] DSPS. Evaluating 231 teacher and 519 vision episodes with {args.workers} workers")
                run(py, DS + "/src/eval_shoot_official.py", DS + "/checkpoints/dsps_rl_amp_teacher_final.pt",
                    "--full", "--gen-n", "128", "--gen-seed", "9001", "--workers", str(args.workers),
                    "--output", dst/"teacher.json", "--episodes", dst/"teacher.jsonl")
                run(py, DS + "/src/accept_shoot_stage2.py", "--ckpt", DS + "/checkpoints/dsps_vision_student_final.pt",
                    "--workers", str(args.workers), "--software-gl", "--full", "--out", dst/"student.json",
                    "--episodes", dst/"student.jsonl")
            emit("[6/6] Recounting 870 individual decisions, checking reference and building four PDFs")
            run(py, "reproduce/aggregate.py", src, dst)
            run("bash", "reports/src/compile_reports.sh", "--in-place", dst / "summary.json", PYTHON_BIN=str(py), quiet=True)
            shutil.copytree(root / "reports/src/figs", dst / "figures")
            pdfs = {}
            for paper in sorted((root / "reports").glob("*.pdf")):
                fresh = digest(paper)
                published = digest(ROOT / "reports" / paper.name)
                pdfs[paper.name] = dict(generated=fresh, published=published, identical=(fresh == published))
                shutil.copyfile(paper, dst / paper.name)
            if len(pdfs) != 4:
                raise RuntimeError("Missing compiled reports")
            (dst / "pdf_hashes.json").write_text(json.dumps(pdfs, indent=2))
            emit(f"Bit-identical PDFs: {sum(r['identical'] for r in pdfs.values())}/4. See pdf_hashes.json.")
            diff = json.loads((dst / "comparison.json").read_text())
            if args.rebuild:
                status = "REBUILD ONLY. Reports generated from saved episodes."
            elif not diff["match"]:
                status = "DIFFERENCES. See comparison.json. Reports contain the measured results."
            else:
                status = "PASS. All 870 episode decisions match the published reference."
            emit(f"{status} Completed in {time.monotonic()-start:.0f}s.")
            (dst / "STATUS.txt").write_text(status + "\n")
            return 0 if diff["match"] else 2
        except Exception as e:
            emit(f"FAILED. {e}")
            (dst / "STATUS.txt").write_text("FAILED. " + str(e) + "\n")
            raise
        finally:
            shutil.copytree(dst, out, dirs_exist_ok=True)
            emit(f"Open {out}")


if __name__ == "__main__":
    sys.exit(main())
