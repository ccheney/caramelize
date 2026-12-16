"""Stage the relocatable Mac runtime and metadata for first-run model downloads."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyi", ".DS_Store", "direct_url.json", "*.safetensors")

# Exact top-level entries under lib/ and lib/python3.12/ unused by the headless loopback runtime.
_PRUNE_LIB_PREFIXES = ("libpython", "libtcl", "tcl", "tk", "itcl", "thread", "pkgconfig")
_PRUNE_STDLIB_NAMES = frozenset(
    {
        "tkinter",
        "idlelib",
        "ensurepip",
        "pydoc_data",
        "lib2to3",
        "turtledemo",
        "turtle.py",
        "test",
        "config-3.12-darwin",
    }
)

# Offline-only / CLI-only / unused framework packages pulled in transitively by wheels.
_PRUNE_SITE_PREFIXES = (
    "hf_xet",
    "kernels",
    "pygments",
    "rich",
    "typer",
    "markdown_it",
    "mdurl",
    "shellingham",
    "tomlkit",
    "fastapi",
    "pydantic",
    "pydantic_core",
    "annotated_types",
    "annotated_doc",
    "typing_inspection",
)

# Only the transformers model configs/tokenizers used by models.json + AutoTokenizer.
# Pruning the other ~564 PyTorch model directories removes ~50 MB, ~3,400 files, and
# eliminates ~550 ms of directory-scanning latency on every cold `import mlx_lm`.
_KEEP_TRANSFORMERS_MODELS = frozenset(
    {"auto", "deprecated", "encoder_decoder", "gpt2", "lfm2", "lfm2_moe", "qwen2", "qwen3", "qwen3_moe"}
)


def _prune_stdlib(lib_dir: Path) -> None:
    for entry in list(lib_dir.iterdir()):
        if entry.name.startswith(_PRUNE_LIB_PREFIXES):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
    py_dir = lib_dir / "python3.12"
    if py_dir.is_dir():
        for entry in list(py_dir.iterdir()):
            if entry.name in _PRUNE_STDLIB_NAMES:
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink(missing_ok=True)
        dynload = py_dir / "lib-dynload"
        if dynload.is_dir():
            for so in list(dynload.glob("_tkinter*.so")):
                so.unlink(missing_ok=True)


def _prune_site_packages(site: Path) -> None:
    for entry in list(site.iterdir()):
        name = entry.name
        if name in _PRUNE_SITE_PREFIXES or any(
            name.startswith(f"{p}-") and name.endswith(".dist-info") for p in _PRUNE_SITE_PREFIXES
        ):
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)

    # Remove C++ build headers, CMake files, f2py, and unit test trees.
    for rel in ("mlx/include", "mlx/share", "mlx/lib/cmake", "numpy/f2py", "numpy/_core/include"):
        target = site / rel
        if target.is_dir():
            shutil.rmtree(target)
    for tests_dir in list(site.rglob("tests")):
        if tests_dir.is_dir():
            shutil.rmtree(tests_dir)

    # Prune unused transformers/models/* directories and PyTorch-only modeling/modular files.
    models_root = site / "transformers/models"
    if models_root.is_dir():
        for entry in list(models_root.iterdir()):
            if entry.is_dir() and entry.name not in _KEEP_TRANSFORMERS_MODELS:
                shutil.rmtree(entry)
        for keep_dir in models_root.iterdir():
            if not keep_dir.is_dir() or keep_dir.name == "auto":
                continue
            for py_file in list(keep_dir.glob("*.py")):
                if py_file.name.startswith(("modeling_", "modular_")):
                    py_file.unlink(missing_ok=True)


def _compile_ribbon_metallib(resources: Path) -> None:
    swift_path = ROOT / "macOS/Sources/CaramelLive/Views/SignalRibbon.swift"
    if not swift_path.is_file():
        return
    match = re.search(r'private static let source = """\n(.*?)\n    """', swift_path.read_text(), re.S)
    if not match:
        return
    with tempfile.TemporaryDirectory() as tmp:
        metal_src = Path(tmp) / "Ribbon.metal"
        air_out = Path(tmp) / "Ribbon.air"
        metallib_out = resources / "Ribbon.metallib"
        metal_src.write_text(match.group(1) + "\n")
        comp = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(metal_src), "-o", str(air_out)],
            capture_output=True,
        )
        if comp.returncode != 0:
            return
        link = subprocess.run(
            ["xcrun", "-sdk", "macosx", "metallib", str(air_out), "-o", str(metallib_out)],
            capture_output=True,
        )
        if link.returncode != 0:
            metallib_out.unlink(missing_ok=True)


def bundle(resources: Path) -> None:
    runtime = resources / "Runtime"
    base = Path(sys.base_prefix)
    packages = Path(sysconfig.get_path("purelib"))
    # The desktop launcher and the managed build environment must agree on the ABI.
    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise SystemExit("Build the native app with ./tools/build_and_run.sh.")

    print("Bundling Python and the Mac dependencies…")
    shutil.copy2(base / "bin/python3.12", runtime / "bin/python3.12")
    shutil.copytree(
        base / "lib",
        runtime / "lib",
        ignore=shutil.ignore_patterns("site-packages", "__pycache__", "*.pyc", "*.pyi", ".DS_Store"),
    )
    _prune_stdlib(runtime / "lib")
    site = runtime / "lib/python3.12/site-packages"
    shutil.copytree(packages, site, ignore=IGNORE)
    _prune_site_packages(site)
    shutil.copytree(ROOT / "src/caramel_live", site / "caramel_live", ignore=IGNORE)
    shutil.copyfile(ROOT / "tools/run_mac.py", runtime / "run_mac.py")
    shutil.copytree(ROOT / "macOS/Assets", resources, dirs_exist_ok=True, ignore=IGNORE)
    if (ROOT / "LICENSE").is_file():
        shutil.copyfile(ROOT / "LICENSE", resources / "Licenses/LICENSE")
    _compile_ribbon_metallib(resources)

    # Precompile .pyc bytecode before codesign so runtime `-I -B` loads bytecode without mutating the bundle.
    subprocess.run(
        [runtime / "bin/python3.12", "-I", "-m", "compileall", "-q", "-j", "0", str(runtime / "lib/python3.12")],
        check=True,
        cwd=runtime,
        env={"PATH": "/usr/bin:/bin"},
    )

    # Catch accidental links to a developer checkout or broken pruned imports before signing the app.
    subprocess.run(
        [
            runtime / "bin/python3.12",
            "-I",
            "-B",
            "-c",
            "from pathlib import Path; import sys, mlx.core, mlx_lm, uvicorn, starlette, websockets, soxr, caramel_live.app; "
            "from transformers import AutoConfig, AutoTokenizer; "
            "from mlx_lm.utils import _get_classes; "
            "from caramel_live.brain import lfm; "
            "from caramel_live.tts import upstream_mlx, mlx_scheduler; "
            "root = Path(sys.executable).parents[1]; "
            "assert all(Path(m.__file__).resolve().is_relative_to(root) "
            "for m in (mlx.core, mlx_lm, uvicorn, starlette, caramel_live.app, lfm, upstream_mlx, mlx_scheduler)); "
            "assert all(_get_classes({'model_type': t})[0] is not None "
            "for t in ('lfm2', 'lfm2_moe', 'qwen2', 'qwen3', 'qwen3_moe'))",
        ],
        check=True,
        cwd=runtime,
        env={"PATH": "/usr/bin:/bin", "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"},
    )


if __name__ == "__main__":
    bundle(Path(sys.argv[1]).resolve())
