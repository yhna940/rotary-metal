"""Build the kernel from this checkout without Nix (macOS on Apple silicon, PyTorch,
ninja and the Xcode command line tools). The output has the layout kernel-builder produces,
build/<variant>/, so `kernels` can load it as a local repository:

    python dev/build_local.py
    kernels.get_local_kernel(Path("."), ...) / kernels.LocalLayerRepository(...)

The shader is embedded as a string and compiled by the OS at first use.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "dev" / "_build"
PKG = ROOT / "torch-ext" / "rotary_metal"
SRC = [ROOT / "rotary-metal" / "rotary_metal.mm", ROOT / "torch-ext" / "torch_binding.cpp"]
SHADER = ROOT / "rotary-metal" / "rotary.metal"


def build(verbose: bool = False, _compile_here: bool = False) -> Path:
    import torch
    from torch.utils.cpp_extension import load

    # A new op namespace per source version, like kernel-builder's commit suffix.
    h = hashlib.sha256()
    for f in [*SRC, SHADER, ROOT / "torch-ext" / "torch_binding.h", Path(__file__)]:
        h.update(f.read_bytes())
    h.update(torch.__version__.encode())
    name = f"_rotary_metal_{h.hexdigest()[:7]}"

    major, minor = torch.__version__.split(".")[:2]
    out = ROOT / "build" / f"torch{major}{minor}-metal-aarch64-darwin"
    if not (out / f"{name}.abi3.so").exists():
        # cpp_extension.load() also loads what it built. Importing the copy in ./build after that
        # would register the ops twice and abort, so compile in a separate process.
        if not _compile_here:
            subprocess.run([sys.executable, __file__, *(["-v"] if verbose else [])], check=True, stdout=sys.stderr)
            return out
        gen = WORK / "gen"
        gen.mkdir(parents=True, exist_ok=True)
        (gen / "rotary_metal_source.h").write_text(
            f'#pragma once\nstatic const char *rotary_metal_source = R"ROTR(\n{SHADER.read_text()}\n)ROTR";\n'
        )
        obj = WORK / name
        obj.mkdir(exist_ok=True)
        lib = load(
            name=name,
            sources=[str(s) for s in SRC],
            extra_include_paths=[str(p) for p in (ROOT / "rotary-metal", ROOT / "torch-ext", ROOT / "dev" / "include", gen)],
            extra_cflags=["-O3", "-DMETAL_KERNEL", "-DROTARY_DEV_SOURCE"],
            extra_ldflags=["-framework", "Metal", "-framework", "Foundation"],
            build_directory=str(obj),
            is_python_module=False,
            verbose=verbose,
        )
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        shutil.copy(lib or obj / f"{name}.so", out / f"{name}.abi3.so")
    for f in PKG.glob("*.py"):
        shutil.copy(f, out / f.name)
    (out / "_ops.py").write_text(
        f"import torch\nfrom . import {name}\n\nops = torch.ops.{name}\n\n\n"
        f'def add_op_namespace_prefix(op_name: str):\n    return f"{name}::{{op_name}}"\n'
    )
    meta = dict(name="rotary-metal", id=name, version=0, license="Apache-2.0", backend=dict(type="metal"))
    meta.update({"python-depends": [], "kernel-depends": []})
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    return out


def load_kernel(verbose: bool = False):
    """ROTARY_BACKEND=local uses an existing ./build, e.g. from `kernel-builder build`."""
    from kernels import get_local_kernel

    if os.environ.get("ROTARY_BACKEND") != "local":
        build(verbose)
    return get_local_kernel(ROOT)


if __name__ == "__main__":
    print("built:", build(verbose="-v" in sys.argv, _compile_here=True))
