"""Compile the optional inner loops: ``python -m srxnkit.numerics.build_kernels``.

Needs pybind11 and a C++17 compiler: ``CXX``, or ``g++`` or ``c++`` on the path.
On Windows a g++ of MSYS2 (UCRT64) does, whose runtime, OpenMP's too, is put
into the module, so that it loads without the compiler's DLLs.  Where the
compiler has no OpenMP the loops run on one thread.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from contextlib import suppress
from pathlib import Path

__all__ = ["build", "compile_command"]

SOURCE = Path(__file__).with_name("kernels.cpp")
#: no two operations fused: the result is that of the Python loops, bit for bit.
#: What is left out, error numbers and traps, changes no value
FLAGS = ("-O3", "-std=c++17", "-ffp-contract=off", "-fno-math-errno", "-fno-trapping-math",
         "-fvisibility=hidden", "-Wall")


def _compiler() -> str:
    places = [os.environ.get("CXX"), shutil.which("g++"), shutil.which("c++")]
    if sys.platform == "win32":
        places.append(r"C:\msys64\ucrt64\bin\g++.exe")
    for place in places:
        found = place and shutil.which(place)
        if found:
            return found
    raise RuntimeError("no C++ compiler found; name one in the variable CXX")


def compile_command(compiler: str, target: Path, openmp: bool = True) -> list[str]:
    """The command that makes ``target`` for the Python that runs."""
    import pybind11
    include = dict.fromkeys([pybind11.get_include(), sysconfig.get_path("include"),
                             sysconfig.get_path("platinclude")])
    command = [compiler, *FLAGS, *(f"-I{p}" for p in include), str(SOURCE), "-o", str(target)]
    if openmp:
        command.append("-fopenmp")
    if sys.platform == "win32":
        library = "python{}{}.lib".format(*sys.version_info[:2])
        return [*command, "-shared", "-static", str(Path(sys.base_prefix) / "libs" / library)]
    if sys.platform == "darwin":
        return [*command, "-bundle", "-undefined", "dynamic_lookup"]
    return [*command, "-shared", "-fPIC"]


def _put_in_place(made: Path, target: Path) -> None:
    """``made`` as ``target``.  Windows lets a module that is loaded, as the one
    before is by this very package, be renamed but not replaced or removed."""
    for left in target.parent.glob("old-*" + target.name):
        with suppress(OSError):
            left.unlink()
    if target.exists():
        aside = target.with_name(f"old-{os.getpid()}-{target.name}")
        os.replace(target, aside)
        with suppress(OSError):
            aside.unlink()
    os.replace(made, target)


def build(folder: str | Path | None = None) -> Path:
    """Compile into ``folder`` (default: beside the source) and return the file."""
    compiler = _compiler()
    folder = SOURCE.parent if folder is None else Path(folder)
    target = folder / ("kernels" + sysconfig.get_config_var("EXT_SUFFIX"))
    made = target.with_name("new-" + target.name)
    env = dict(os.environ)
    env["PATH"] = str(Path(compiler).parent) + os.pathsep + env.get("PATH", "")
    said = ""
    for openmp in (True, False):
        done = subprocess.run(compile_command(compiler, made, openmp), env=env, check=False,
                              capture_output=True, text=True)
        if done.returncode == 0:
            _put_in_place(made, target)
            return target
        said = done.stderr
    raise RuntimeError(f"{compiler} did not compile {SOURCE.name}:\n{said[-4000:]}")


if __name__ == "__main__":
    print(build())
