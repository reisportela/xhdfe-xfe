#!/usr/bin/env python3
"""Build the qualified Windows x64 CPU/OpenMP Stata plugin in an isolated tree."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import time


ROOT = Path(__file__).resolve().parents[2]
VERSION_PATTERN = r"^project\(xhdfe\s+VERSION\s+([0-9.]+)\s"
UNITS = (
    "stplugin", "xhdfe_plugin", "hdfe_regressor_v11", "reduced_schur_pcg",
    "reduced_schur_escalation", "reduced_schur_joint", "reduced_schur_runs",
    "auto_team_registry", "fe_absorption", "schwarz_demean", "akm_kss",
    "akm_projection", "ols", "iv",
)

# The 2.44 Windows qualification deliberately assigns these definitions
# per translation unit. In particular RAW_SCAN is private to H, and OLS
# does not receive the three later producer/preparation definitions.
OLS_DEFINES = (
    "XHDFE_PERIODIC_PCG_SEARCH", "XHDFE_JOINT_BAND_ASSEMBLY",
    "XHDFE_JOINT_DIRECT_BAND", "XHDFE_JOINT_GROUNDED_BAND",
    "XHDFE_JOINT_KERNEL_RIDGE", "XHDFE_JOINT_PERIODIC_VERIFICATION",
    "XHDFE_TIER_FUSED_GRAM", "XHDFE_TIER_RAW_STATS", "XHDFE_TIER_PRECODE",
    "XHDFE_TIER_BUFFERS", "XHDFE_SOLVE_CERT", "XHDFE_PERIODIC_RESIDUAL",
    "XHDFE_PERIODIC_AVX2", "XHDFE_PAIRED_TILES", "XHDFE_LOCAL_CLUSTER_SCORES",
)
TIER_DEFINES = (*OLS_DEFINES, "XHDFE_PERIODIC_PREP", "XHDFE_RHS_AVX2", "XHDFE_POST_ABSORB")
DEFINES = {
    "xhdfe_plugin": TIER_DEFINES,
    "hdfe_regressor_v11": (*TIER_DEFINES, "XHDFE_RAW_SCAN"),
    "reduced_schur_pcg": TIER_DEFINES,
    "reduced_schur_escalation": TIER_DEFINES,
    "reduced_schur_joint": TIER_DEFINES,
    "reduced_schur_runs": TIER_DEFINES,
    "fe_absorption": TIER_DEFINES,
    "ols": OLS_DEFINES,
}

# This arithmetic was qualified with this exact MinGW toolchain, including
# the archives which supply floating-point and OpenMP runtime functions.
# The generic build-plugin.sh --windows route supports other toolchains.
LIBRARY_HASHES = {
    "libgomp.a": "ff34eea449d478c70c404856f94bd0df96b1bf98bcb227984d5ea54e338d74d1",
    "libstdc++.a": "72aa25e42d91d16275586e3c2608dfe5bde0b7efb87b957d29d23e24d3d7ced5",
    "libgcc.a": "eee147878cceaac51791635ee920c6a518ce3c8734b7a8186f7cd67b94c7499d",
    "libdl.a": "d04d6df2457cd1e53c47b2760b47224182b31ecbae992b82f35f7109c8999d96",
}
SDK_HASHES = {
    "tools/mingw_stdio_shim.h": "9139eb53038add833c467abe2d2c9b53c8c6912419df3fe002c4d1a081523bc5",
    "tools/_deps/stplugin.c": "ab694f53e30a404bbfbe59d301a81b8bc59eeecf84bc5427eb65cbf0c5020d6d",
    "tools/_deps/stplugin.h": "0d32086bfb7a621e30ed7fefa41b351b6733bb4561da28a4c581580d62c64e8b",
    "tools/_deps/eigen-3.4.0.tar.gz": "8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72",
}
RUNTIME_TEXT = (
    "xhdfe.ado", "_xhdfe_optsettings.ado", "xhdfe_estat.ado", "xhdfe_p.ado",
    "xhdfe.sthlp", "xhdfe_examples.sthlp", "xhdfe.pkg", "stata.toc",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def qualify(compiler):
    def query(option):
        return subprocess.check_output([str(compiler), option], text=True, timeout=30).strip()

    version = query("-dumpfullversion")
    target = query("-dumpmachine")
    if version != "13.2.0" or target != "x86_64-w64-mingw32":
        raise ValueError(f"Qualified profile requires MinGW GCC 13.2.0 x86_64, got {version} {target}")
    libraries = {}
    for name, expected in LIBRARY_HASHES.items():
        path = Path(query("-print-file-name=" + name)).resolve(strict=True)
        if sha256(path) != expected:
            raise ValueError(f"Unqualified MinGW library: {path}")
        libraries[name] = path
    return {"version": version, "target": target, "identity": query("--version").splitlines()[0],
            "path": str(compiler), "libraries": {name: {"path": str(path), "sha256": LIBRARY_HASHES[name]}
                                                  for name, path in libraries.items()}}, libraries


def staged_inputs(out):
    stata = ROOT / "stata"
    sources = []
    for folder in ("src", "include"):
        sources.extend(path for path in (stata / folder).rglob("*")
                       if path.is_file() and path.suffix in (".cpp", ".hpp", ".h", ".cu", ".cuh", ".mm", ".c"))
    sources.extend(stata / name for name in (*SDK_HASHES, *RUNTIME_TEXT))
    sources.extend((ROOT / "tests/fma_liveness.cpp", ROOT / "tests/ieee_bits_liveness.cpp"))
    hashes = {}
    for path in sources:
        relative = path.relative_to(ROOT)
        data = path.read_bytes()
        if path.name != "eigen-3.4.0.tar.gz":
            # A checkout using core.autocrlf must compile the same bytes
            # as a LF checkout/source distribution.
            data = data.replace(b"\r\n", b"\n")
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        sdk_key = relative.relative_to("stata").as_posix() if relative.parts[0] == "stata" else ""
        if sdk_key in SDK_HASHES and digest != SDK_HASHES[sdk_key]:
            raise ValueError(f"Unqualified Stata SDK input: {relative}")
        hashes[relative.as_posix()] = digest
    sdk = out / "stata/tools/_deps"
    with tarfile.open(sdk / "eigen-3.4.0.tar.gz") as archive:
        archive.extractall(sdk, filter="data")
    if not (sdk / "eigen-3.4.0/Eigen/Core").is_file():
        raise FileNotFoundError("Eigen/Core")
    return hashes


def commands(out, compiler, libdl, version):
    stata = out / "stata"
    sdk = stata / "tools/_deps"
    obj = out / "objects"
    obj.mkdir()
    # Keep the exported OpenMP runtime probe, as in the generic Windows
    # Stata loader build. Fix the preferred base to the qualified PE layout.
    definition = obj / "openmp-runtime.def"
    definition.write_bytes(b"EXPORTS\nomp_get_max_threads\n")
    common = [
        compiler.as_posix(), "-std=gnu++17", "-O3", "-DNDEBUG", "-DSYSTEM=STWIN32",
        "-static-libgcc", "-static-libstdc++", "-include", (stata / "tools/mingw_stdio_shim.h").as_posix(),
        "-I" + (stata / "include").as_posix(), "-I" + (sdk / "eigen-3.4.0").as_posix(),
        "-I" + sdk.as_posix(), "-ffast-math", "-fno-finite-math-only", "-funroll-loops",
        '-DXHDFE_STATA_BUILD_CPU="portable"', f'-DXHDFE_STATA_BUILD_VERSION="{version}"',
        "-shared", "-static", "-DHDFE_USE_OPENMP", "-fopenmp",
    ]
    steps = []
    for unit in UNITS:
        prefix = [*common, *("-D" + name for name in DEFINES.get(unit, ())), "-fopenmp"]
        if unit == "stplugin":
            prefix.extend(("-x", "c++"))
            source = sdk / "stplugin.c"
        else:
            source = stata / "src" / (unit + ".cpp")
        steps.append([*prefix, "-c", source.as_posix(), "-o", (obj / (unit + ".o")).as_posix()])
    plugin = obj / "xhdfe.plugin"
    steps.append([
        *common, "-Wl,--image-base,0x1cd8b0000", "-Wl,-Map," + plugin.as_posix() + ".map",
        definition.as_posix(), *((obj / (unit + ".o")).as_posix() for unit in UNITS),
        "-lgomp", libdl.as_posix(), "-fopenmp", "-o", plugin.as_posix(),
    ])
    steps.append([compiler.with_name("strip.exe").as_posix(), plugin.as_posix()])
    probe_flags = [arg for arg in common if arg != "-shared"]
    probes = []
    for name in ("fma_liveness", "ieee_bits_liveness"):
        binary = obj / (name + ".exe")
        probes.append([*probe_flags, (out / "tests" / (name + ".cpp")).as_posix(),
                       "-o", binary.as_posix()])
        probes.append([binary.as_posix()])
    return steps, probes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New directory under the checkout's build/")
    parser.add_argument("--cxx", default="g++.exe", help="Qualified MinGW g++.exe")
    parser.add_argument("--jobs", type=int, default=2, help="Simultaneous compilations")
    args = parser.parse_args()
    out = args.out.resolve()
    if os.name != "nt":
        parser.error("Use build-plugin.sh for a generic or cross build")
    if ROOT / "build" not in out.parents or out.exists():
        parser.error("Choose a new directory within the checkout's build/")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    compiler = Path(shutil.which(args.cxx) or args.cxx).resolve(strict=True)
    for tool in ("strip.exe", "objdump.exe"):
        if not compiler.with_name(tool).is_file():
            raise FileNotFoundError(compiler.with_name(tool))
    qualification, libraries = qualify(compiler)
    match = re.search(VERSION_PATTERN, (ROOT / "CMakeLists.txt").read_text(encoding="utf-8"), re.M)
    if not match:
        raise ValueError("Missing source version in CMakeLists.txt")
    version = match.group(1)
    out.mkdir(parents=True)
    manifest = {"profile": "Windows x64 CPU/OpenMP", "version": version, "toolchain": qualification,
                "builder_sha256": sha256(Path(__file__)), "complete": False}
    start = time.monotonic()
    deadline = start + 420
    env = dict(os.environ, TEMP=str(out), TMP=str(out), TMPDIR=str(out))
    env["PATH"] = str(compiler.parent) + os.pathsep + env["PATH"]

    def run(command, name):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("420 s build limit")
        with (out / (name + ".log")).open("xb") as log:
            subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                           timeout=remaining, check=True)

    try:
        manifest["inputs_lf_sha256"] = staged_inputs(out)
        steps, probes = commands(out, compiler, libraries["libdl.a"], version)
        (out / "commands.json").write_text(json.dumps(steps, indent=2) + "\n", encoding="utf-8")
        manifest["probe_commands"] = probes
        for i, command in enumerate(probes):
            run(command, "probe_" + str(i))
        print("WINDOWS_CPU_PROBES_PASS", flush=True)

        def compile_unit(item):
            unit, command = item
            print("Compiling", unit, flush=True)
            run(command, unit)

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(compile_unit, item) for item in zip(UNITS, steps[:-2])]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
        manifest["objects_sha256"] = {unit + ".o": sha256(out / "objects" / (unit + ".o")) for unit in UNITS}
        run(steps[-2], "link")
        run(steps[-1], "strip")
        plugin = out / "objects/xhdfe.plugin"
        pe_log = out / "pe.log"
        run([compiler.with_name("objdump.exe").as_posix(), "-p", plugin.as_posix()], "pe")
        pe = pe_log.read_text(encoding="utf-8", errors="replace")
        imports = re.findall(r"DLL Name:\s*(\S+)", pe)
        if plugin.read_bytes()[:2] != b"MZ" or not imports or any(
                name.lower().startswith(("libgomp", "libstdc++", "libgcc", "libwinpthread")) for name in imports):
            raise ValueError("Unexpected Windows runtime linkage")
        for symbol in ("omp_get_max_threads", "pginit", "stata_call"):
            if not re.search(r"^\s*\[\s*\d+\]\s+" + symbol + r"\s*$", pe, re.M):
                raise ValueError(f"Missing Windows plugin export: {symbol}")
        manifest["import_dlls"] = imports
        manifest["plugin_sha256"] = sha256(plugin)
        shutil.copyfile(plugin, out / "stata/xhdfe.plugin")
        manifest["complete"] = True
        print("WINDOWS_CPU_BUILT", manifest["plugin_sha256"], out / "stata/xhdfe.plugin", flush=True)
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
