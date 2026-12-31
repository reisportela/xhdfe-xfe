#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
STATA_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

# The qualified native Windows CPU profile has per-unit flags and requires
# an isolated output directory. Keep the generic/cross build below intact.
if [[ "${1:-}" == "--windows-cpu" ]]; then
  shift
  exec "${PYTHON:-python}" "${SCRIPT_DIR}/build-plugin-windows.py" "$@"
fi

source "${SCRIPT_DIR}/cuda-common.sh"

BUILD_DIR="${SCRIPT_DIR}/_build"
DEPS_DIR="${SCRIPT_DIR}/_deps"

EIGEN_VER="3.4.0"
EIGEN_TGZ="${DEPS_DIR}/eigen-${EIGEN_VER}.tar.gz"
EIGEN_DIR="${BUILD_DIR}/eigen-${EIGEN_VER}"

STPLUGIN_H="${DEPS_DIR}/stplugin.h"
STPLUGIN_C="${DEPS_DIR}/stplugin.c"

mkdir -p "${BUILD_DIR}" "${DEPS_DIR}"

download() {
  local url="$1"
  local out="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$out"
    return
  fi
  if command -v wget >/dev/null 2>&1; then
    wget -qO "$out" "$url"
    return
  fi
  echo "Error: neither curl nor wget is available to download $url" >&2
  exit 1
}

if [[ ! -f "${STPLUGIN_H}" ]]; then
  echo "Downloading stplugin.h..."
  download "https://www.stata.com/plugins/stplugin.h" "${STPLUGIN_H}"
fi

if [[ ! -f "${STPLUGIN_C}" ]]; then
  echo "Downloading stplugin.c..."
  download "https://www.stata.com/plugins/stplugin.c" "${STPLUGIN_C}"
fi

if [[ ! -f "${EIGEN_TGZ}" ]]; then
  echo "Downloading Eigen ${EIGEN_VER}..."
  download "https://gitlab.com/libeigen/eigen/-/archive/${EIGEN_VER}/eigen-${EIGEN_VER}.tar.gz" "${EIGEN_TGZ}"
fi

if [[ ! -f "${EIGEN_DIR}/Eigen/Dense" ]]; then
  echo "Extracting Eigen..."
  if [[ -e "${EIGEN_DIR}" ]]; then
    backup="${EIGEN_DIR}.bak.$(date +%s)"
    echo "Warning: existing Eigen directory is incomplete; moving it aside to ${backup}"
    mv "${EIGEN_DIR}" "${backup}"
  fi
  tmp_extract="${BUILD_DIR}/.eigen_extract.$$"
  mkdir -p "${tmp_extract}"
  tar -xzf "${EIGEN_TGZ}" -C "${tmp_extract}"
  mv "${tmp_extract}/eigen-${EIGEN_VER}" "${EIGEN_DIR}"
  rmdir "${tmp_extract}" 2>/dev/null || true
fi

OUT_PLUGIN="${STATA_DIR}/xhdfe.plugin"

usage() {
  cat <<'EOF'
Usage: build-plugin.sh [--windows|--linux] [--openmp|--no-openmp] [--cuda [auto|ARCH]|--cuda-arch ARCH|--cuda-archs LIST]
       build-plugin.sh --windows-cpu --out NEW_BUILD_DIR [--cxx COMPILER] [--jobs N]

Builds the Stata plugin `xhdfe.plugin` in the repository root.

Targets:
  --windows    Build a Windows (PE/DLL) plugin using mingw-w64.
  --windows-cpu  Qualified native Windows CPU/OpenMP profile, isolated output.
  --linux      Build a Linux (ELF) plugin using the native toolchain.

OpenMP:
  --openmp     Enable OpenMP (GNU runtimes are embedded on Windows).
  --no-openmp  Diagnostic serial build; forbidden when XHDFE_RELEASE_BUILD=1.

macOS OpenMP:
  XHDFE_OPENMP_ROOT     SDK root containing ARCH/include/omp.h and
                       ARCH/lib/xhdfe_libomp.dylib for each requested slice.
  XHDFE_MACOS_ARCHS     x86_64, arm64, or "x86_64 arm64" (default: both).

GPU:
  --cuda [auto|ARCH]
               Enable CUDA. With no value, or with 'auto', detect the local
               NVIDIA GPU architecture with nvidia-smi. ARCH may be 90, 9.0,
               sm_90, or a comma/space list.
  --cuda-arch ARCH
               Enable CUDA for one architecture.
  --cuda-archs LIST
               Enable CUDA for several architectures, e.g. "75,80,86,89,90".
  --no-cuda    Disable CUDA even if CUDA environment variables are set.

GPU (environment variables, still supported):
  XHDFE_ENABLE_CUDA=ON   Enable CUDA (Linux native builds only).
  XHDFE_ENABLE_CUDA=auto Auto-detect CUDA architecture with nvidia-smi.
  XHDFE_CUDA_ARCH=75     Single CUDA SM target (default: 75, minimum: 75).
  XHDFE_CUDA_ARCHS=...   CUDA SM targets for fatbin builds (comma/space/semicolon list).
                         Example: "75,80,86,89". Overrides XHDFE_CUDA_ARCH when set.
  XHDFE_ENABLE_METAL=ON  Enable Metal (macOS native builds only).
  XHDFE_FORCE_MARCH_NATIVE_WITH_CUDA=ON
                         Allow --march-native even when CUDA is enabled.
EOF
}

TARGET="${XHDFE_TARGET:-}"
OPENMP_MODE="${XHDFE_OPENMP:-}"
MARCH_NATIVE_MODE="${XHDFE_ENABLE_MARCH_NATIVE:-}"
FORCE_MARCH_NATIVE_WITH_CUDA="${XHDFE_FORCE_MARCH_NATIVE_WITH_CUDA:-}"
CUDA_MODE="${XHDFE_CUDA_MODE:-}"
CUDA_ARCH_CLI=""
CUDA_ARCHS_CLI=""
USE_METAL=0
USE_CUDA=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --windows|--win|--win64)
      TARGET="windows"
      shift
      ;;
    --linux)
      TARGET="linux"
      shift
      ;;
    --openmp)
      OPENMP_MODE="on"
      shift
      ;;
    --no-openmp)
      OPENMP_MODE="off"
      shift
      ;;
    --march-native|--native)
      MARCH_NATIVE_MODE="on"
      shift
      ;;
    --no-march-native)
      MARCH_NATIVE_MODE="off"
      shift
      ;;
    --force-march-native-with-cuda)
      FORCE_MARCH_NATIVE_WITH_CUDA="on"
      shift
      ;;
    --cuda)
      CUDA_MODE="auto"
      if [[ $# -gt 1 && "$2" != --* ]]; then
        CUDA_MODE="$2"
        shift 2
      else
        shift
      fi
      ;;
    --cuda=*)
      CUDA_MODE="${1#*=}"
      shift
      ;;
    --cuda-arch)
      [[ $# -gt 1 ]] || { echo "Error: --cuda-arch requires a value" >&2; exit 2; }
      CUDA_MODE="on"
      CUDA_ARCH_CLI="$2"
      shift 2
      ;;
    --cuda-arch=*)
      CUDA_MODE="on"
      CUDA_ARCH_CLI="${1#*=}"
      shift
      ;;
    --cuda-archs)
      [[ $# -gt 1 ]] || { echo "Error: --cuda-archs requires a value" >&2; exit 2; }
      CUDA_MODE="on"
      CUDA_ARCHS_CLI="$2"
      shift 2
      ;;
    --cuda-archs=*)
      CUDA_MODE="on"
      CUDA_ARCHS_CLI="${1#*=}"
      shift
      ;;
    --no-cuda)
      CUDA_MODE="off"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

UNAME_S="$(uname -s)"
if [[ -z "${TARGET}" ]]; then
  case "${UNAME_S}" in
    Darwin)
      TARGET="linux" # macOS builds are handled as Unix (APPLEMAC SYSTEM) below.
      ;;
    Linux)
      if [[ -n "${WSL_DISTRO_NAME:-}" ]]; then
        TARGET="windows"
      else
        TARGET="linux"
      fi
      ;;
    MINGW*|MSYS*|CYGWIN*)
      TARGET="windows"
      ;;
    *)
      TARGET="linux"
      ;;
  esac
fi

xhdfe_configure_cuda "${CUDA_MODE}" "${CUDA_ARCH_CLI}" "${CUDA_ARCHS_CLI}" "${TARGET}" "${UNAME_S}"

SYSTEM_DEF="OPUNIX"
if [[ "${UNAME_S}" == "Darwin" ]]; then
  SYSTEM_DEF="APPLEMAC"
fi

if [[ "${TARGET}" == "windows" ]]; then
  CXX="${CXX:-x86_64-w64-mingw32-g++}"
  STRIP_BIN="${STRIP_BIN:-x86_64-w64-mingw32-strip}"
  SYSTEM_DEF="STWIN32"
  if [[ -z "${OPENMP_MODE}" ]]; then
    OPENMP_MODE="on"
  fi
else
  if [[ "${UNAME_S}" == "Darwin" ]]; then
    CXX="${CXX:-clang++}"
  else
    CXX="${CXX:-g++}"
  fi
  STRIP_BIN="${STRIP_BIN:-strip}"
  if [[ -z "${OPENMP_MODE}" ]]; then
    OPENMP_MODE="on"
  fi
fi

case "$OPENMP_MODE" in
  on|auto) OPENMP_MODE="on" ;;
  off) ;;
  *) echo "Error: XHDFE_OPENMP must be on, auto, or off." >&2; exit 2 ;;
esac
if [[ "${XHDFE_RELEASE_BUILD:-0}" == 1 && "$OPENMP_MODE" != on ]]; then
  echo "Error: release plugins require OpenMP; serial builds are diagnostic only." >&2
  exit 1
fi
openmp_compile_flags=( -DHDFE_USE_OPENMP -fopenmp )
openmp_link_flags=( -fopenmp )

if ! command -v "${CXX}" >/dev/null 2>&1; then
  if [[ "${TARGET}" == "windows" ]] && command -v g++ >/dev/null 2>&1; then
    CXX="g++"
  else
    echo "Error: compiler not found: ${CXX}" >&2
    if [[ "${TARGET}" == "windows" ]]; then
      echo "Install mingw-w64 (Ubuntu/Debian): apt-get install -y g++-mingw-w64-x86-64" >&2
    fi
    exit 1
  fi
fi

# CPU tuning: keep -march=native opt-in for plugin builds.
# In practice we've seen CUDA-enabled plugin builds become unstable with -march=native on some toolchains.
if [[ -z "${MARCH_NATIVE_MODE}" ]]; then
  MARCH_NATIVE_MODE="off"
fi

link_flag="-shared"
if [[ "${UNAME_S}" == "Darwin" && "${TARGET}" != "windows" ]]; then
  link_flag="-bundle"
fi

# Windows (mingw) + strict -std=c++17 (__STRICT_ANSI__) hides the global C stdio
# macros stderr/stdin/stdout; use gnu++17 there so they are exposed. Linux/macOS
# stay on strict c++17 (bit-identical to prior builds).
if [[ "${TARGET}" == "windows" ]]; then CXX_STD="gnu++17"; else CXX_STD="c++17"; fi
common_compile_flags=( "-std=${CXX_STD}" -O3 -DNDEBUG "-DSYSTEM=${SYSTEM_DEF}" )
if [[ "${TARGET}" != "windows" ]]; then
  common_compile_flags+=( -fPIC -pthread )
  pthread_flag=( -pthread )
else
  common_compile_flags+=( -static-libgcc -static-libstdc++ )
  common_compile_flags+=( -include "${SCRIPT_DIR}/mingw_stdio_shim.h" )
  pthread_flag=()
fi
common_compile_flags+=( -I"${STATA_DIR}/include" -I"${EIGEN_DIR}" -I"${DEPS_DIR}" )
common_compile_flags+=( -ffast-math -fno-finite-math-only -funroll-loops )
if "${CXX}" -dM -E -x c++ /dev/null 2>/dev/null | grep -q '^#define __clang__ '; then
  common_compile_flags+=( -ffp-contract=off -DXHDFE_FP_CONTRACT_OFF=1 )
fi

# The direct Stata build bypasses CMake, so run the same native code-generation
# probe before producing an installable plugin. In particular, AppleClang must
# not fold the IEEE bit-level predicates under -ffast-math. Foreign Windows
# cross-builds retain the source gate exercised by the CMake/package workflow.
if [[ "${TARGET}" != "windows" ]]; then
  liveness_source="${STATA_DIR}/../tests/ieee_bits_liveness.cpp"
  liveness_bin="${BUILD_DIR}/xhdfe_ieee_bits_liveness"
  echo "Checking fast-math non-finite guard liveness..."
  "${CXX}" "${common_compile_flags[@]}" "${pthread_flag[@]}" \
    "${liveness_source}" -o "${liveness_bin}"
  "${liveness_bin}"
fi
buildinfo_cpu="portable"
if [[ "${MARCH_NATIVE_MODE}" == "on" && "${UNAME_S}" != "Darwin" && "${TARGET}" != "windows" ]]; then
  # NOTE: with CUDA-enabled plugin builds we've observed runtime instability on some toolchains.
  # Keep this opt-in only, but allow an explicit override when requested.
  if [[ ! "${XHDFE_ENABLE_CUDA:-0}" =~ ^(1|ON|on|true|yes)$ || "${FORCE_MARCH_NATIVE_WITH_CUDA}" =~ ^(1|ON|on|true|yes)$ ]]; then
    common_compile_flags+=( -march=native -mtune=native )
    buildinfo_cpu="native"
  else
    echo "Warning: ignoring --march-native because XHDFE_ENABLE_CUDA=ON. Set XHDFE_FORCE_MARCH_NATIVE_WITH_CUDA=ON to override." >&2
  fi
fi
# With the final target flags: the exact kernels assume std::fma rounds once
# and that target_mul_add() rounds a * b + c as a plain loop of this build
# does (tests/fma_liveness.cpp). A plugin built for a target where either
# fails would not compute the arithmetic that was validated.
fma_source="${STATA_DIR}/../tests/fma_liveness.cpp"
fma_bin="${BUILD_DIR}/xhdfe_fma_liveness"
fma_link_flags=()
if [[ "${TARGET}" == "windows" ]]; then
  fma_bin+=".exe"
  fma_link_flags+=( -static )
fi
echo "Checking fused multiply-add liveness..."
"${CXX}" "${common_compile_flags[@]}" "${pthread_flag[@]}" \
  "${fma_source}" ${fma_link_flags[@]+"${fma_link_flags[@]}"} -o "${fma_bin}"
if [[ "${TARGET}" == "windows" && ! "${UNAME_S}" =~ ^(MINGW|MSYS|CYGWIN) ]]; then
  echo "FMA liveness NOT_RUN: Windows target is not executable on ${UNAME_S}; .github/workflows/windows-stata-loader.yml native-loader must run this probe" >&2
elif [[ "${UNAME_S}" == "Darwin" ]]; then
  fma_archs="$(lipo -archs "${fma_bin}")"
  if [[ -z "${fma_archs//[[:space:]]/}" ]]; then
    echo "FMA liveness NOT_RUN: macOS lipo reported no executable slices" >&2
    if [[ "${XHDFE_RELEASE_BUILD:-0}" == "1" ]]; then exit 1; fi
  fi
  for arch in ${fma_archs}; do
    if ! command -v arch >/dev/null 2>&1 || ! arch -"${arch}" /usr/bin/true; then
      echo "FMA liveness NOT_RUN: macOS ${arch} execution is unavailable" >&2
      if [[ "${XHDFE_RELEASE_BUILD:-0}" == "1" ]]; then exit 1; fi
    elif arch -"${arch}" "${fma_bin}"; then
      :
    else
      fma_rc=$?
      echo "FMA liveness FAIL: macOS ${arch} slice exited ${fma_rc}" >&2
      exit "${fma_rc}"
    fi
  done
else
  "${fma_bin}"
fi

# Record the resolved host flags, not the requested mode. The source version is
# shared by the two plugins and comes from the package's CMake project.
common_compile_flags+=( "-DXHDFE_STATA_BUILD_CPU=\"${buildinfo_cpu}\"" )
if [[ -r "${STATA_DIR}/../CMakeLists.txt" ]]; then
  source_version="$(awk '/^project\(xhdfe[[:space:]]+VERSION[[:space:]]+/ {print $3; exit}' "${STATA_DIR}/../CMakeLists.txt")"
  if [[ "${source_version}" =~ ^[0-9]+\.[0-9]+\.[0-9]+(\.[0-9]+)?$ ]]; then
    common_compile_flags+=( "-DXHDFE_STATA_BUILD_VERSION=\"${source_version}\"" )
  fi
fi
common_link_flags=( "${link_flag}" )
if [[ "${TARGET}" == "windows" ]]; then
  # Stata installs G WIN64 DLLs in letter directories outside the loader search path.
  common_link_flags+=( -static "-Wl,-Map,${OUT_PLUGIN}.map" )
  if [[ "${OPENMP_MODE}" != "off" ]]; then
    printf 'EXPORTS\nomp_get_max_threads\n' > "${BUILD_DIR}/openmp-runtime.def"
    common_link_flags+=( "${BUILD_DIR}/openmp-runtime.def" )
  fi
fi
static_gnu_link_flags=()
if [[ "${TARGET}" != "windows" && "${UNAME_S}" != "Darwin" && "${XHDFE_STATIC_GNU_LIBS:-}" =~ ^(1|ON|on|true|yes)$ ]]; then
  static_libstdcxx="$("${CXX}" -print-file-name=libstdc++.a)"
  if [[ "${static_libstdcxx}" == "libstdc++.a" || ! -f "${static_libstdcxx}" ]]; then
    echo "Error: XHDFE_STATIC_GNU_LIBS=ON requires libstdc++.a. Install libstdc++-static for this compiler." >&2
    exit 1
  fi
  static_gnu_link_flags=( -static-libstdc++ -static-libgcc )
fi

stplugin_src="${STPLUGIN_C}"
srcs=( "${STATA_DIR}/src/xhdfe_plugin.cpp" )
srcs+=( "${STATA_DIR}/src/hdfe_regressor_v11.cpp" )
srcs+=( "${STATA_DIR}/src/reduced_schur_pcg.cpp" )
srcs+=( "${STATA_DIR}/src/reduced_schur_escalation.cpp" )
srcs+=( "${STATA_DIR}/src/reduced_schur_joint.cpp" )
srcs+=( "${STATA_DIR}/src/reduced_schur_runs.cpp" )
srcs+=( "${STATA_DIR}/src/auto_team_registry.cpp" )
srcs+=( "${STATA_DIR}/src/fe_absorption.cpp" )
srcs+=( "${STATA_DIR}/src/schwarz_demean.cpp" )
srcs+=( "${STATA_DIR}/src/akm_kss.cpp" )
srcs+=( "${STATA_DIR}/src/akm_projection.cpp" )
srcs+=( "${STATA_DIR}/src/ols.cpp" )
srcs+=( "${STATA_DIR}/src/iv.cpp" )

if [[ "${XHDFE_ENABLE_METAL:-0}" =~ ^(1|ON|on|true|yes)$ ]]; then
  USE_METAL=1
fi

if [[ "${XHDFE_ENABLE_CUDA:-0}" =~ ^(1|ON|on|true|yes)$ ]]; then
  USE_CUDA=1
fi

if [[ "${USE_CUDA}" -eq 1 && "${USE_METAL}" -eq 1 ]]; then
  echo "Error: XHDFE_ENABLE_CUDA and XHDFE_ENABLE_METAL cannot both be enabled." >&2
  exit 1
fi

metal_flags=()
if [[ "${USE_METAL}" -eq 1 ]]; then
  if [[ "${UNAME_S}" != "Darwin" || "${TARGET}" == "windows" ]]; then
    echo "Error: XHDFE_ENABLE_METAL=ON requires a macOS native build target." >&2
    exit 1
  fi
  srcs+=( "${STATA_DIR}/src/fe_absorption_metal.mm" )
  metal_flags+=( -DHDFE_USE_METAL -fobjc-arc -framework Metal -framework Foundation )
fi

compile_plugin() {
  local out="$1"
  shift
  local extra_flags=( "$@" )

  if [[ "${USE_CUDA}" -eq 1 ]]; then
    if [[ "${UNAME_S}" == "Darwin" ]]; then
      echo "Error: CUDA builds are not supported on macOS." >&2
      exit 1
    fi
    if [[ "${TARGET}" == "windows" ]]; then
      echo "Error: CUDA builds are only supported for native Linux targets." >&2
      exit 1
    fi
    NVCC="${NVCC:-nvcc}"
    local cuda_archs_raw="${XHDFE_CUDA_ARCHS:-${XHDFE_CUDA_ARCH:-75}}"
    cuda_archs_raw="${cuda_archs_raw//,/ }"
    cuda_archs_raw="${cuda_archs_raw//;/ }"
    local -a cuda_arch_tokens=()
    read -r -a cuda_arch_tokens <<< "${cuda_archs_raw}"
    if [[ "${#cuda_arch_tokens[@]}" -eq 0 ]]; then
      echo "Error: no CUDA architecture specified. Set XHDFE_CUDA_ARCH or XHDFE_CUDA_ARCHS." >&2
      exit 1
    fi
    local -a cuda_archs=()
    local cuda_arch=""
    local existing_arch=""
    local seen_arch=0
    for cuda_arch in "${cuda_arch_tokens[@]}"; do
      if ! [[ "${cuda_arch}" =~ ^[0-9]+$ ]]; then
        echo "Error: invalid CUDA arch '${cuda_arch}'. Use numeric SM values (e.g., 75, 80, 86, 89, 90)." >&2
        exit 1
      fi
      if [[ "${cuda_arch}" -lt 75 ]]; then
        echo "Error: CUDA arch ${cuda_arch} is < 75; minimum supported is sm_75 (T4 class)." >&2
        exit 1
      fi
      seen_arch=0
      for existing_arch in "${cuda_archs[@]}"; do
        if [[ "${existing_arch}" == "${cuda_arch}" ]]; then
          seen_arch=1
          break
        fi
      done
      if [[ "${seen_arch}" -eq 0 ]]; then
        cuda_archs+=( "${cuda_arch}" )
      fi
    done
    local highest_cuda_arch="${cuda_archs[0]}"
    for cuda_arch in "${cuda_archs[@]}"; do
      if (( cuda_arch > highest_cuda_arch )); then
        highest_cuda_arch="${cuda_arch}"
      fi
    done
    echo "CUDA SM targets: ${cuda_archs[*]} (PTX: compute_${highest_cuda_arch})"
    if ! command -v "${NVCC}" >/dev/null 2>&1; then
      echo "Error: nvcc not found; install CUDA or disable XHDFE_ENABLE_CUDA." >&2
      exit 1
    fi

    OBJ_DIR="${BUILD_DIR}/obj"
    mkdir -p "${OBJ_DIR}"
    cuda_src="${STATA_DIR}/src/fe_absorption_cuda.cu"

    build_openmp=1
    if [[ "${OPENMP_MODE}" == "off" ]]; then
      build_openmp=0
    fi

    local -a cuda_gencode_flags=()
    for cuda_arch in "${cuda_archs[@]}"; do
      cuda_gencode_flags+=( -gencode "arch=compute_${cuda_arch},code=sm_${cuda_arch}" )
    done
    cuda_gencode_flags+=( -gencode "arch=compute_${highest_cuda_arch},code=compute_${highest_cuda_arch}" )

    local buildinfo_sms
    buildinfo_sms="$(IFS=,; printf '%s' "${cuda_archs[*]}")"
    # NVCC can also take architecture options from its environment, including
    # a response file. In that case the script's explicit list is incomplete.
    local nvcc_external_flags="${NVCC_PREPEND_FLAGS:-} ${NVCC_APPEND_FLAGS:-}"
    nvcc_external_flags="${nvcc_external_flags//\'/ }"
    nvcc_external_flags="${nvcc_external_flags//\"/ }"
    if [[ "${nvcc_external_flags}" =~ (^|[[:space:]])(-arch|--gpu-architecture|-code|--gpu-code|-gencode|--generate-code|-optf|--options-file)(=|[[:space:]]|$) ]]; then
      buildinfo_sms="unrecorded"
    fi

    while true; do
      objs=()
      cxx_flags=( "${common_compile_flags[@]}" "${extra_flags[@]}" -DHDFE_USE_CUDA )
      cxx_flags+=( "-DXHDFE_STATA_BUILD_SMS=\"${buildinfo_sms}\"" )
      nvcc_flags=( -std=c++17 -O3 -DNDEBUG --expt-relaxed-constexpr -DHDFE_USE_CUDA "-DSYSTEM=${SYSTEM_DEF}" )
      nvcc_flags+=( -I"${STATA_DIR}/include" -I"${EIGEN_DIR}" -I"${DEPS_DIR}" )
      nvcc_flags+=( -Xcompiler "-fPIC" )
      # ABI consistency: Eigen's EIGEN_MAX_ALIGN_BYTES tracks the SIMD width, so a
      # -march=native (.cpp, AVX-512 -> 64) vs non-march (.cu host -> 16) mismatch
      # changes the layout of Eigen-bearing structs shared across the .cpp/.cu
      # boundary -> GPU-path SIGSEGV. Pin Eigen alignment identically in BOTH so a
      # CUDA + -march=native ("unified") plugin is ABI-safe. Harmless when -march is
      # off (both already agree); only forces the .cu host up to 64.
      cxx_flags+=( -DEIGEN_MAX_ALIGN_BYTES=64 -DEIGEN_MAX_STATIC_ALIGN_BYTES=64 )
      nvcc_flags+=( -DEIGEN_MAX_ALIGN_BYTES=64 -DEIGEN_MAX_STATIC_ALIGN_BYTES=64 )
      if [[ "${build_openmp}" -eq 1 ]]; then
        cxx_flags+=( -DHDFE_USE_OPENMP -fopenmp )
        nvcc_flags+=( -Xcompiler "-fopenmp" )
      fi
      nvcc_flags+=( "${cuda_gencode_flags[@]}" )

      # Local, explicitly compiled H100 study. The outer paired reduction is
      # tied to the code that a qualified GCC emits for the native Stata build.
      # Two system compilers are qualified, each by the SHA-256 of g++ and of
      # cc1plus: the one of the authenticated build of 2.35.1 (GCC 11.5.0-11,
      # AlmaLinux 9.7) and GCC 11.5.0-17 (AlmaLinux 9.9), qualified on 24dec2026
      # by the lockstep trajectory test recorded in
      # audit/transferencia_athena_20261224/controlador_gcc17/RESULTADO.md.
      # Any other compiler needs that test before its hashes are added.
      if [[ ${XHDFE_BUILD_READY_RESIDENT_STATA:-0} == 1 ]]; then
        local resident_include=${XHDFE_READY_RESIDENT_CUDA_INCLUDE:-}
        local resident_gcc=$(command -v "${CXX}")
        local resident_cc1=$("${CXX}" -print-prog-name=cc1plus)
        if [[ "${TARGET}" != linux || "${buildinfo_sms}" != 90 || "${build_openmp}" != 1 ||
              "${MARCH_NATIVE_MODE}" != on || ! -f "${resident_include}/cuda_runtime_api.h" ]] ||
           [[ ! $(sha256sum "${resident_gcc}" | cut -d ' ' -f1) =~ ^(e82e1d0c22315f632cb185ff62ea270b159315b398dc5fedc6bbc908590adf43|9011c2f7c962c1c72a2f0a0a4915ecf77566e9ad00e95774ac9489f747d47d4a)$ ]] ||
           [[ ! $(sha256sum "${resident_cc1}" | cut -d ' ' -f1) =~ ^(4ef7f491d406c5a3f130fbece20ba7b0afaf55c80b931ff470c80f03ab225907|33df15df1decd09d3883f15f7fca41462393f2afbd58295770df1ece08096bb1)$ ]] ||
           ! [[ " ${cxx_flags[*]} " == *" -march=native "* ]] ||
           ! "${CXX}" -march=native -Q --help=target | grep -E '^[[:space:]]*-march=[[:space:]]+sapphirerapids' >/dev/null; then
          echo "Error: the resident Ready study requires the qualified Linux GCC/OpenMP SM90 recipe" >&2
          return 1
        fi
        cxx_flags+=( -DXHDFE_READY_RESIDENT_TEST_API -I"${resident_include}" )
        # Match the private RAM4 host-side panel and periodic solver build.
        cxx_flags+=( -DXHDFE_LINUX_CYCLIC_STUDY -DXHDFE_PERIODIC_PCG_SEARCH
                     -DXHDFE_JOINT_GROUNDED_BAND -DXHDFE_JOINT_KERNEL_RIDGE )
        nvcc_flags+=( -DXHDFE_READY_RESIDENT_TEST_API )
      fi

      set +e
      obj="${OBJ_DIR}/stplugin.o"
      "${CXX}" "${cxx_flags[@]}" -x c++ -c "${stplugin_src}" -o "${obj}"
      rc=$?
      if [[ $rc -ne 0 ]]; then
        exit "$rc"
      fi
      objs+=( "${obj}" )
      srcs+=( "${STATA_DIR}/src/reduced_schur_pcg_cuda_controller.cpp" )
      for src in "${srcs[@]}"; do
        obj="${OBJ_DIR}/$(basename "${src%.*}").o"
        "${CXX}" "${cxx_flags[@]}" -c "${src}" -o "${obj}"
        rc=$?
        if [[ $rc -ne 0 ]]; then
          break
        fi
        objs+=( "${obj}" )
      done
      if [[ $rc -eq 0 ]]; then
        reduced_obj="${OBJ_DIR}/reduced_schur_pcg_cuda.o"
        "${NVCC}" "${nvcc_flags[@]}" -c "${STATA_DIR}/src/reduced_schur_pcg_cuda.cu" -o "${reduced_obj}"
        rc=$?
        if [[ $rc -eq 0 ]]; then objs+=( "${reduced_obj}" ); fi
      fi
      if [[ $rc -eq 0 && ${XHDFE_BUILD_READY_RESIDENT_STATA:-0} == 1 ]]; then
        resident_obj="${OBJ_DIR}/shadow_iteration.o"
        "${NVCC}" "${nvcc_flags[@]}" -DXHDFE_READY_MATCH_NATIVE_FP -DXHDFE_READY_MATCH_COMPILED_FOLD \
            --fmad=false --prec-div=true --prec-sqrt=true --ftz=false -Xcompiler=-ffp-contract=off \
            -c "${STATA_DIR}/src/shadow_iteration.cu" -o "${resident_obj}"
        rc=$?
        if [[ $rc -eq 0 ]]; then objs+=( "${resident_obj}" ); fi
      fi
      if [[ $rc -eq 0 ]]; then
        network_obj="${OBJ_DIR}/network_cuda.o"
        "${NVCC}" "${nvcc_flags[@]}" -c "${STATA_DIR}/src/network_cuda.cu" -o "${network_obj}"
        rc=$?
        if [[ $rc -eq 0 ]]; then objs+=( "${network_obj}" ); fi
      fi
      if [[ $rc -eq 0 ]]; then
        cuda_obj="${OBJ_DIR}/fe_absorption_cuda.o"
        "${NVCC}" "${nvcc_flags[@]}" -c "${cuda_src}" -o "${cuda_obj}"
        rc=$?
        if [[ $rc -eq 0 ]]; then
          objs+=( "${cuda_obj}" )
          akm_cuda_obj="${OBJ_DIR}/akm_kss_cuda.o"
          "${NVCC}" "${nvcc_flags[@]}" -c "${STATA_DIR}/src/akm_kss_cuda.cu" -o "${akm_cuda_obj}"
          rc=$?
        fi
        if [[ $rc -eq 0 ]]; then
          objs+=( "${akm_cuda_obj}" )
          cuda_certificate_obj="${OBJ_DIR}/fe_absorption_cuda_certificate.o"
          "${CXX}" "${cxx_flags[@]}" \
            -c "${STATA_DIR}/src/fe_absorption_cuda_certificate.cpp" \
            -o "${cuda_certificate_obj}"
          rc=$?
        fi
        if [[ $rc -eq 0 ]]; then
          objs+=( "${cuda_certificate_obj}" )
          # WP3 verifier TU (plan P1/§7.6): compiled with strict FP semantics
          # regardless of the solver flags — no fast-math, no contraction,
          # full-precision div/sqrt, no FTZ — and with the host switches
          # recorded in the object so the §15.3 gate can prove them. The bare
          # -fno-* host negations MUST come after any forwarded fast-math
          # flags (nvcc groups -Xcompiler flags before forwarded ones).
          cuda_verifier_obj="${OBJ_DIR}/fe_absorption_cuda_certificate_cu.o"
          # Unlike the CMake path, this nvcc invocation has no
          # -forward-unknown-to-host-compiler and its nvcc_flags carry no
          # fast-math for the .cu TUs, so the host flags go via -Xcompiler
          # (no ordering battle to win here) and the negations are not
          # needed; the TU's #error guard still proves the state.
          "${NVCC}" "${nvcc_flags[@]}" \
            --fmad=false --prec-div=true --prec-sqrt=true --ftz=false \
            -Xcompiler "-ffp-contract=off" \
            -Xcompiler "-frecord-gcc-switches" \
            -c "${STATA_DIR}/src/fe_absorption_cuda_certificate.cu" \
            -o "${cuda_verifier_obj}"
          rc=$?
        fi
        if [[ $rc -eq 0 ]]; then
          # §7.6/R-04 device FMA gate, fail-closed: the object must contain
          # zero fma in the verifier functions (PTX + SASS; div/sqrt
          # expansion allow-list inside the gate). cuobjdump ships with the
          # CUDA toolkit this build already requires.
          if ! bash "${STATA_DIR}/../tools/check_verifier_device_fma.sh" "${cuda_verifier_obj}"; then
            echo "Error: verifier device FMA gate failed (§7.6)" >&2
            exit 1
          fi
          objs+=( "${cuda_verifier_obj}" )
          set -e
          break
        fi
      fi
      set -e
      exit $rc
    done

    link_flags=( "${common_link_flags[@]}" -Xcompiler "-pthread" )
    if [[ "${build_openmp}" -eq 1 ]]; then
      link_flags+=( -Xcompiler "-fopenmp" )
    fi
    link_flags+=( "${cuda_gencode_flags[@]}" )
    # cuBLAS and cuSPARSE are opened on demand by src/network_cuda.cu (dlopen),
    # so the plugin does not list them as needed libraries.
    "${NVCC}" "${link_flags[@]}" "${objs[@]}" -o "${out}"
  else
    if [[ "${OPENMP_MODE}" == "on" ]]; then
      "${CXX}" "${common_compile_flags[@]}" "${common_link_flags[@]}" ${static_gnu_link_flags[@]+"${static_gnu_link_flags[@]}"} ${extra_flags[@]+"${extra_flags[@]}"} "${pthread_flag[@]}" \
        "${openmp_compile_flags[@]}" -x c++ "${stplugin_src}" -x none "${srcs[@]}" \
        "${openmp_link_flags[@]}" -o "${out}"
    else
      "${CXX}" "${common_compile_flags[@]}" "${common_link_flags[@]}" ${static_gnu_link_flags[@]+"${static_gnu_link_flags[@]}"} ${extra_flags[@]+"${extra_flags[@]}"} "${pthread_flag[@]}" \
        -x c++ "${stplugin_src}" -x none "${srcs[@]}" -o "${out}"
    fi
  fi
}

if [[ "${UNAME_S}" == "Darwin" && "${TARGET}" != "windows" ]]; then
  source "${SCRIPT_DIR}/macos-openmp.sh"
  xhdfe_macos_architectures
  echo "Building ${OUT_PLUGIN} (macOS: ${macos_archs[*]})"
  macos_slices=()
  for arch in "${macos_archs[@]}"; do
    if [[ "$arch" == x86_64 ]]; then target=x86_64-apple-macos10.12; else target=arm64-apple-macos11; fi
    xhdfe_macos_openmp_flags "$arch" "$target"
    slice="${BUILD_DIR}/xhdfe.plugin.${arch}"
    compile_plugin "$slice" -target "$target" ${metal_flags[@]+"${metal_flags[@]}"}
    macos_slices+=( "$slice" )
  done
  lipo -create -output "${OUT_PLUGIN}" "${macos_slices[@]}"
  xhdfe_macos_bundle_runtime
else
  echo "Building ${OUT_PLUGIN}"
  metal_args=()
  if (( ${#metal_flags[@]} > 0 )); then
    metal_args=( "${metal_flags[@]}" )
  fi
  if (( ${#metal_args[@]} > 0 )); then
    compile_plugin "${OUT_PLUGIN}" "${metal_args[@]}"
  else
    compile_plugin "${OUT_PLUGIN}"
  fi
fi

if command -v "${STRIP_BIN}" >/dev/null 2>&1; then
  if [[ "${UNAME_S}" == "Darwin" && "${TARGET}" != "windows" ]]; then
    "${STRIP_BIN}" -x "${OUT_PLUGIN}" || true
  else
    "${STRIP_BIN}" "${OUT_PLUGIN}" || true
  fi
fi

if [[ "${UNAME_S}" == Darwin && "${TARGET}" != windows ]]; then
  codesign --force --sign - --timestamp=none "${OUT_PLUGIN}"
  if [[ "$OPENMP_MODE" == on ]]; then
    for arch in "${macos_archs[@]}"; do
      python3 "${STATA_DIR}/../tools/validate_macos_openmp.py" inspect \
        --file "${OUT_PLUGIN}" --arch "$arch" --kind plugin
    done
  fi
fi

if [[ "${TARGET}" != "windows" && "${UNAME_S}" == "Linux" ]]; then
  if nm -D "${OUT_PLUGIN}" | grep 'U __assert_fail' >/dev/null; then
    echo "Error: ${OUT_PLUGIN} contains live assertion code; refusing artifact." >&2
    exit 1
  fi
  if [[ "${OPENMP_MODE}" == "on" ]] && ! ldd "${OUT_PLUGIN}" | grep 'libgomp' >/dev/null; then
    echo "Error: --openmp was requested but ${OUT_PLUGIN} does not link libgomp." >&2
    exit 1
  fi
fi

echo "Done: ${OUT_PLUGIN}"
