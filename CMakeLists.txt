cmake_minimum_required(VERSION 3.16)
project(xhdfe VERSION 2.47.0.20261231 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Production artifacts are Release by default and must never inherit Eigen's
# assertion-enabled ABI merely because a stale build directory once selected
# Debug.  Diagnostic non-Release builds remain possible, but require an
# explicit opt-out and are not shippable.
option(XHDFE_ALLOW_NON_RELEASE_BUILD
       "Allow assertion-enabled diagnostic builds (never use for release artifacts)."
       OFF)
if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT XHDFE_ALLOW_NON_RELEASE_BUILD)
    if(CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_CONFIGURATION_TYPES "Release" CACHE STRING
            "Supported configurations for certifiable artifacts" FORCE)
    elseif(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
        message(FATAL_ERROR
            "xhdfe production builds require CMAKE_BUILD_TYPE=Release. "
            "Use -DXHDFE_ALLOW_NON_RELEASE_BUILD=ON only for local diagnostics.")
    endif()
    add_compile_definitions(NDEBUG)
endif()

include(FetchContent)
include(CheckCXXCompilerFlag)
include(CTest)

set(XHDFE_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

set(XHDFE_ENABLE_MARCH_NATIVE_DEFAULT ON)
if(APPLE OR WIN32)
    # Prebuilt/native-extension artifacts must not inherit the build host's
    # instruction set. Users can still opt in explicitly for a local-only build.
    set(XHDFE_ENABLE_MARCH_NATIVE_DEFAULT OFF)
endif()
option(XHDFE_ENABLE_MARCH_NATIVE "Enable -march=native optimizations when supported by the active target compiler." ${XHDFE_ENABLE_MARCH_NATIVE_DEFAULT})
option(XHDFE_BUILD_PYTHON "Build the Python bindings (pybind11)." ON)
option(XHDFE_ENABLE_CUDA "Enable CUDA backend for GPU acceleration." OFF)
option(XHDFE_ENABLE_METAL "Enable Metal backend for GPU acceleration." OFF)
option(XHDFE_REQUIRE_OPENMP
       "Require OpenMP for production builds; OFF is for local diagnostics only."
       ON)
# Test builds only: the controls of slopesolver(auto)'s hand-over (src/slope_auto.hpp) and the module's
# _slope_auto_test_hooks(), for tests/analytic_precision/slope_auto_contract.py. Never on in a production build.
option(XHDFE_SLOPE_AUTO_TEST_HOOKS "Compile the slopesolver(auto) test controls (tests only)." OFF)
set(XHDFE_GPU_BACKEND_DEFAULT "cpu" CACHE STRING "Default GPU backend (cpu|cuda|metal).")

function(xhdfe_enable_native_tuning target_name)
    if(NOT XHDFE_ENABLE_MARCH_NATIVE)
        return()
    endif()
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        return()
    endif()

    check_cxx_compiler_flag("-march=native" XHDFE_CXX_HAS_MARCH_NATIVE)
    check_cxx_compiler_flag("-mtune=native" XHDFE_CXX_HAS_MTUNE_NATIVE)

    if(XHDFE_CXX_HAS_MARCH_NATIVE)
        target_compile_options(${target_name} PRIVATE -march=native)
    else()
        message(WARNING "XHDFE_ENABLE_MARCH_NATIVE=ON, but ${CMAKE_CXX_COMPILER_ID} rejects -march=native for the active target; skipping it.")
    endif()

    if(XHDFE_CXX_HAS_MTUNE_NATIVE)
        target_compile_options(${target_name} PRIVATE -mtune=native)
    endif()
endfunction()

if(XHDFE_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT CMAKE_CUDA_COMPILER)
        message(FATAL_ERROR "XHDFE_ENABLE_CUDA=ON but no CUDA compiler was found.")
    endif()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()
    foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
        string(REGEX MATCH "^[0-9]+" arch_num "${arch}")
        if(arch_num STREQUAL "")
            message(FATAL_ERROR "Unsupported CMAKE_CUDA_ARCHITECTURES entry: ${arch}")
        endif()
        if(arch_num LESS 75)
            message(FATAL_ERROR "CUDA arch ${arch} is < 75; minimum supported is T4 class (sm_75).")
        endif()
    endforeach()
endif()
if(XHDFE_ENABLE_METAL)
    if(NOT APPLE)
        message(FATAL_ERROR "XHDFE_ENABLE_METAL=ON requires an Apple platform.")
    endif()
    enable_language(OBJCXX)
endif()

# Eigen3: pin provenance to a copy shipped inside this source tree.  The full
# checkout keeps the R-package mirror as the primary copy; Python sdists carry
# the canonical third_party tree instead of duplicating that large directory.
# Never allow find_package() to resolve an unrelated sibling checkout or host
# install.
set(_XHDFE_EIGEN_R_MIRROR "${CMAKE_CURRENT_SOURCE_DIR}/r/xhdfe/src/eigen")
set(_XHDFE_EIGEN_SDIST
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen-3.4.0")
if(EXISTS "${_XHDFE_EIGEN_R_MIRROR}/Eigen/Dense")
    set(_XHDFE_EIGEN_DEFAULT "${_XHDFE_EIGEN_R_MIRROR}")
elseif(EXISTS "${_XHDFE_EIGEN_SDIST}/Eigen/Dense")
    set(_XHDFE_EIGEN_DEFAULT "${_XHDFE_EIGEN_SDIST}")
else()
    set(_XHDFE_EIGEN_DEFAULT "${_XHDFE_EIGEN_R_MIRROR}")
endif()
set(XHDFE_EIGEN_DIR "${_XHDFE_EIGEN_DEFAULT}"
    CACHE PATH "Source-tree Eigen 3.4.0 directory")
if(NOT EXISTS "${XHDFE_EIGEN_DIR}/Eigen/Dense")
    message(FATAL_ERROR
        "Vendored Eigen is missing at ${XHDFE_EIGEN_DIR}; refusing an "
        "uncertifiable out-of-repository fallback.")
endif()
message(STATUS "Using pinned in-repository Eigen: ${XHDFE_EIGEN_DIR}")
add_library(Eigen3::Eigen INTERFACE IMPORTED)
target_include_directories(Eigen3::Eigen INTERFACE "${XHDFE_EIGEN_DIR}")

# pybind11 (optional)
if(XHDFE_BUILD_PYTHON)
    find_package(pybind11 CONFIG QUIET)
    # The bundled copy leaves pybind11_FOUND in the cache, so a second configuration of the same folder would skip it.
    if(NOT COMMAND pybind11_extension)
        if(EXISTS "${XHDFE_THIRD_PARTY_DIR}/pybind11-2.11.1/CMakeLists.txt")
            message(STATUS "pybind11 not found. Using vendored third_party/pybind11-2.11.1.")
            add_subdirectory("${XHDFE_THIRD_PARTY_DIR}/pybind11-2.11.1" "${CMAKE_BINARY_DIR}/_deps/pybind11-build" EXCLUDE_FROM_ALL)
        else()
            message(STATUS "pybind11 not found. Fetching from source...")
            FetchContent_Declare(
                pybind11
                DOWNLOAD_EXTRACT_TIMESTAMP TRUE
                URL https://github.com/pybind/pybind11/archive/refs/tags/v2.11.1.tar.gz
            )
            FetchContent_MakeAvailable(pybind11)
        endif()
    endif()
endif()

# OpenMP is mandatory by default.  The OFF mode preserves the historical
# optional lookup for local diagnostics, but is forbidden for release builds.
if(XHDFE_REQUIRE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
else()
    if(DEFINED ENV{XHDFE_RELEASE_BUILD} AND
       "$ENV{XHDFE_RELEASE_BUILD}" STREQUAL "1")
        message(FATAL_ERROR
            "XHDFE_RELEASE_BUILD=1 cannot be combined with "
            "-DXHDFE_REQUIRE_OPENMP=OFF.")
    endif()
    find_package(OpenMP COMPONENTS CXX)
    message(STATUS
        "XHDFE_REQUIRE_OPENMP=OFF: diagnostic build; OpenMP is used when "
        "found, otherwise the historical serial fallback is retained.")
endif()

# The core also uses OpenMP 3.x constructs. Detect the actual MSVC mode
# selected by the toolchain instead of assuming that /openmp is sufficient.
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND OpenMP_CXX_FOUND)
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES OpenMP::OpenMP_CXX)
    check_cxx_source_compiles([=[
        #include <omp.h>
        int main() {
            long double worst = 0;
            #pragma omp parallel for reduction(max:worst)
            for (int i = 0; i < 2; ++i) {
                if (i > worst) worst = i;
            }
            return omp_get_thread_limit() > 0 && worst == 1 ? 0 : 1;
        }
    ]=] XHDFE_MSVC_OPENMP_CORE)
    cmake_pop_check_state()
    if(NOT XHDFE_MSVC_OPENMP_CORE)
        message(FATAL_ERROR "The selected MSVC OpenMP mode must support omp_get_thread_limit and max reduction")
    endif()
endif()

# Core library (v11 implementation)
set(XHDFE_SOURCES
    src/hdfe_regressor_v11.cpp
    src/auto_team_registry.cpp
    src/fe_absorption.cpp
    src/reduced_schur_pcg.cpp
    src/reduced_schur_escalation.cpp
    src/reduced_schur_joint.cpp
    src/reduced_schur_runs.cpp
    src/schwarz_demean.cpp
    src/akm_kss.cpp
    src/akm_projection.cpp
    src/iv.cpp
    src/ols.cpp
)
if(XHDFE_ENABLE_CUDA)
    list(APPEND XHDFE_SOURCES
        src/reduced_schur_pcg_cuda_controller.cpp
        src/reduced_schur_pcg_cuda.cu
        src/network_cuda.cu
        src/fe_absorption_cuda.cu
        src/akm_kss_cuda.cu
        src/fe_absorption_cuda_certificate.cpp
        src/fe_absorption_cuda_certificate.cu)
    # WP3/P1 — verifier compile contract (plan §7.6): the certificate verifier
    # TU is built with strict FP semantics, independently of whatever the
    # solver TUs use: no fast-math, no contraction (device --fmad=false,
    # host -ffp-contract=off), full-precision div/sqrt, no FTZ. The host-side
    # pass also records its switches into .GCC.command.line so the §15.3 flag
    # gate can prove the contract from the OBJECT, fail-closed.
    # Source-level options append AFTER the target-level fast-math block, and
    # for GCC the last flag wins — so every relaxed flag the target sets is
    # explicitly negated here. The TU's own #error guard proves the negation
    # took effect (it fired when these negations were missing).
    # The host-side negations are passed BARE, not via -Xcompiler: nvcc groups
    # -Xcompiler flags BEFORE the -forward-unknown-to-host-compiler group where
    # the target's -ffast-math lands, which would put the negations first and
    # lose the last-wins battle. Bare unknown flags join the same forwarded
    # group, after the target's, so GCC sees them last. The TU's #error guard
    # is the proof this ordering holds on every future toolchain.
    set_source_files_properties(src/fe_absorption_cuda_certificate.cu
        PROPERTIES COMPILE_OPTIONS
        "--fmad=false;--prec-div=true;--prec-sqrt=true;--ftz=false;-fno-fast-math;-fno-unsafe-math-optimizations;-fno-associative-math;-fno-reciprocal-math;-fsigned-zeros;-ftrapping-math;-fno-finite-math-only;-ffp-contract=off;-frecord-gcc-switches")
    # NOTE deliberately NOT applied to the existing host certificate
    # (fe_absorption_cuda_certificate.cpp): its arithmetic feeds the public
    # abs_residual/abs_residual_rel fields and must keep byte-identical
    # codegen until the WP6 re-baseline under P2. The strict contract governs
    # the NEW dedicated verifier TUs only.
endif()
if(XHDFE_ENABLE_METAL)
    list(APPEND XHDFE_SOURCES src/fe_absorption_metal.mm)
endif()
add_library(xhdfe ${XHDFE_SOURCES})

target_include_directories(xhdfe PUBLIC include)
target_link_libraries(xhdfe PUBLIC Eigen3::Eigen)

# Some Linux Clang targets lower wide atomic operations to libatomic.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    include(CheckCXXSourceCompiles)
    include(CMakePushCheckState)
    cmake_push_check_state(RESET)
    set(_xhdfe_atomic_source [=[
        #include <atomic>
        std::atomic<long double> a{1.L};
        int main() {
            long double v = a.load();
            return a.compare_exchange_strong(v, 2.L) ? 0 : 1;
        }
    ]=])
    check_cxx_source_compiles("${_xhdfe_atomic_source}" XHDFE_ATOMIC_INLINE)
    if(NOT XHDFE_ATOMIC_INLINE)
        set(CMAKE_REQUIRED_LIBRARIES atomic)
        check_cxx_source_compiles("${_xhdfe_atomic_source}" XHDFE_ATOMIC_LIBRARY)
        if(NOT XHDFE_ATOMIC_LIBRARY)
            message(FATAL_ERROR "Clang requires a working atomic runtime")
        endif()
        target_link_libraries(xhdfe PUBLIC atomic)
    endif()
    cmake_pop_check_state()
    unset(_xhdfe_atomic_source)
endif()
target_compile_definitions(xhdfe PUBLIC HDFE_GPU_BACKEND_DEFAULT="${XHDFE_GPU_BACKEND_DEFAULT}")
if(XHDFE_SLOPE_AUTO_TEST_HOOKS)
    target_compile_definitions(xhdfe PUBLIC XHDFE_SLOPE_AUTO_TEST_HOOKS)
endif()
if(MSVC)
    target_compile_options(xhdfe PRIVATE /bigobj)
elseif(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(xhdfe PRIVATE -Wa,-mbig-obj)
endif()

if(XHDFE_ENABLE_CUDA)
    target_compile_definitions(xhdfe PUBLIC HDFE_USE_CUDA)
    target_compile_options(xhdfe PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # src/network_cuda.cu opens cuBLAS and cuSPARSE on demand (dlopen), so
        # the artefacts do not list them as needed libraries. Their directories
        # stay on the build run path of the targets defined below, where linking
        # them used to put them, so that the same files are found.
        set(_xhdfe_cuda_math_rpath "")
        foreach(_xhdfe_cuda_lib IN ITEMS cublas cublasLt cusparse nvJitLink)
            if(TARGET CUDA::${_xhdfe_cuda_lib})
                get_target_property(_xhdfe_cuda_lib_path CUDA::${_xhdfe_cuda_lib} IMPORTED_LOCATION)
                if(_xhdfe_cuda_lib_path)
                    get_filename_component(_xhdfe_cuda_lib_dir "${_xhdfe_cuda_lib_path}" DIRECTORY)
                    list(APPEND _xhdfe_cuda_math_rpath "${_xhdfe_cuda_lib_dir}")
                endif()
            endif()
        endforeach()
        list(REMOVE_DUPLICATES _xhdfe_cuda_math_rpath)
        list(APPEND CMAKE_BUILD_RPATH ${_xhdfe_cuda_math_rpath})
    else()
        target_link_libraries(xhdfe PRIVATE CUDA::cublas CUDA::cusparse)
    endif()
endif()
if(XHDFE_ENABLE_METAL)
    target_compile_definitions(xhdfe PUBLIC HDFE_USE_METAL)
    target_compile_options(xhdfe PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
    target_link_libraries(xhdfe PUBLIC "-framework Metal" "-framework Foundation")
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(xhdfe PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(xhdfe PUBLIC HDFE_USE_OPENMP)
    if(XHDFE_ENABLE_CUDA)
        # OpenMP's imported CXX target does not forward compile flags to nvcc.
        separate_arguments(_xhdfe_cuda_host_openmp_flags NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
        foreach(_xhdfe_omp_flag IN LISTS _xhdfe_cuda_host_openmp_flags)
            if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
                target_compile_options(xhdfe PRIVATE
                    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_xhdfe_omp_flag}>")
            else()
                target_compile_options(xhdfe PRIVATE
                    "$<$<COMPILE_LANGUAGE:CUDA>:${_xhdfe_omp_flag}>")
            endif()
        endforeach()
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    xhdfe_enable_native_tuning(xhdfe)
    target_compile_options(xhdfe PRIVATE
        -O3
        -ffast-math
        -fno-finite-math-only
        -funroll-loops
        -ftree-vectorize
        -fomit-frame-pointer
        -fno-signed-zeros
        -fno-trapping-math
        -fassociative-math
        -freciprocal-math
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(xhdfe PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
        target_compile_definitions(xhdfe PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:XHDFE_FP_CONTRACT_OFF=1>")
    endif()

    # Non-finite guards in the fast-math translation units must remain live
    # in the exact production compilation mode. The portable source gate
    # prevents raw std/Eigen predicates from returning. Native builds also run
    # a code-generation probe; cross builds retain the source gate without
    # attempting to execute a foreign binary.
    if(CMAKE_CROSSCOMPILING)
        message(WARNING "FMA liveness NOT_RUN: the cross-compiled target cannot be executed here")
        if(XHDFE_RELEASE_BUILD OR "$ENV{XHDFE_RELEASE_BUILD}" STREQUAL "1")
            message(FATAL_ERROR "A release cannot skip FMA liveness on a cross-compiled target")
        endif()
        add_custom_target(xhdfe_nonfinite_guard
            COMMAND ${CMAKE_COMMAND} -P
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_no_raw_isfinite.cmake
            COMMENT "fast-math non-finite source guard"
            VERBATIM)
    else()
        add_executable(xhdfe_ieee_bits_liveness EXCLUDE_FROM_ALL
            tests/ieee_bits_liveness.cpp)
        target_include_directories(xhdfe_ieee_bits_liveness PRIVATE include)
        target_link_libraries(xhdfe_ieee_bits_liveness PRIVATE Eigen3::Eigen)
        xhdfe_enable_native_tuning(xhdfe_ieee_bits_liveness)
        target_compile_options(xhdfe_ieee_bits_liveness PRIVATE
            -O3
            -ffast-math
            -fno-finite-math-only
            -funroll-loops
            -ftree-vectorize
            -fomit-frame-pointer
            -fno-signed-zeros
            -fno-trapping-math
            -fassociative-math
            -freciprocal-math
        )
        # The exact kernels assume std::fma rounds once and that
        # target_mul_add() rounds a * b + c as a plain loop of this build
        # does (tests/fma_liveness.cpp); a toolchain or target where either
        # fails is not the arithmetic that was validated.
        add_executable(xhdfe_fma_liveness EXCLUDE_FROM_ALL
            tests/fma_liveness.cpp)
        target_include_directories(xhdfe_fma_liveness PRIVATE include)
        xhdfe_enable_native_tuning(xhdfe_fma_liveness)
        target_compile_options(xhdfe_fma_liveness PRIVATE
            -O3
            -ffast-math
            -fno-finite-math-only
            -funroll-loops
            -ftree-vectorize
            -fomit-frame-pointer
            -fno-signed-zeros
            -fno-trapping-math
            -fassociative-math
            -freciprocal-math
        )
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(xhdfe_fma_liveness PRIVATE -ffp-contract=off)
            target_compile_definitions(xhdfe_fma_liveness PRIVATE XHDFE_FP_CONTRACT_OFF=1)
        endif()
        add_custom_target(xhdfe_nonfinite_guard
            COMMAND ${CMAKE_COMMAND} -P
                ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_no_raw_isfinite.cmake
            COMMAND $<TARGET_FILE:xhdfe_ieee_bits_liveness>
            COMMAND $<TARGET_FILE:xhdfe_fma_liveness>
            DEPENDS xhdfe_ieee_bits_liveness xhdfe_fma_liveness
            COMMENT "fast-math non-finite guard and fused multiply-add liveness gate"
            VERBATIM)
        if(BUILD_TESTING)
            add_test(NAME xhdfe_ieee_bits_liveness
                     COMMAND $<TARGET_FILE:xhdfe_ieee_bits_liveness>)
            add_test(NAME xhdfe_fma_liveness
                     COMMAND $<TARGET_FILE:xhdfe_fma_liveness>)
        endif()
    endif()
    add_dependencies(xhdfe xhdfe_nonfinite_guard)
else()
    message(WARNING "FMA liveness NOT_RUN: unsupported C++ compiler ${CMAKE_CXX_COMPILER_ID}")
    if(XHDFE_RELEASE_BUILD OR "$ENV{XHDFE_RELEASE_BUILD}" STREQUAL "1")
        message(FATAL_ERROR "A release requires an executable FMA liveness gate")
    endif()
endif()

if(BUILD_TESTING)
    foreach(_reduced_contract IN ITEMS memory_index controller)
        set(_target xhdfe_reduced_cuda_${_reduced_contract}_contract)
        add_executable(${_target} tests/reduced_cuda_${_reduced_contract}_contract.cpp)
        target_include_directories(${_target} PRIVATE src)
        target_link_libraries(${_target} PRIVATE xhdfe)
        # The controller parity test uses a CPU operator and needs no device.
        target_compile_definitions(${_target} PRIVATE HDFE_USE_CUDA)
        xhdfe_enable_native_tuning(${_target})
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(${_target} PRIVATE -O3 -ffast-math
                -fno-finite-math-only -funroll-loops -ftree-vectorize
                -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
                -fassociative-math -freciprocal-math)
        endif()
        add_test(NAME ${_target} COMMAND $<TARGET_FILE:${_target}>)
    endforeach()
    # perf/fora-iteracoes-20261206, candidate 2 (7dec2026): run_ols_fast_from_xtx_moments repeats the prelude of
    # run_ols_fast_from_xtx; on the same inputs both take the same branch (origin shift, wide normal equations, the
    # normal one) and leave the same bits (tests/ols_moments_prelude_unit.cpp), with the production flags.
    add_executable(xhdfe_ols_moments_prelude_unit tests/ols_moments_prelude_unit.cpp)
    target_include_directories(xhdfe_ols_moments_prelude_unit PRIVATE src)
    target_link_libraries(xhdfe_ols_moments_prelude_unit PRIVATE xhdfe)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_ols_moments_prelude_unit PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_ols_moments_prelude_unit)
        target_compile_options(xhdfe_ols_moments_prelude_unit PRIVATE -O3 -ffast-math
            -fno-finite-math-only -funroll-loops -ftree-vectorize
            -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
            -fassociative-math -freciprocal-math)
    endif()
    add_test(NAME xhdfe_ols_moments_prelude_unit COMMAND $<TARGET_FILE:xhdfe_ols_moments_prelude_unit>)
    # 27dec2026: large means without absorbed effects, the constant with several ways of clustering, an omitted column
    # beside the retained ones, and ssc_t_df with importance weights (tests/centred_rank_iweight_contract.cpp).
    add_executable(xhdfe_centred_rank_iweight_contract tests/centred_rank_iweight_contract.cpp)
    target_link_libraries(xhdfe_centred_rank_iweight_contract PRIVATE xhdfe)
    xhdfe_enable_native_tuning(xhdfe_centred_rank_iweight_contract)
    add_test(NAME xhdfe_centred_rank_iweight_contract COMMAND $<TARGET_FILE:xhdfe_centred_rank_iweight_contract>)
    set_tests_properties(xhdfe_centred_rank_iweight_contract PROPERTIES ENVIRONMENT
        "XHDFE_GPU_BACKEND=cpu;XHDFE_ABSORPTION_CACHE_MODE=off;XHDFE_FE_STRUCTURE_MODE=off;XHDFE_MOBILITY_MODE=off")
    foreach(_ssor_test IN ITEMS ssor_calendar ssor_orthogonal)
        add_executable(xhdfe_${_ssor_test} tests/${_ssor_test}.cpp)
        target_link_libraries(xhdfe_${_ssor_test} PRIVATE xhdfe)
        xhdfe_enable_native_tuning(xhdfe_${_ssor_test})
        add_test(NAME xhdfe_${_ssor_test} COMMAND $<TARGET_FILE:xhdfe_${_ssor_test}>)
    endforeach()
    add_executable(xhdfe_shared_slope_savefe_contract tests/shared_slope_savefe_contract.cpp)
    target_link_libraries(xhdfe_shared_slope_savefe_contract PRIVATE xhdfe)
    # Match the library's native tuning so Eigen uses the same alignment in both targets.
    xhdfe_enable_native_tuning(xhdfe_shared_slope_savefe_contract)
    add_test(NAME xhdfe_shared_slope_savefe_contract COMMAND $<TARGET_FILE:xhdfe_shared_slope_savefe_contract>)
    set_tests_properties(xhdfe_shared_slope_savefe_contract PROPERTIES ENVIRONMENT
        "XHDFE_GPU_BACKEND=cpu;XHDFE_ABSORPTION_CACHE_MODE=off;XHDFE_FE_STRUCTURE_MODE=off;XHDFE_MOBILITY_MODE=off")
    add_executable(xhdfe_joint_effect_slope_contract tests/joint_effect_slope_contract.cpp)
    target_link_libraries(xhdfe_joint_effect_slope_contract PRIVATE xhdfe)
    xhdfe_enable_native_tuning(xhdfe_joint_effect_slope_contract)
    add_test(NAME xhdfe_joint_effect_slope_contract COMMAND $<TARGET_FILE:xhdfe_joint_effect_slope_contract>)
    set_tests_properties(xhdfe_joint_effect_slope_contract PROPERTIES ENVIRONMENT
        "XHDFE_GPU_BACKEND=cpu;XHDFE_ABSORPTION_CACHE_MODE=off;XHDFE_FE_STRUCTURE_MODE=off;XHDFE_MOBILITY_MODE=off")
    # 28dec2026: the total about the mean of a grouped fit whose regressors, and not its effects, contain the constant.
    add_executable(xhdfe_regressor_span_contract tests/regressor_span_contract.cpp)
    target_link_libraries(xhdfe_regressor_span_contract PRIVATE xhdfe)
    xhdfe_enable_native_tuning(xhdfe_regressor_span_contract)
    add_test(NAME xhdfe_regressor_span_contract COMMAND $<TARGET_FILE:xhdfe_regressor_span_contract>)
    set_tests_properties(xhdfe_regressor_span_contract PROPERTIES ENVIRONMENT
        "XHDFE_GPU_BACKEND=cpu;XHDFE_ABSORPTION_CACHE_MODE=off;XHDFE_FE_STRUCTURE_MODE=off;XHDFE_MOBILITY_MODE=off")
    add_executable(xhdfe_akm_simulation_contract tests/akm_simulation_contract.cpp)
    target_link_libraries(xhdfe_akm_simulation_contract PRIVATE xhdfe)
    # Match the library's native tuning so Eigen uses the same alignment in both targets.
    xhdfe_enable_native_tuning(xhdfe_akm_simulation_contract)
    foreach(_case IN ITEMS se_count trace_count se_nonfinite akm_id graph_id gelbach_missing)
        add_test(NAME xhdfe_akm_${_case}
                 COMMAND $<TARGET_FILE:xhdfe_akm_simulation_contract> ${_case})
        set_tests_properties(xhdfe_akm_${_case} PROPERTIES ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
    endforeach()
    # Point 19 (17nov2026): the reduced tier's sum of the remaining levels, formed in 64
    # bits before anything reads it (build_geometry). Header-level; the signed-overflow
    # sanitizer in trap mode (no sanitizer runtime needed) stops the test on any int sum
    # that overflows, on top of the production flags.
    add_executable(xhdfe_reduced_pcg_level_sum_contract tests/reduced_pcg_level_sum_contract.cpp
                   src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp)
    target_include_directories(xhdfe_reduced_pcg_level_sum_contract PRIVATE src)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_reduced_pcg_level_sum_contract PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_reduced_pcg_level_sum_contract)
        target_compile_options(xhdfe_reduced_pcg_level_sum_contract PRIVATE -O3 -ffast-math
            -fno-finite-math-only -funroll-loops -ftree-vectorize
            -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
            -fassociative-math -freciprocal-math
            -fsanitize=signed-integer-overflow -fno-sanitize-recover=all
            -fsanitize-undefined-trap-on-error)
        target_link_options(xhdfe_reduced_pcg_level_sum_contract PRIVATE
            -fsanitize=signed-integer-overflow -fno-sanitize-recover=all
            -fsanitize-undefined-trap-on-error)
    endif()
    add_test(NAME xhdfe_reduced_pcg_level_sum_contract
             COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_level_sum_contract>)
    # S1 (perf/joint-factor-20261130): the joint factor's probe and continuation on P2a's synthetic systems,
    # against exact least squares (tests/reduced_pcg_joint_unit.cpp), with the production flags.
    add_executable(xhdfe_reduced_pcg_joint_unit tests/reduced_pcg_joint_unit.cpp src/reduced_schur_escalation.cpp
                   src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp)
    target_include_directories(xhdfe_reduced_pcg_joint_unit PRIVATE src include tests)
    target_link_libraries(xhdfe_reduced_pcg_joint_unit PRIVATE Eigen3::Eigen)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_reduced_pcg_joint_unit PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_reduced_pcg_joint_unit)
        target_compile_options(xhdfe_reduced_pcg_joint_unit PRIVATE -O3 -ffast-math
            -fno-finite-math-only -funroll-loops -ftree-vectorize
            -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
            -fassociative-math -freciprocal-math)
    endif()
    add_test(NAME xhdfe_reduced_pcg_joint_unit COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_joint_unit>)
    # The joint factor by blocks (24dec2026): the columns of the short effects (src/reduced_schur_short.hpp) against the
    # general passes, and the factorisation of the dense nodes (src/reduced_schur_border.hpp) against Eigen's, on teams of 1
    # to 8 (tests/reduced_pcg_short_unit.cpp, tests/reduced_pcg_border_unit.cpp), with the production flags.
    foreach(_blocks_unit IN ITEMS reduced_pcg_short_unit reduced_pcg_border_unit)
        add_executable(xhdfe_${_blocks_unit} tests/${_blocks_unit}.cpp src/reduced_schur_escalation.cpp
                       src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp)
        target_include_directories(xhdfe_${_blocks_unit} PRIVATE src include tests)
        target_link_libraries(xhdfe_${_blocks_unit} PRIVATE Eigen3::Eigen)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(xhdfe_${_blocks_unit} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            xhdfe_enable_native_tuning(xhdfe_${_blocks_unit})
            target_compile_options(xhdfe_${_blocks_unit} PRIVATE -O3 -ffast-math
                -fno-finite-math-only -funroll-loops -ftree-vectorize
                -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
                -fassociative-math -freciprocal-math)
        endif()
        add_test(NAME xhdfe_${_blocks_unit} COMMAND $<TARGET_FILE:xhdfe_${_blocks_unit}>)
    endforeach()
    # The tier with weights (24dec2026, src/reduced_schur_weighted.hpp): the diagonal, the operator and the scaled matrix of
    # the joint factor against exact integer sums, the solution against its normal equations, and integer weights
    # against repeated rows (tests/reduced_pcg_weights_unit.cpp), with the production flags.
    add_executable(xhdfe_reduced_pcg_weights_unit tests/reduced_pcg_weights_unit.cpp src/reduced_schur_escalation.cpp
                   src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp)
    target_include_directories(xhdfe_reduced_pcg_weights_unit PRIVATE src include)
    target_link_libraries(xhdfe_reduced_pcg_weights_unit PRIVATE Eigen3::Eigen)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_reduced_pcg_weights_unit PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_reduced_pcg_weights_unit)
        target_compile_options(xhdfe_reduced_pcg_weights_unit PRIVATE -O3 -ffast-math
            -fno-finite-math-only -funroll-loops -ftree-vectorize
            -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
            -fassociative-math -freciprocal-math)
    endif()
    add_test(NAME xhdfe_reduced_pcg_weights_unit COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_weights_unit>)
    # Package F, hypothesis 1 (15dec2026): the employment runs and the product through them (src/reduced_schur_runs.hpp)
    # against the explicit product by observation and the cell product, and the recurrence with the runs product
    # (rp::solve with Config::runs), with the production flags and the signed-overflow sanitizer in trap mode.
    add_executable(xhdfe_reduced_pcg_runs_unit tests/reduced_pcg_runs_unit.cpp src/reduced_schur_escalation.cpp
                   src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp)
    target_include_directories(xhdfe_reduced_pcg_runs_unit PRIVATE src include tests)
    target_link_libraries(xhdfe_reduced_pcg_runs_unit PRIVATE Eigen3::Eigen)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_reduced_pcg_runs_unit PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_reduced_pcg_runs_unit)
        target_compile_options(xhdfe_reduced_pcg_runs_unit PRIVATE -O3 -ffast-math
            -fno-finite-math-only -funroll-loops -ftree-vectorize
            -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
            -fassociative-math -freciprocal-math
            -fsanitize=signed-integer-overflow -fno-sanitize-recover=all
            -fsanitize-undefined-trap-on-error)
        target_link_options(xhdfe_reduced_pcg_runs_unit PRIVATE
            -fsanitize=signed-integer-overflow -fno-sanitize-recover=all
            -fsanitize-undefined-trap-on-error)
    endif()
    add_test(NAME xhdfe_reduced_pcg_runs_unit COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_runs_unit>)
    # P1 (pacote/2410-20261207): the gate with prices at the values admission of the joint factor's build
    # (src/reduced_schur_escalation.cpp, BuildContext::run), on P2a's synthetic systems, with the product's prices and
    # without them (tests/reduced_pcg_price_gate_unit.cpp), with the production flags and the library's OpenMP
    # definition (its teams of 8).
    add_executable(xhdfe_reduced_pcg_price_gate_unit tests/reduced_pcg_price_gate_unit.cpp
                   src/reduced_schur_escalation.cpp src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp)
    target_include_directories(xhdfe_reduced_pcg_price_gate_unit PRIVATE src include tests)
    target_link_libraries(xhdfe_reduced_pcg_price_gate_unit PRIVATE Eigen3::Eigen)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_reduced_pcg_price_gate_unit PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(xhdfe_reduced_pcg_price_gate_unit PRIVATE HDFE_USE_OPENMP)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_reduced_pcg_price_gate_unit)
        target_compile_options(xhdfe_reduced_pcg_price_gate_unit PRIVATE -O3 -ffast-math
            -fno-finite-math-only -funroll-loops -ftree-vectorize
            -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
            -fassociative-math -freciprocal-math)
    endif()
    add_test(NAME xhdfe_reduced_pcg_price_gate_unit COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_price_gate_unit>)
    # G7 stage 3 (perf/g7-auto-20261206): slopesolver(auto)'s trigger rule (src/slope_auto.hpp) replayed on the
    # update_error readings of the four G7 cells (tests/fixtures/slope_auto_trigger_g7.txt, from the trace of
    # Verifications/g7_declives_20261205/etapa3/traco_01): every decision, h and q as recorded there, with the
    # production flags.
    add_executable(xhdfe_slope_auto_trigger_unit tests/slope_auto_trigger_unit.cpp)
    target_include_directories(xhdfe_slope_auto_trigger_unit PRIVATE src include)
    target_link_libraries(xhdfe_slope_auto_trigger_unit PRIVATE Eigen3::Eigen)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_slope_auto_trigger_unit)
        target_compile_options(xhdfe_slope_auto_trigger_unit PRIVATE -O3 -ffast-math
            -fno-finite-math-only -funroll-loops -ftree-vectorize
            -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
            -fassociative-math -freciprocal-math)
    endif()
    add_test(NAME xhdfe_slope_auto_trigger_unit COMMAND $<TARGET_FILE:xhdfe_slope_auto_trigger_unit>
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/slope_auto_trigger_g7.txt)
    # G1 (perf/g1-joint-values-20261204): the joint factor's values pass on the fit's team against the serial
    # assembly, bit for bit, with reduced teams, injected reservation failures, the fallback inside an active
    # region, the switch and a negative control (tests/reduced_pcg_values_team_unit.cpp), with the production
    # flags. POSIX hosts: the switch and the thread limit run in spawned children.
    if(NOT WIN32)
        add_executable(xhdfe_reduced_pcg_values_team_unit tests/reduced_pcg_values_team_unit.cpp
                       src/reduced_schur_escalation.cpp)
        target_include_directories(xhdfe_reduced_pcg_values_team_unit PRIVATE src include tests)
        target_link_libraries(xhdfe_reduced_pcg_values_team_unit PRIVATE Eigen3::Eigen)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(xhdfe_reduced_pcg_values_team_unit PRIVATE OpenMP::OpenMP_CXX)
            # The observer behind threads_used reads the team only in OpenMP builds.
            target_compile_definitions(xhdfe_reduced_pcg_values_team_unit PRIVATE HDFE_USE_OPENMP)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            xhdfe_enable_native_tuning(xhdfe_reduced_pcg_values_team_unit)
            target_compile_options(xhdfe_reduced_pcg_values_team_unit PRIVATE -O3 -ffast-math
                -fno-finite-math-only -funroll-loops -ftree-vectorize
                -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
                -fassociative-math -freciprocal-math)
        endif()
        add_test(NAME xhdfe_reduced_pcg_values_team_unit COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_values_team_unit>)
    endif()
    # G2 (perf/g2-probe-pattern-20261206): the joint factor's probe and pattern on the fit's team against a frozen
    # copy of the serial passes of f8bef61b2 and against the serial path, vector by vector, with teams of 1 to 48,
    # reduced teams, injected reservation failures, short rooms, the fallback inside an active region, the decisions
    # of the build at the admission boundaries, the switches and the negative controls
    # (tests/reduced_pcg_probe_pattern_team_unit.cpp), with the production flags. Its copy of the engine is compiled
    # with XHDFE_JOINT_TEAM_TEST_HOOKS (the negative controls), which no production build defines. POSIX hosts: the
    # switches and the thread limit run in spawned children.
    if(NOT WIN32)
        add_executable(xhdfe_reduced_pcg_probe_pattern_team_unit tests/reduced_pcg_probe_pattern_team_unit.cpp
                       src/reduced_schur_escalation.cpp)
        target_include_directories(xhdfe_reduced_pcg_probe_pattern_team_unit PRIVATE src include tests)
        target_link_libraries(xhdfe_reduced_pcg_probe_pattern_team_unit PRIVATE Eigen3::Eigen)
        target_compile_definitions(xhdfe_reduced_pcg_probe_pattern_team_unit PRIVATE XHDFE_JOINT_TEAM_TEST_HOOKS)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(xhdfe_reduced_pcg_probe_pattern_team_unit PRIVATE OpenMP::OpenMP_CXX)
            # The observer behind threads_used reads the team only in OpenMP builds.
            target_compile_definitions(xhdfe_reduced_pcg_probe_pattern_team_unit PRIVATE HDFE_USE_OPENMP)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            xhdfe_enable_native_tuning(xhdfe_reduced_pcg_probe_pattern_team_unit)
            target_compile_options(xhdfe_reduced_pcg_probe_pattern_team_unit PRIVATE -O3 -ffast-math
                -fno-finite-math-only -funroll-loops -ftree-vectorize
                -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
                -fassociative-math -freciprocal-math)
        endif()
        add_test(NAME xhdfe_reduced_pcg_probe_pattern_team_unit
                 COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_probe_pattern_team_unit>)
    endif()
    # Package T (16dec2026): unit tests that no launcher ran, each built as its header documents. The arithmetic of
    # the degrees-of-freedom caller and the row blocks of the components' pass, header-level, with the signed-overflow
    # sanitizer in trap mode (an overflow stops the test).
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        foreach(_t_unit IN ITEMS dof_arithmetic_unit dof_team_blocks_unit)
            add_executable(xhdfe_${_t_unit} tests/${_t_unit}.cpp)
            target_include_directories(xhdfe_${_t_unit} PRIVATE src include)
            target_compile_options(xhdfe_${_t_unit} PRIVATE -O2
                -fsanitize=signed-integer-overflow -fno-sanitize-recover=all -fsanitize-undefined-trap-on-error)
            target_link_options(xhdfe_${_t_unit} PRIVATE
                -fsanitize=signed-integer-overflow -fno-sanitize-recover=all -fsanitize-undefined-trap-on-error)
            add_test(NAME xhdfe_${_t_unit} COMMAND $<TARGET_FILE:xhdfe_${_t_unit}>)
        endforeach()
    endif()
    # The sparse ranking (src/sparse_rank.hpp) against verbatim copies of the serial branches, the certificate's shared
    # coding of phase 2, and the connectivity proof of the degrees of freedom against an independent breadth-first
    # search: header-level, on teams of 1 to 48 where the test has them.
    foreach(_t_unit IN ITEMS sparse_rank_unit shared_fe_coding_unit dof_connected_prefix_unit)
        add_executable(xhdfe_${_t_unit} tests/${_t_unit}.cpp)
        target_include_directories(xhdfe_${_t_unit} PRIVATE src include)
        target_link_libraries(xhdfe_${_t_unit} PRIVATE Eigen3::Eigen)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(xhdfe_${_t_unit} PRIVATE OpenMP::OpenMP_CXX)
            target_compile_definitions(xhdfe_${_t_unit} PRIVATE HDFE_USE_OPENMP)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            target_compile_options(xhdfe_${_t_unit} PRIVATE -O2)
        endif()
        add_test(NAME xhdfe_${_t_unit} COMMAND $<TARGET_FILE:xhdfe_${_t_unit}>)
    endforeach()
    # The codes of a wide identifier column (stata/src/xhdfe_wide_id_rank.hpp) against a literal copy of the plugin's
    # reader, on 1 to 48 threads, with the plugin's flags.
    add_executable(xhdfe_wide_id_rank_unit tests/wide_id_rank_unit.cpp)
    find_package(Threads REQUIRED)
    target_link_libraries(xhdfe_wide_id_rank_unit PRIVATE Threads::Threads)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_wide_id_rank_unit PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(xhdfe_wide_id_rank_unit PRIVATE HDFE_USE_OPENMP)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_wide_id_rank_unit)
        target_compile_options(xhdfe_wide_id_rank_unit PRIVATE -O3 -DNDEBUG -ffast-math -fno-finite-math-only
            -funroll-loops)
    endif()
    add_test(NAME xhdfe_wide_id_rank_unit COMMAND $<TARGET_FILE:xhdfe_wide_id_rank_unit>)
    # C1. Compare the private RHS tables, reduction and statistics in both
    # native and portable builds. An unavailable target is an explicit skip.
    add_executable(xhdfe_reduced_rhs_groups_unit tests/reduced_rhs_groups_unit.cpp)
    target_include_directories(xhdfe_reduced_rhs_groups_unit PRIVATE src include)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(xhdfe_reduced_rhs_groups_unit PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_reduced_rhs_groups_unit)
        target_compile_options(xhdfe_reduced_rhs_groups_unit PRIVATE -O3 -DNDEBUG -ffast-math
            -fno-finite-math-only -funroll-loops)
    endif()
    add_test(NAME xhdfe_reduced_rhs_groups_unit COMMAND $<TARGET_FILE:xhdfe_reduced_rhs_groups_unit>)
    set_tests_properties(xhdfe_reduced_rhs_groups_unit PROPERTIES SKIP_RETURN_CODE 77)
    # The reduced-system kernel (src/reduced_schur_pcg.hpp) against a dense long-double oracle, its D10 stopping
    # rule, and the allocations and the coarse repetition of its finer blocks, with the sources solve() reaches
    # (src/reduced_schur_joint.cpp, src/reduced_schur_runs.cpp). They were written for the reference build (GCC with
    # -march=native; the kernel's unit test takes about two minutes on 48 threads) and the allocation contracts
    # replace operator new: on that build only, not on the portable build of the public CI. The coarse repetition's
    # contract returns 77 when the host cannot run a check (never a PASS).
    foreach(_t_unit IN ITEMS reduced_schur_pcg_unit reduced_pcg_chat_stop_unit reduced_pcg_fine_alloc_contract
            reduced_pcg_fine_retry_contract)
        if(NOT (CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND XHDFE_ENABLE_MARCH_NATIVE AND UNIX))
            continue()
        endif()
        add_executable(xhdfe_${_t_unit} tests/${_t_unit}.cpp src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp)
        target_include_directories(xhdfe_${_t_unit} PRIVATE src include)
        target_link_libraries(xhdfe_${_t_unit} PRIVATE Eigen3::Eigen)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(xhdfe_${_t_unit} PRIVATE OpenMP::OpenMP_CXX)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            xhdfe_enable_native_tuning(xhdfe_${_t_unit})
            if(_t_unit MATCHES "^reduced_pcg_fine_")
                target_compile_options(xhdfe_${_t_unit} PRIVATE -O2)
            else()
                target_compile_options(xhdfe_${_t_unit} PRIVATE -O3 -DNDEBUG -ffast-math
                    -fno-finite-math-only -funroll-loops -ftree-vectorize
                    -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math
                    -fassociative-math -freciprocal-math)
            endif()
        endif()
        add_test(NAME xhdfe_${_t_unit} COMMAND $<TARGET_FILE:xhdfe_${_t_unit}>)
    endforeach()
    if(TARGET xhdfe_reduced_pcg_fine_retry_contract)
        set_tests_properties(xhdfe_reduced_pcg_fine_retry_contract PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    if(XHDFE_ENABLE_CUDA)
        # The CUDA operator's device smoke (package 2): it compiles the operator source
        # itself with XHDFE_REDUCED_CUDA_TEST_HOOKS (the source cells of the device-built
        # arrays and the count of live device bytes exist only in such builds) and the
        # library's CUDA flags, so it does not link the library's copy of the operator.
        add_executable(xhdfe_reduced_cuda_operator_smoke
            tests/reduced_cuda_operator_smoke.cpp src/reduced_schur_pcg_cuda.cu)
        target_include_directories(xhdfe_reduced_cuda_operator_smoke PRIVATE src include tests/reduced_cuda_bench)
        target_link_libraries(xhdfe_reduced_cuda_operator_smoke PRIVATE Eigen3::Eigen CUDA::cudart)
        target_compile_definitions(xhdfe_reduced_cuda_operator_smoke PRIVATE
            HDFE_USE_CUDA XHDFE_REDUCED_CUDA_TEST_HOOKS)
        target_compile_options(xhdfe_reduced_cuda_operator_smoke PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(xhdfe_reduced_cuda_operator_smoke PRIVATE OpenMP::OpenMP_CXX)
            target_compile_definitions(xhdfe_reduced_cuda_operator_smoke PRIVATE HDFE_USE_OPENMP)
            foreach(_xhdfe_omp_flag IN LISTS _xhdfe_cuda_host_openmp_flags)
                target_compile_options(xhdfe_reduced_cuda_operator_smoke PRIVATE
                    "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_xhdfe_omp_flag}>")
            endforeach()
        endif()
        xhdfe_enable_native_tuning(xhdfe_reduced_cuda_operator_smoke)
        add_test(NAME xhdfe_reduced_cuda_operator_smoke
                 COMMAND $<TARGET_FILE:xhdfe_reduced_cuda_operator_smoke>)
        # The rational oracle's runner against the library's operator; run by
        # tests/reduced_cuda_operator_oracle.py with the oracle's fixtures (not a ctest:
        # the fixtures live outside the repository).
        add_executable(xhdfe_reduced_cuda_operator_oracle tests/reduced_cuda_operator_oracle.cpp)
        target_include_directories(xhdfe_reduced_cuda_operator_oracle PRIVATE src)
        target_link_libraries(xhdfe_reduced_cuda_operator_oracle PRIVATE xhdfe)
        xhdfe_enable_native_tuning(xhdfe_reduced_cuda_operator_oracle)
        # Package C: fit identity and status, the partial-out device route, a cache hit, concurrent fits and a
        # refusal inside the CPU path. Requires a visible CUDA device.
        find_package(Threads REQUIRED)
        add_executable(xhdfe_cuda_weighted_cpu_route_contract tests/cuda_weighted_cpu_route_contract.cpp)
        target_link_libraries(xhdfe_cuda_weighted_cpu_route_contract PRIVATE xhdfe Threads::Threads)
        xhdfe_enable_native_tuning(xhdfe_cuda_weighted_cpu_route_contract)
        add_test(NAME xhdfe_cuda_weighted_cpu_route_contract
                 COMMAND $<TARGET_FILE:xhdfe_cuda_weighted_cpu_route_contract>)
    endif()
    add_executable(xhdfe_wide_product_probe tests/wide_product_probe.cpp)
    target_include_directories(xhdfe_wide_product_probe PRIVATE src include)
    target_link_libraries(xhdfe_wide_product_probe PRIVATE Eigen3::Eigen)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(xhdfe_wide_product_probe PRIVATE
            -O3 -ffast-math -fno-finite-math-only)
    endif()
    add_executable(xhdfe_lockstep_memory_plan_contract tests/lockstep_memory_plan_contract.cpp)
    target_include_directories(xhdfe_lockstep_memory_plan_contract PRIVATE src include)
    add_test(NAME xhdfe_lockstep_memory_plan_contract
             COMMAND $<TARGET_FILE:xhdfe_lockstep_memory_plan_contract>)
    add_executable(xhdfe_ac_arena_storage_contract tests/ac_arena_storage_contract.cpp)
    target_include_directories(xhdfe_ac_arena_storage_contract PRIVATE src)
    add_test(NAME xhdfe_ac_arena_storage_contract
             COMMAND $<TARGET_FILE:xhdfe_ac_arena_storage_contract>)
    # 17nov2026: the reduced tier's buffers on the branch Apple targets take
    # (posix_memalign and std::free), forced here by its macro (POSIX hosts).
    if(NOT WIN32)
        add_executable(xhdfe_reduced_pcg_buffer_alloc_contract tests/reduced_pcg_buffer_alloc_contract.cpp)
        target_include_directories(xhdfe_reduced_pcg_buffer_alloc_contract PRIVATE src)
        target_compile_definitions(xhdfe_reduced_pcg_buffer_alloc_contract PRIVATE
            XHDFE_REDUCED_PCG_POSIX_MEMALIGN)
        add_test(NAME xhdfe_reduced_pcg_buffer_alloc_contract
                 COMMAND $<TARGET_FILE:xhdfe_reduced_pcg_buffer_alloc_contract>)
    endif()
    add_executable(xhdfe_auto_team_registry_contract
                   tests/auto_team_registry_contract.cpp
                   src/auto_team_registry.cpp)
    target_include_directories(xhdfe_auto_team_registry_contract PRIVATE include)
    add_test(NAME xhdfe_auto_team_registry_contract
             COMMAND $<TARGET_FILE:xhdfe_auto_team_registry_contract>)
    add_test(NAME xhdfe_no_raw_nonfinite_guards
             COMMAND ${CMAKE_COMMAND} -P
                     ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_no_raw_isfinite.cmake)

    add_executable(xhdfe_fail_closed_entrypoints
                   tests/fail_closed_entrypoints.cpp)
    target_link_libraries(xhdfe_fail_closed_entrypoints PRIVATE xhdfe)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_fail_closed_entrypoints)
        target_compile_options(xhdfe_fail_closed_entrypoints PRIVATE
            -O3
            -ffast-math
            -fno-finite-math-only
            -funroll-loops
            -ftree-vectorize
            -fomit-frame-pointer
            -fno-signed-zeros
            -fno-trapping-math
            -fassociative-math
            -freciprocal-math)
    endif()
    add_test(NAME xhdfe_fail_closed_entrypoints
             COMMAND $<TARGET_FILE:xhdfe_fail_closed_entrypoints>)

    add_executable(xhdfe_akm_projection_contract tests/akm_projection_contract.cpp)
    target_link_libraries(xhdfe_akm_projection_contract PRIVATE xhdfe)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_akm_projection_contract)
    endif()
    add_test(NAME xhdfe_akm_projection_contract
             COMMAND $<TARGET_FILE:xhdfe_akm_projection_contract>)

    add_executable(xhdfe_student_t_precision
                   tests/student_t_precision.cpp)
    target_include_directories(xhdfe_student_t_precision PRIVATE include)
    target_link_libraries(xhdfe_student_t_precision PRIVATE Eigen3::Eigen)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_student_t_precision)
        target_compile_options(xhdfe_student_t_precision PRIVATE
            -O3
            -ffast-math
            -fno-finite-math-only
            -funroll-loops
            -ftree-vectorize
            -fomit-frame-pointer
            -fno-signed-zeros
            -fno-trapping-math
            -fassociative-math
            -freciprocal-math)
    endif()
    add_test(NAME xhdfe_student_t_precision
             COMMAND $<TARGET_FILE:xhdfe_student_t_precision>)

    # Large degrees of freedom, where the 95 % quantile was refused on Apple
    # arm64 (long double is double there): 180 references of a 70-digit evaluation.
    add_executable(xhdfe_student_t_large_df_contract
                   tests/student_t_large_df_contract.cpp)
    target_include_directories(xhdfe_student_t_large_df_contract PRIVATE include)
    target_link_libraries(xhdfe_student_t_large_df_contract PRIVATE Eigen3::Eigen)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(xhdfe_student_t_large_df_contract)
        target_compile_options(xhdfe_student_t_large_df_contract PRIVATE
            -O3
            -ffast-math
            -fno-finite-math-only
            -funroll-loops
            -ftree-vectorize
            -fomit-frame-pointer
            -fno-signed-zeros
            -fno-trapping-math
            -fassociative-math
            -freciprocal-math)
    endif()
    add_test(NAME xhdfe_student_t_large_df_contract
             COMMAND $<TARGET_FILE:xhdfe_student_t_large_df_contract>)

    # Issue #18: public Student-t entry points under the Windows x64 host x87
    # precision (53 bits) and other control words, imposed and proven by the
    # test itself; the same production flags as xhdfe_student_t_precision.
    # The fail_closed variant forces the post-guard precision probe to fail.
    find_package(Threads REQUIRED)
    foreach(_x87_variant IN ITEMS guard fail_closed)
        set(_x87_target xhdfe_student_t_x87_${_x87_variant})
        add_executable(${_x87_target} tests/student_t_x87_guard_contract.cpp)
        target_include_directories(${_x87_target} PRIVATE include)
        target_link_libraries(${_x87_target} PRIVATE Eigen3::Eigen Threads::Threads)
        if(_x87_variant STREQUAL "fail_closed")
            target_compile_definitions(${_x87_target} PRIVATE
                XHDFE_TEST_STUDENT_T_FORCE_PROBE_FAILURE=1)
        endif()
        if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            xhdfe_enable_native_tuning(${_x87_target})
            target_compile_options(${_x87_target} PRIVATE
                -O3
                -ffast-math
                -fno-finite-math-only
                -funroll-loops
                -ftree-vectorize
                -fomit-frame-pointer
                -fno-signed-zeros
                -fno-trapping-math
                -fassociative-math
                -freciprocal-math)
        endif()
        add_test(NAME ${_x87_target} COMMAND $<TARGET_FILE:${_x87_target}>)
    endforeach()

    if(NOT CMAKE_CROSSCOMPILING)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(NAME xhdfe_wide_product_rational_contract
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/analytic_precision/wide_product_contract.py
                        --probe $<TARGET_FILE:xhdfe_wide_product_probe>)
            if(XHDFE_BUILD_PYTHON)
                add_test(
                    NAME xhdfe_public_inference_subnormal
                    COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_public_inference_subnormal.py
                            --module-dir $<TARGET_FILE_DIR:py_hdfe_v11>)
                set_tests_properties(xhdfe_public_inference_subnormal PROPERTIES
                    ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
                add_test(
                    NAME xhdfe_student_t_x87_host_regime
                    COMMAND ${Python3_EXECUTABLE}
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_student_t_x87_host_regime.py
                            --module-dir $<TARGET_FILE_DIR:py_hdfe_v11>)
                set_tests_properties(xhdfe_student_t_x87_host_regime PROPERTIES
                    ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
            endif()
            add_test(
                NAME xhdfe_student_t_precision_python
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_student_t_precision.py
                        --executable $<TARGET_FILE:xhdfe_student_t_precision>
                        --fixtures ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/student_t_stata_fixtures.txt
                        --provenance ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/student_t_stata_provenance.json
                        --high-precision-provenance ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/student_t_high_precision_provenance.json)
            add_test(
                NAME xhdfe_student_t_provenance_contract
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_student_t_provenance_contract.py)
            # Package T (16dec2026): Python tests that need no compiled module (the AKM front end, the text of the
            # pre-release corrections, the resident bridge's paths against a simulated sfi) and the compile check of
            # the diagnostic serial build of the shared DoF path, from the source tree. Run on the reference build
            # (GCC with -march=native, the development host) only, like the contracts of the Python module below: the
            # public repository's tree and CI have not run them.
            if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND XHDFE_ENABLE_MARCH_NATIVE AND UNIX)
                foreach(_t_py IN ITEMS test_akm_frontend test_pre_release_text_contract)
                    add_test(NAME xhdfe_${_t_py}
                             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/${_t_py}.py
                             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
                endforeach()
                # Package I (2.43.0): the resident bridge's test stays in the private tree (it names commands that are
                # not distributed); the public tree configures without it.
                if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rgpu_bridge_paths.py")
                    add_test(NAME xhdfe_test_rgpu_bridge_paths
                             COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rgpu_bridge_paths.py
                             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
                endif()
                add_test(NAME xhdfe_test_dof_serial_compile
                         COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_dof_serial_compile.py
                                 --cxx ${CMAKE_CXX_COMPILER}
                         WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
            endif()
        endif()
    endif()
endif()

# Python bindings
if(XHDFE_BUILD_PYTHON)
    add_library(py_hdfe_v11 MODULE python/py_hdfe_v11.cpp)
    target_link_libraries(py_hdfe_v11 PRIVATE xhdfe pybind11::module)
    pybind11_extension(py_hdfe_v11)
    if(XHDFE_ENABLE_CUDA)
        # §7.6/R-04 device FMA gate on the linked module (the gate filters to
        # hdfe_cert functions, so the solver kernels' legitimate FMA use is
        # out of scope). Fail-closed: a contraction regression in the
        # verifier breaks the build, not the certification.
        add_custom_command(TARGET py_hdfe_v11 POST_BUILD
            COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_verifier_device_fma.sh
                    $<TARGET_FILE:py_hdfe_v11>
            COMMENT "verifier device FMA gate (§7.6)"
            VERBATIM)
    endif()
    if(MSVC)
        target_compile_options(py_hdfe_v11 PRIVATE /bigobj)
    elseif(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(py_hdfe_v11 PRIVATE -Wa,-mbig-obj)
    endif()

    if(OpenMP_CXX_FOUND)
        target_link_libraries(py_hdfe_v11 PRIVATE OpenMP::OpenMP_CXX)
        target_compile_definitions(py_hdfe_v11 PRIVATE HDFE_USE_OPENMP)
    endif()

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        xhdfe_enable_native_tuning(py_hdfe_v11)
        target_compile_options(py_hdfe_v11 PRIVATE
            -O3
            -ffast-math
            -fno-finite-math-only
            -funroll-loops
            -ftree-vectorize
            -fomit-frame-pointer
            -fno-signed-zeros
            -fno-trapping-math
            -fassociative-math
            -freciprocal-math
        )
    endif()

    if(BUILD_TESTING AND NOT CMAKE_CROSSCOMPILING)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        if(Python3_Interpreter_FOUND)
            add_test(
                NAME xhdfe_cg_breakdown
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_cg_breakdown.py)
            set_tests_properties(xhdfe_cg_breakdown PROPERTIES
                ENVIRONMENT "XHDFE_GPU_BACKEND=cpu;XHDFE_TEST_BUILD_DIR=$<TARGET_FILE_DIR:py_hdfe_v11>")
            # S1 (30nov2026): run_group_joint is run_group plus one block; the adapter's contract on synthetic data
            # (memory after the factor, transient failures, the absorption cache across fresh processes).
            add_test(
                NAME xhdfe_reduced_pcg_joint_source_contract
                COMMAND ${Python3_EXECUTABLE} -B
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/reduced_pcg_joint_source_contract.py)
            # Package F (15dec2026): run_group_runs is run_group_joint plus three blocks.
            add_test(
                NAME xhdfe_reduced_pcg_runs_source_contract
                COMMAND ${Python3_EXECUTABLE} -B
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/reduced_pcg_runs_source_contract.py)
            # Package H (15dec2026): the CUDA tier's run_group is the CPU run_group plus the admitted insertions.
            add_test(
                NAME xhdfe_reduced_pcg_cuda_controller_source_contract
                COMMAND ${Python3_EXECUTABLE} -B
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/reduced_cuda_controller_source_contract.py)
            add_test(
                NAME xhdfe_reduced_pcg_joint_adapter_contract
                COMMAND ${Python3_EXECUTABLE} -B
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/reduced_pcg_joint_adapter_contract.py
                        --module $<TARGET_FILE:py_hdfe_v11>)
            foreach(contract cg_restart_budget cg_projection_full_covariance cg_final_step)
                add_test(
                    NAME xhdfe_${contract}
                    COMMAND ${Python3_EXECUTABLE} -B
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/analytic_precision/${contract}_contract.py
                            --module $<TARGET_FILE:py_hdfe_v11> --backend cpu)
                set_tests_properties(xhdfe_${contract} PROPERTIES
                    ENVIRONMENT "OPENBLAS_NUM_THREADS=1")
            endforeach()
            add_test(
                NAME xhdfe_audit_20260804_contracts
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/audit_20260804_contracts.py
                        --module-dir $<TARGET_FILE_DIR:py_hdfe_v11>)
            set_tests_properties(xhdfe_audit_20260804_contracts PROPERTIES
                ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
            # Package T (16dec2026): the Python contracts that no launcher ran, on this build's module, synthetic data,
            # each in its own temporary folder; those with an optional frozen-module comparison run without it. Several
            # compare two code paths of one build bit for bit, take minutes, ask for teams up to 48 or need pytest:
            # like the contracts below, they run on the reference build (GCC with -march=native, the development host),
            # not on the portable build of the public CI.
            if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND XHDFE_ENABLE_MARCH_NATIVE AND UNIX)
            foreach(contract absorption_cache_environment dof_pairs_exception dof_team_components
                    gate_krylov_maxiter reduced_pcg_fine_cache reduced_pcg_savefe_restore reduced_pcg_split_python
                    reduced_team tilde_environment_paths fe_structure_cache_route low_memory_multiway
                    low_memory_sweep_inputs slope_absorbed_regressor schwarz_request reduced_pcg_fine_request
                    savefe_comparable_projection python_input)
                # The Schwarz request contract asks a CPU module to refuse CUDA, and in a CUDA tree this build's module
                # is not one: there it runs outside CTest, with both modules (--module CPU.so --cuda-module CUDA.so).
                if(XHDFE_ENABLE_CUDA AND contract STREQUAL "schwarz_request")
                    continue()
                endif()
                add_test(
                    NAME xhdfe_${contract}_contract
                    COMMAND ${Python3_EXECUTABLE} -B
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/${contract}_contract.py
                            --module $<TARGET_FILE:py_hdfe_v11>)
                set_tests_properties(xhdfe_${contract}_contract PROPERTIES
                    ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
            endforeach()
            add_test(
                NAME xhdfe_audit_environment_contract
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/audit_environment_contract.py
                        $<TARGET_FILE:py_hdfe_v11>)
            set_tests_properties(xhdfe_audit_environment_contract PROPERTIES ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
            add_test(
                NAME xhdfe_threads_contract_check_python
                COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tests/threads_contract_check.py
                        --surface python --build $<TARGET_FILE_DIR:py_hdfe_v11>)
            add_test(
                NAME xhdfe_group_sum_constant
                COMMAND ${Python3_EXECUTABLE} -B -m pytest -q -p no:cacheprovider
                        ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_group_sum_constant.py)
            set_tests_properties(xhdfe_group_sum_constant PROPERTIES
                ENVIRONMENT "XHDFE_GPU_BACKEND=cpu;XHDFE_PY_MODULE=$<TARGET_FILE:py_hdfe_v11>")
            # Two tests check the hash of the module they load: the shell computes it.
            foreach(_t_py IN ITEMS test_group_individual_tolerance test_selector_row_order)
                add_test(
                    NAME xhdfe_${_t_py}
                    COMMAND sh -c "exec \"$0\" -B \"$1\" --module \"$2\" --module-sha256 \"$(sha256sum \"$2\" | cut -d' ' -f1)\""
                            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/${_t_py}.py
                            $<TARGET_FILE:py_hdfe_v11>)
                set_tests_properties(xhdfe_${_t_py} PROPERTIES ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
            endforeach()
            endif()
            # perf/fora-iteracoes-20261206 (7dec2026): contracts that compare, bit for bit, two code paths of one
            # build (the switch restores the earlier path). The equality is proven for the reference build, GCC with
            # -march=native as on the development host; other compilers give the new paths their own last bits, and
            # the public CI compares against oracles. Candidate 2: the collinearity Gram and the cross-products in
            # local tables and the Gram formed once give the dynamic code that XHDFE_COLLINEARITY_FIXED=0 restores
            # (with --base-module the scripts also compare against a frozen main).
            if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND XHDFE_ENABLE_MARCH_NATIVE)
                foreach(contract gram_once collinearity_fixed)
                    add_test(
                        NAME xhdfe_${contract}_contract
                        COMMAND ${Python3_EXECUTABLE} -I -B
                                ${CMAKE_CURRENT_SOURCE_DIR}/tests/${contract}_contract.py
                                --module $<TARGET_FILE:py_hdfe_v11>)
                    set_tests_properties(xhdfe_${contract}_contract PROPERTIES
                        ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
                endforeach()
                # perf/fora-iteracoes-20261206, candidate 3 (7dec2026): the components team pass for one pair (two effects), against
                # counts known by construction, today's function at one thread and the verify mode (synthetic designs).
                add_test(
                    NAME xhdfe_dof_single_pair_team_contract
                    COMMAND ${Python3_EXECUTABLE} -I -B
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/dof_single_pair_team_contract.py
                            --module $<TARGET_FILE:py_hdfe_v11>)
                set_tests_properties(xhdfe_dof_single_pair_team_contract PROPERTIES
                    ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
                # perf/fora-iteracoes-20261206, candidate 4 (7dec2026): the clustered scores on the team above eight regressors give,
                # bit for bit, the serial loop that XHDFE_OLS_FUSED_CLUSTER=0 restores.
                add_test(
                    NAME xhdfe_cluster_runs_team_contract
                    COMMAND ${Python3_EXECUTABLE} -I -B
                            ${CMAKE_CURRENT_SOURCE_DIR}/tests/cluster_runs_team_contract.py
                            --module $<TARGET_FILE:py_hdfe_v11>)
                set_tests_properties(xhdfe_cluster_runs_team_contract PROPERTIES
                    ENVIRONMENT "XHDFE_GPU_BACKEND=cpu")
            endif()
        endif()
    endif()
endif()
