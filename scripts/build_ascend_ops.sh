#!/usr/bin/env bash
# Build libjx_ascend_bed2bit_ops.so (Ascend C on-device 2-bit BED unpack kernel)
# on a Linux Huawei Ascend 910B host with CANN 7.0/8.0+ installed.
#
# Usage:
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   SOC_VERSION=Ascend910B3 bash scripts/build_ascend_ops.sh [output_dir]
#
# The resulting libjx_ascend_bed2bit_ops.so is loaded automatically via dlopen
# by src/bed2bit_gpu/ascend_bridge.cpp (or explicitly via JX_ASCEND_OPS_LIB).

# If invoked via `sh scripts/build_ascend_ops.sh` (e.g. dash on Ubuntu/Debian),
# re-exec under bash so CANN's set_env.sh and pipefail work reliably.
if [ -z "${BASH_VERSION:-}" ] && [ -f "$0" ] && command -v bash >/dev/null 2>&1; then
    exec bash "$0" "$@"
fi

set -eu
if [ -n "${BASH_VERSION:-}" ]; then
    set -o pipefail
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ -f "${SCRIPT_DIR}/ascend_bed2bit_unpack.cpp" ] && [ -f "${SCRIPT_DIR}/ascend_max6_bitset.cpp" ]; then
    SRC_DIR="${SCRIPT_DIR}"
else
    SRC_DIR="${REPO_ROOT}/src/bed2bit_gpu"
fi
KERNEL_SRC="${SRC_DIR}/ascend_bed2bit_unpack.cpp"
MAX6_KERNEL_SRC="${SRC_DIR}/ascend_max6_bitset.cpp"
if [ ! -f "${KERNEL_SRC}" ] || [ ! -f "${MAX6_KERNEL_SRC}" ]; then
    echo "ERROR: Ascend C kernel sources not found under ${SRC_DIR}." >&2
    exit 1
fi
OUT_DIR="${1:-${REPO_ROOT}/python/janusx}"

ASCEND_HOME="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-}}"
if [ -z "${ASCEND_HOME}" ] || [ ! -d "${ASCEND_HOME}" ]; then
    for cand in \
        "/usr/local/Ascend/ascend-toolkit/latest" \
        "/usr/local/Ascend/cann" \
        "${HOME:+${HOME}/Ascend/ascend-toolkit/latest}" \
        "${HOME:+${HOME}/Ascend/cann}"; do
        if [ -n "${cand}" ] && [ -d "${cand}" ]; then
            ASCEND_HOME="${cand}"
            break
        fi
    done
fi
if [ -z "${ASCEND_HOME}" ] || [ ! -d "${ASCEND_HOME}" ]; then
    echo "ERROR: Ascend CANN toolkit not found (checked /usr/local/Ascend and \$HOME/Ascend). Source set_env.sh or set ASCEND_TOOLKIT_HOME." >&2
    exit 1
fi

# Auto-source CANN set_env.sh when running without a pre-initialized shell.
if [ -z "${ASCEND_OPP_PATH:-}" ] || [ -z "${ASCEND_AICPU_PATH:-}" ]; then
    for env_sh in \
        "$(dirname "${ASCEND_HOME}")/set_env.sh" \
        "${ASCEND_HOME}/set_env.sh"; do
        if [ -f "${env_sh}" ]; then
            echo "[build_ascend_ops] Sourcing CANN environment: ${env_sh}"
            set +eu
            # shellcheck disable=SC1090
            . "${env_sh}"
            set -eu
            if [ -n "${BASH_VERSION:-}" ]; then
                set -o pipefail
            fi
            break
        fi
    done
fi

if [ -d "${ASCEND_HOME}/compiler/ccec_compiler/bin" ]; then
    export PATH="${ASCEND_HOME}/compiler/ccec_compiler/bin:${PATH}"
fi
for lib_dir in "${ASCEND_HOME}/lib64" "${ASCEND_HOME}/runtime/lib64"; do
    if [ -d "${lib_dir}" ]; then
        export LD_LIBRARY_PATH="${lib_dir}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
done

# Auto-detect local NPU SoC when SOC_VERSION is not explicitly provided.
if [ -z "${SOC_VERSION:-}" ] && command -v npu-smi >/dev/null 2>&1; then
    RAW_SOC="$(npu-smi info 2>/dev/null | awk -F'|' '/^\|[[:space:]]*[0-9]+[[:space:]]+/ { gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); split($2, a, /[[:space:]]+/); if (a[2] != "") { print a[2]; exit } }' || true)"
    if [ -n "${RAW_SOC}" ]; then
        RAW_SOC="$(printf '%s' "${RAW_SOC}" | tr '-' '_')"
        case "${RAW_SOC}" in
            Ascend*) SOC_VERSION="${RAW_SOC}" ;;
            910*|310*) SOC_VERSION="Ascend${RAW_SOC}" ;;
        esac
    fi
fi
SOC_VERSION="${SOC_VERSION:-Ascend910B3}"

mkdir -p "${OUT_DIR}"
BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/jx_ascend_ops.XXXXXX")"
TMP_SO="${OUT_DIR}/.libjx_ascend_bed2bit_ops.so.tmp.$$"
trap 'rm -rf "${BUILD_DIR}" "${TMP_SO}"' EXIT

# Map SOC_VERSION -> CANN davinci vector core arch when compiling directly with bisheng/ccec.
case "${SOC_VERSION}" in
    Ascend910B*|ascend910b*|Ascend910_93*)
        CCE_ARCH="dav-c220-vec"
        ;;
    Ascend310P*|ascend310p*)
        CCE_ARCH="dav-m200-vec"
        ;;
    *)
        CCE_ARCH="dav-c220-vec"
        ;;
esac

# Prefer CANN's official ascendc_library CMake module when available (CANN 8.0+);
# fall back to direct bisheng / ccec compilation.
ASCENDC_CMAKE_DIR=""
for cand in \
    "${ASCEND_HOME}/compiler/tikcpp/ascendc_kernel_cmake" \
    "${ASCEND_HOME}/tools/tikcpp/ascendc_kernel_cmake" \
    "${ASCEND_HOME}/atc/tikcpp/ascendc_kernel_cmake"; do
    if [ -f "${cand}/ascendc.cmake" ]; then
        ASCENDC_CMAKE_DIR="${cand}"
        break
    fi
done

if [ -n "${ASCENDC_CMAKE_DIR}" ] && command -v cmake >/dev/null 2>&1; then
    echo "[build_ascend_ops] Building with CANN ascendc_library CMake (${SOC_VERSION})..."
    cat > "${BUILD_DIR}/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.16)
project(jx_ascend_bed2bit_ops LANGUAGES CXX)
set(SOC_VERSION "${SOC_VERSION}" CACHE STRING "" FORCE)
set(ASCEND_CANN_PACKAGE_PATH "${ASCEND_HOME}" CACHE PATH "" FORCE)
include("${ASCENDC_CMAKE_DIR}/ascendc.cmake")
ascendc_library(jx_ascend_bed2bit_ops SHARED
    "${KERNEL_SRC}"
    "${MAX6_KERNEL_SRC}"
)
target_link_directories(jx_ascend_bed2bit_ops PRIVATE
    "${ASCEND_HOME}/lib64"
    "${ASCEND_HOME}/runtime/lib64"
)
target_link_libraries(jx_ascend_bed2bit_ops PRIVATE
    ascendcl
    runtime
)
EOF
    cmake -S "${BUILD_DIR}" -B "${BUILD_DIR}/build" -DCMAKE_BUILD_TYPE=Release
    cmake --build "${BUILD_DIR}/build" -j
    BUILT_SO="$(find "${BUILD_DIR}/build" -name 'libjx_ascend_bed2bit_ops.so' | head -n 1)"
    if [ -z "${BUILT_SO}" ]; then
        echo "ERROR: CMake build succeeded but libjx_ascend_bed2bit_ops.so was not produced." >&2
        exit 1
    fi
    cp -f "${BUILT_SO}" "${TMP_SO}"
    mv -f "${TMP_SO}" "${OUT_DIR}/libjx_ascend_bed2bit_ops.so"
else
    COMPILER="$(command -v bisheng || command -v ccec || true)"
    if [ -z "${COMPILER}" ]; then
        echo "ERROR: Neither ascendc.cmake nor bisheng/ccec found in PATH. Source CANN set_env.sh." >&2
        exit 1
    fi
    echo "[build_ascend_ops] Building with ${COMPILER} (${CCE_ARCH})..."
    TIKCPP_INC="${ASCEND_HOME}/compiler/tikcpp/tikcfw"
    [ -d "${TIKCPP_INC}" ] || TIKCPP_INC="${ASCEND_HOME}/tools/tikcpp/tikcfw"
    "${COMPILER}" \
        -xcce \
        -O3 \
        -fPIC \
        -shared \
        "--cce-aicore-arch=${CCE_ARCH}" \
        -I"${ASCEND_HOME}/include" \
        -I"${TIKCPP_INC}" \
        -I"${TIKCPP_INC}/impl" \
        -I"${TIKCPP_INC}/interface" \
        -L"${ASCEND_HOME}/lib64" \
        -L"${ASCEND_HOME}/runtime/lib64" \
        -lascendcl \
        -lruntime \
        "${KERNEL_SRC}" \
        "${MAX6_KERNEL_SRC}" \
        -o "${TMP_SO}"
    mv -f "${TMP_SO}" "${OUT_DIR}/libjx_ascend_bed2bit_ops.so"
fi

echo "[build_ascend_ops] Built: ${OUT_DIR}/libjx_ascend_bed2bit_ops.so"
if command -v nm >/dev/null 2>&1; then
    echo "[build_ascend_ops] Verify symbols:"
    nm -D "${OUT_DIR}/libjx_ascend_bed2bit_ops.so" | grep -E 'jx_ascendc_(unpack_bed2bit_f32|unpack_max6_panel_f32|score_reduce_super_tile_f32|max6_bitset_blocks)' || true
fi
