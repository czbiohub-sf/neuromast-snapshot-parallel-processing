#!/usr/bin/env bash
# install_environments.sh
#
# Creates all seven conda environments for the iSim parallelized pipeline and
# writes the LD_LIBRARY_PATH activation scripts for the GPU environments
# (isim-deconvolve, isim-segment).
#
# Usage:
#   bash install_environments.sh
#   bash install_environments.sh --envs-dir /path/to/envs   # custom install location
#
# When --envs-dir is supplied the environments are installed under that directory
# with --prefix and the directory is added to conda envs_dirs so that
# `conda run -n isim-*` continues to work.
#
# Prerequisites:
#   - conda (or mamba) on PATH
#   - internet access for pip downloads
#
# After running, verify with:
#   conda env list | grep isim-
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${SCRIPT_DIR}/environments"

# ---------------------------------------------------------------------------
# Parse arguments
# ---------------------------------------------------------------------------

ENVS_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --envs-dir)
            ENVS_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_green()  { printf '\033[0;32m%s\033[0m\n' "$*"; }
_yellow() { printf '\033[0;33m%s\033[0m\n' "$*"; }
_red()    { printf '\033[0;31m%s\033[0m\n' "$*"; }

conda_cmd() {
    # Prefer mamba for speed if available; both ship with miniforge
    if command -v mamba &>/dev/null; then
        mamba "$@"
    else
        conda "$@"
    fi
}

# Confirm we are NOT using Anaconda's commercial 'defaults' channel.
_check_no_defaults() {
    local cfg
    cfg="$(conda config --show channels 2>/dev/null || true)"
    if echo "${cfg}" | grep -q "defaults"; then
        _red "WARNING: 'defaults' channel detected in your conda config."
        _red "         This is Anaconda's commercial channel. To remove it run:"
        _red "           conda config --remove channels defaults"
        _red "         Proceeding anyway — the YMLs use 'nodefaults' so it will be ignored."
    fi
}

# Write the LD_LIBRARY_PATH activation / deactivation scripts for a GPU env.
# Arg 1: conda env name
write_cuda_activation() {
    local env_name="$1"
    local env_prefix
    if [[ -n "${ENVS_DIR}" && -d "${ENVS_DIR}/${env_name}" ]]; then
        env_prefix="${ENVS_DIR}/${env_name}"
    else
        env_prefix="$(conda run -n "${env_name}" python -c \
            'import sys, os; print(os.path.dirname(os.path.dirname(sys.executable)))')"
    fi

    local activate_d="${env_prefix}/etc/conda/activate.d"
    local deactivate_d="${env_prefix}/etc/conda/deactivate.d"
    mkdir -p "${activate_d}" "${deactivate_d}"

    # --- activate script ---
    cat > "${activate_d}/cuda_libs.sh" <<'EOF'
#!/bin/bash
# Expose pip-installed nvidia CUDA libraries to the dynamic linker.
_NVIDIA_BASE="${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia"
if [[ -d "${_NVIDIA_BASE}" ]]; then
    _CUDA_LIBS=$(find "${_NVIDIA_BASE}" -maxdepth 2 -name "lib" -type d 2>/dev/null \
                 | sort | tr '\n' ':' | sed 's/:$//')
    if [[ -n "${_CUDA_LIBS}" ]]; then
        export LD_LIBRARY_PATH="${_CUDA_LIBS}:${LD_LIBRARY_PATH:-}"
    fi
fi
EOF
    chmod +x "${activate_d}/cuda_libs.sh"

    # --- deactivate script ---
    cat > "${deactivate_d}/cuda_libs.sh" <<'EOF'
#!/bin/bash
# Remove paths added by the activate script from LD_LIBRARY_PATH.
_NVIDIA_BASE="${CONDA_PREFIX}/lib/python3.10/site-packages/nvidia"
if [[ -d "${_NVIDIA_BASE}" ]]; then
    _CUDA_LIBS=$(find "${_NVIDIA_BASE}" -maxdepth 2 -name "lib" -type d 2>/dev/null \
                 | sort | tr '\n' ':' | sed 's/:$//')
    if [[ -n "${_CUDA_LIBS}" ]]; then
        # Remove each path segment from LD_LIBRARY_PATH
        _NEW_LD=""
        IFS=: read -ra _PARTS <<< "${LD_LIBRARY_PATH:-}"
        for _P in "${_PARTS[@]}"; do
            if [[ ":${_CUDA_LIBS}:" != *":${_P}:"* ]]; then
                _NEW_LD="${_NEW_LD:+${_NEW_LD}:}${_P}"
            fi
        done
        export LD_LIBRARY_PATH="${_NEW_LD}"
    fi
fi
EOF
    chmod +x "${deactivate_d}/cuda_libs.sh"

    _green "  -> CUDA activation scripts written to ${env_prefix}/etc/conda/{activate,deactivate}.d/"
}

# ---------------------------------------------------------------------------
# Install environments
# ---------------------------------------------------------------------------

GPU_ENVS=("isim-deconvolve" "isim-segment" "isim-register-segments")

install_env() {
    local name="$1"
    local yml="${ENV_DIR}/${name}.yml"

    if [[ -n "${ENVS_DIR}" ]]; then
        # Prefix-based install: check for the specific prefix directory.
        if [[ -d "${ENVS_DIR}/${name}" ]]; then
            _yellow "Environment '${name}' already exists at ${ENVS_DIR}/${name} — skipping."
            return
        fi
        _green "\n=== Installing: ${name} ==="
        conda_cmd env create -f "${yml}" --prefix "${ENVS_DIR}/${name}"
    else
        # Named install: check by name in conda env list.
        if conda env list | grep -qE "^${name}[[:space:]]"; then
            _yellow "Environment '${name}' already exists — skipping (remove first to reinstall)."
            return
        fi
        _green "\n=== Installing: ${name} ==="
        conda_cmd env create -f "${yml}"
    fi
    _green "=== Done: ${name} ==="
}

_check_no_defaults

# Register custom envs_dirs so `conda run -n isim-*` works when --envs-dir is set.
if [[ -n "${ENVS_DIR}" ]]; then
    mkdir -p "${ENVS_DIR}"
    # Only add if not already present
    if ! conda config --show envs_dirs 2>/dev/null | grep -qF "${ENVS_DIR}"; then
        conda config --append envs_dirs "${ENVS_DIR}"
        _green "Added '${ENVS_DIR}' to conda envs_dirs."
    else
        _yellow "'${ENVS_DIR}' already in conda envs_dirs."
    fi
fi

# Install all seven environments
for env in isim-convert isim-combine isim-denoise isim-deconvolve \
           isim-segment isim-register-segments isim-track; do
    install_env "${env}"
done

# ---------------------------------------------------------------------------
# Write CUDA activation scripts for GPU environments
# ---------------------------------------------------------------------------

_green "\n=== Writing CUDA activation scripts for GPU environments ==="
for env in "${GPU_ENVS[@]}"; do
    local_exists=false
    if [[ -n "${ENVS_DIR}" && -d "${ENVS_DIR}/${env}" ]]; then
        local_exists=true
    elif conda env list | grep -qE "^${env}[[:space:]]"; then
        local_exists=true
    fi
    if ${local_exists}; then
        _green "  ${env}:"
        write_cuda_activation "${env}"
    else
        _red "  WARNING: ${env} not found — skipping CUDA activation script."
    fi
done

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

_green "\n=== Installation complete ==="
echo ""
echo "Environments installed:"
conda env list | grep "isim-" || true
echo ""
echo "Quick smoke-tests:"
echo "  conda run -n isim-convert   python -c 'import iohub; print(\"convert OK\")'"
echo "  conda run -n isim-combine   python -c 'import iohub; print(\"combine OK\")'"
echo "  conda run -n isim-denoise   python -c 'import n2v; print(\"denoise OK\")'"
echo "  conda run -n isim-deconvolve python -c 'import cupy; print(\"deconvolve OK:\", cupy.cuda.runtime.runtimeGetVersion())'"
echo "  conda run -n isim-segment   python -c 'import cellpose; print(\"segment OK\")'"
echo "  conda run -n isim-register-segments python -c 'import ultrack; print(\"register OK\")'"
echo "  conda run -n isim-track     python -c 'import ultrack; print(\"track OK\")'"
