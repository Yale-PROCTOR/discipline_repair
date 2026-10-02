#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
RESOURCES_REL_DIR="src/resources"
RESOURCES_DIR="${SCRIPT_DIR}/${RESOURCES_REL_DIR}"

ANALYZERS=(
    "ptr_offset_analyzer"
    "axm_violation_analyzer"
)

TESTINFRA_REPO="https://github.com/Yale-PROCTOR/test_infrastructure.git"
TESTINFRA_COMMIT="2ca8c9a7f0c81b656def910988e4f2c788edcaaa"

TESTINFRA_ARG=""

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Set up discipline repair resources (analyzers and optional testinfra).

Options:
  --testinfra clone          Clone upstream test_infrastructure repo
  --testinfra <path>         Symlink test_infrastructure from existing local directory
  -h, --help                 Show this help message
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
        --testinfra)
            if [[ $# -lt 2 || "$2" == --* ]]; then
                echo "Error: --testinfra requires an argument ('clone' or a directory path)" >&2
                exit 1
            fi
            TESTINFRA_ARG="$2"
            shift 2
            ;;
        -h | --help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
        esac
    done

    if [ -n "${TESTINFRA_ARG}" ] && [ "${TESTINFRA_ARG}" != "clone" ]; then
        if [ ! -d "${TESTINFRA_ARG}" ]; then
            echo "Error: Specified testinfra path does not exist: ${TESTINFRA_ARG}" >&2
            exit 1
        fi
    fi
}

log_env() {
    echo "[setup] PROCTOR_TESTINFRA_ROOT: ${PROCTOR_TESTINFRA_ROOT:-<not set>}"
    echo "[setup] PROCTOR_DR_AGENT_ROOT: ${PROCTOR_DR_AGENT_ROOT:-<not set>}"
}

sync_submodule() {
    local name="$1"
    local rel_path="${RESOURCES_REL_DIR}/${name}"
    local full_path="${RESOURCES_DIR}/${name}"

    # If the directory already exists with source code (e.g. copied into Docker container),
    # avoid git network calls in case we are in an unauthenticated or offline environment.
    if [ -f "${full_path}/instrumenter/Cargo.toml" ]; then
        echo "[setup] Submodule ${name} sources already present."
        return 0
    fi

    echo "[setup] Updating submodule ${rel_path}..."
    git -C "${SCRIPT_DIR}" submodule update --init --recursive "${rel_path}"
}

build_analyzer() {
    local name="$1"
    local dir="${RESOURCES_DIR}/${name}"
    echo "[setup] Building ${name} (instrumenter & runtime)..."
    (cd "${dir}/instrumenter" && cargo build --release)
    (cd "${dir}/runtime" && cargo build --release)
}

setup_analyzers() {
    for analyzer in "${ANALYZERS[@]}"; do
        sync_submodule "${analyzer}"
        build_analyzer "${analyzer}"
    done
}

setup_testinfra() {
    if [ -z "${TESTINFRA_ARG}" ]; then
        echo "[setup] No --testinfra argument provided; skipping local test_infrastructure setup."
        return 0
    fi

    if [ "${TESTINFRA_ARG}" != "clone" ]; then
        local local_target
        local_target="$(cd "${TESTINFRA_ARG}" && pwd)"
        echo "[setup] Linking test_infrastructure to ${local_target}..."
        ln -sfn "${local_target}" "${RESOURCES_DIR}/test_infrastructure"
        return 0
    fi

    local dest_dir="${RESOURCES_DIR}/test_infrastructure"
    if [ ! -d "${dest_dir}/.git" ]; then
        echo "[setup] Cloning ${TESTINFRA_REPO} into ${dest_dir}..."
        git clone "${TESTINFRA_REPO}" "${dest_dir}"
    fi

    local current_commit
    current_commit="$(git -C "${dest_dir}" rev-parse HEAD 2>/dev/null || true)"
    if [ "${current_commit}" != "${TESTINFRA_COMMIT}" ]; then
        echo "[setup] Checking out pinned commit ${TESTINFRA_COMMIT} in ${dest_dir}..."
        git -C "${dest_dir}" fetch origin
        git -C "${dest_dir}" checkout -q "${TESTINFRA_COMMIT}"
    else
        echo "[setup] ${dest_dir} is already at pinned commit ${TESTINFRA_COMMIT}."
    fi

    echo "[setup] Syncing test_infrastructure virtual environment..."
    (cd "${dest_dir}" && uv sync)
}

mkdir -p "${RESOURCES_DIR}"
parse_args "$@"
log_env
setup_analyzers
setup_testinfra

echo "[setup] Setup completed successfully."
