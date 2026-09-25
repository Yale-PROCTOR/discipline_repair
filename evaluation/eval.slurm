#!/bin/bash

#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=ALL

#SBATCH --job-name=discipline-repair
#SBATCH --time=24:00:00
#SBATCH --partition=cpu
#SBATCH --mem=100G
#SBATCH --cpus-per-task=8

set -euo pipefail

SCRIPT_DIR="$(dirname "$(realpath "${BASH_SOURCE[0]}")")"
bench_dir="${SCRIPT_DIR}/Test-Corpus"

# all projects bundles
mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests" -mindepth 2 -maxdepth 2 -xtype d -print0)

# single project bundle
# mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests/B01_organic" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests/B01_synthetic" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests/B02_organic" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests/B02_synthetic" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests/B03_organic" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests/P00_perlin_noise" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/Public-Tests/P01_sphincs_plus" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/negative-index" -mindepth 1 -maxdepth 1 -xtype d -print0)
# mapfile -d '' project_dirs < <(find "${bench_dir}/synthetic" -mindepth 1 -maxdepth 1 -xtype d -print0)

agent="opencode" # claude-code, opencode, or fake
model="opencode/muse-spark-1.3-contributor-free"
output_root="${SCRIPT_DIR}/runs"
postfix=""

for project_dir in "${project_dirs[@]}"; do
    run_dir="${output_root}/${project_dir#"${bench_dir}/"}${postfix}"

    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Running: ${project_dir} -> ${run_dir}"

    # The destination has to be empty
    rm -rf "${run_dir}"

    uv run dr-agent \
        --rust-project "${project_dir}" \
        --run-dir "${run_dir}" \
        --agent "${agent}" \
        --model "${model}"
done
