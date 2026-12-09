#!/usr/bin/env bash
# Train every chosen nerfbaselines method on every prepared scene in the dataset folder.
#
# Environment overrides:
#   METHODS         methods to train, separated by spaces or commas
#                   (default: DEFAULT_METHODS below)
#   BACKEND_METHOD  nerfbaselines backend (default docker)
#   DATA_PATH       prepared scenes (default <repo>/dataset)
#   OUTPUT_PATH     results, written to <output>/<method>/<scene> (default <repo>/outputs)
#
# Example:
#   METHODS="gaussian-splatting mip-splatting gsplat" scripts/train-methods.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DEFAULT_METHODS=(
    gaussian-splatting
    mip-splatting
)
if [[ -n "${METHODS:-}" ]]; then
    read -r -a METHOD_LIST <<< "${METHODS//,/ }"
else
    METHOD_LIST=("${DEFAULT_METHODS[@]}")
fi

BACKEND_METHOD="${BACKEND_METHOD:-docker}"
DATA_PATH="${DATA_PATH:-$REPO_ROOT/dataset}"
OUTPUT_PATH="${OUTPUT_PATH:-$REPO_ROOT/outputs}"

failed=()
for method in "${METHOD_LIST[@]}"; do
    for scene_dir in "$DATA_PATH"/*/; do
        [[ -f "$scene_dir/nb-info.json" ]] || continue   # skips Inbox/ and unprepared folders
        scene="$(basename "$scene_dir")"
        echo "==> $method / $scene"
        if ! nerfbaselines train \
                --method "$method" \
                --data "$scene_dir" \
                --output "$OUTPUT_PATH/$method/$scene" \
                --backend "$BACKEND_METHOD"; then
            failed+=("$method/$scene")
        fi
    done
done

if (( ${#failed[@]} > 0 )); then
    printf 'failed: %s\n' "${failed[@]}" >&2
    exit 1
fi
echo "all runs finished"
