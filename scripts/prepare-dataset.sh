#!/usr/bin/env bash
# Prepare ETH3D scenes found in the inbox for nerfbaselines.
#
# For every scene <name> the inbox must contain, at its top level or in any
# subfolder (e.g. Inbox/<name>/ or Inbox/delivery area/):
#   <name>_dslr_undistorted.7z
#   <name>_dslr_scan_eval.7z
# The scene name comes from the archive file name, not from the folder name.
#
# Result (an existing <name> folder is replaced):
#   <dataset>/<name>/   (pass this folder to nerfbaselines --data)
#       dslr_scan_eval/                   scan_eval archive content
#       sparse/                           COLMAP model from the undistorted archive
#                                         (image prefix stripped)
#       images/                           undistorted images from the same archive
#       nb-info.json, train_list.txt, test_list.txt
#
# Once a scene is prepared, everything named <name>_dslr_* next to its archives is
# deleted, and inbox subfolders left empty are removed.
# If a scene fails, its inbox files are kept.
#
# Environment overrides:
#   DOWNSCALE_FACTOR  (default 4)
#   DATASET_DIR       (default <repo>/dataset)
#   INBOX_DIR         (default $DATASET_DIR/Inbox)
#   TEST_EVERY        (default 8: image i goes to test when i mod 8 == 0)

set -euo pipefail
shopt -s nullglob

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DOWNSCALE_FACTOR="${DOWNSCALE_FACTOR:-4}"
DATASET_DIR="${DATASET_DIR:-$REPO_ROOT/dataset}"
INBOX_DIR="${INBOX_DIR:-$DATASET_DIR/Inbox}"
TEST_EVERY="${TEST_EVERY:-8}"

LOADER="colmap"
DATASET_ID="eth3d"
REQUIRED_KINDS=(undistorted scan_eval)
IMAGE_PREFIX="dslr_images_undistorted"

die() { echo "error: $*" >&2; exit 1; }

command -v 7z >/dev/null || die "7z not found (install p7zip-full)"
[[ -d "$INBOX_DIR" ]] || die "inbox not found: $INBOX_DIR"
[[ "$DOWNSCALE_FACTOR" =~ ^[0-9]+$ ]] || die "DOWNSCALE_FACTOR must be an integer, got '$DOWNSCALE_FACTOR'"

# Collect archives anywhere under the inbox (top level or in subfolders).
# Scene name: the part of the archive file name before "_dslr_".
declare -A scenes=()    # scene -> 1
declare -A archives=()  # "scene|kind" -> path
bad=0
while IFS= read -r -d '' f; do
    name="$(basename "$f")"
    scene="${name%%_dslr_*}"
    kind="${name#*_dslr_}"
    kind="${kind%.7z}"
    scenes["$scene"]=1
    key="$scene|$kind"
    if [[ -n "${archives[$key]:-}" ]]; then
        echo "error: $name found twice: '${archives[$key]}' and '$f'" >&2
        bad=1
    fi
    archives["$key"]="$f"
done < <(find "$INBOX_DIR" -type f -name '*_dslr_*.7z' -print0)
(( ${#scenes[@]} > 0 )) || die "no *_dslr_*.7z archives found in $INBOX_DIR"

# Check every scene is complete before touching anything.
for scene in "${!scenes[@]}"; do
    for kind in "${REQUIRED_KINDS[@]}"; do
        if [[ -z "${archives[$scene|$kind]:-}" ]]; then
            echo "error: scene '$scene' is missing ${scene}_dslr_${kind}.7z" >&2
            bad=1
        fi
    done
done
(( bad == 0 )) || die "problems in $INBOX_DIR, nothing was prepared"

# Extract an archive and move the content of its top-level <scene>/ folder into dest.
extract_into() {
    local archive="$1" scene="$2" dest="$3" tmp
    tmp="$(mktemp -d "$DATASET_DIR/.extract-${scene}.XXXXXX")"
    7z x -y -bso0 -bsp0 -o"$tmp" "$archive"
    [[ -d "$tmp/$scene" ]] || { rm -rf "$tmp"; die "$(basename "$archive") has no top-level '$scene/' folder"; }
    mkdir -p "$dest"
    find "$tmp/$scene" -mindepth 1 -maxdepth 1 -exec mv -t "$dest" {} +
    rm -rf "$tmp"
}

prepare_scene() {
    local scene="$1"
    local out="$DATASET_DIR/$scene"
    local staging="$out/.undistorted"

    echo "==> $scene"
    rm -rf "$out"
    mkdir -p "$out"

    echo "    extracting ${scene}_dslr_scan_eval.7z -> $scene/"
    extract_into "${archives[$scene|scan_eval]}" "$scene" "$out"

    echo "    extracting ${scene}_dslr_undistorted.7z -> $scene/"
    extract_into "${archives[$scene|undistorted]}" "$scene" "$staging"

    local calib="$staging/dslr_calibration_undistorted"
    local images="$staging/images/$IMAGE_PREFIX"
    [[ -d "$calib" ]] || die "$scene: archive has no dslr_calibration_undistorted/"
    [[ -d "$images" ]] || die "$scene: archive has no images/$IMAGE_PREFIX/"

    mv "$calib" "$out/sparse"
    mv "$images" "$out/images"
    rm -rf "$staging"

    # Images are flat in images/, so drop the subfolder from the COLMAP image names.
    sed -i "s#${IMAGE_PREFIX}/##" "$out/sparse/images.txt"

    cat > "$out/nb-info.json" <<EOF
{
  "loader": "$LOADER",
  "id": "$DATASET_ID",
  "scene": "$scene",
  "downscale_factor": $DOWNSCALE_FACTOR
}
EOF

    # Split: sorted by name, image i is a test image when i mod TEST_EVERY == 0.
    : > "$out/train_list.txt"
    : > "$out/test_list.txt"
    local i=0 img
    while IFS= read -r img; do
        if (( i % TEST_EVERY == 0 )); then
            echo "$img" >> "$out/test_list.txt"
        else
            echo "$img" >> "$out/train_list.txt"
        fi
        i=$((i + 1))
    done < <(find "$out/images" -maxdepth 1 -type f -printf '%f\n' | LC_ALL=C sort)
    (( i > 0 )) || die "$scene: no images found"

    echo "    $i images: $(wc -l < "$out/train_list.txt") train, $(wc -l < "$out/test_list.txt") test"

    # Scene consumed: in each folder holding one of its archives, remove everything
    # named <scene>_dslr_* (archives and manually extracted copies), then drop
    # subfolders of the inbox that are left empty.
    echo "    removing ${scene}_dslr_* from inbox"
    local kind dir
    for kind in "${REQUIRED_KINDS[@]}"; do
        dir="$(dirname "${archives[$scene|$kind]}")"
        rm -rf -- "$dir/${scene}_dslr_"*
    done
    find "$INBOX_DIR" -mindepth 1 -depth -type d -empty -delete
}

mapfile -t sorted_scenes < <(printf '%s\n' "${!scenes[@]}" | LC_ALL=C sort)
for scene in "${sorted_scenes[@]}"; do
    prepare_scene "$scene"
done

echo "done"
