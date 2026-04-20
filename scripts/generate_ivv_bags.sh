#!/usr/bin/env bash
set -euo pipefail

VISNET_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS_DIR="$(cd "$VISNET_DIR/../.." && pwd)"
WORLD_DIR="${WORLD_OUTPUT_DIR:-/tmp/visnet_ivv_worlds}"
MANIFEST="${MANIFEST_PATH:-$WS_DIR/bags/ivv_manifest_$(date +%Y%m%d_%H%M%S).txt}"

mkdir -p "$WORLD_DIR" "$WS_DIR/bags"

if [[ $# -gt 0 ]]; then
  CONFIGS=("$@")
else
  CONFIGS=(A B C D E F G)
fi

CAMERA_LAYOUT_HEIGHT="${CAMERA_LAYOUT_HEIGHT:-2.0}"
TARGET_CENTER_X="${TARGET_CENTER_X:-0.0}"
TARGET_CENTER_Y="${TARGET_CENTER_Y:-0.0}"
TARGET_AMP_X="${TARGET_AMP_X:-0.35}"
TARGET_AMP_Y="${TARGET_AMP_Y:-0.25}"
TARGET_VERTICAL_AMP="${TARGET_VERTICAL_AMP:-0.0}"
TARGET_ANGULAR_RATE="${TARGET_ANGULAR_RATE:-0.35}"
BAG_DURATION_SEC="${BAG_DURATION_SEC:-60}"

trap '"$WS_DIR/run_pf_sim.sh" down >/dev/null 2>&1 || true' EXIT

config_params() {
  local cfg="$1"
  case "$cfg" in
    A) echo "5 10 5 baseline-close-range" ;;
    B) echo "5 20 10 baseline-higher-drone" ;;
    C) echo "10 20 10 wider-baseline" ;;
    D) echo "10 30 15 pushing-distance" ;;
    E) echo "10 50 25 stress-test" ;;
    F) echo "10 20 0 tilt-ground" ;;
    G) echo "10 20 20 tilt-up" ;;
    *)
      echo "Unknown config: $cfg" >&2
      return 1
      ;;
  esac
}

latest_bag_dir() {
  local prefix="$1"
  ls -td "$WS_DIR"/bags/"${prefix}"_* 2>/dev/null | head -n1
}

{
  echo "IVV dataset bag manifest"
  echo "Generated at: $(date --iso-8601=seconds)"
  echo "Duration: ${BAG_DURATION_SEC}s"
  echo "Trajectory center: (${TARGET_CENTER_X}, ${TARGET_CENTER_Y})"
  echo "Trajectory amplitudes: x=${TARGET_AMP_X}, y=${TARGET_AMP_Y}, z=${TARGET_VERTICAL_AMP}"
  echo "Trajectory angular rate: ${TARGET_ANGULAR_RATE}"
  echo
} >"$MANIFEST"

for cfg in "${CONFIGS[@]}"; do
  read -r layout_radius target_altitude look_at_z note < <(config_params "$cfg")
  world_path="$WORLD_DIR/ivv_config_${cfg}.sdf"
  bag_prefix="ivv_config_${cfg}"

  echo "Generating world for config ${cfg}..."
  python3 "$VISNET_DIR/scripts/generate_ivv_world.py" \
    --output "$world_path" \
    --layout-radius "$layout_radius" \
    --camera-height "$CAMERA_LAYOUT_HEIGHT" \
    --look-at-z "$look_at_z"

  echo "Capturing rosbag for config ${cfg}..."
  SIM_WORLD_SDF="$world_path" \
  CAMERA_LAYOUT_RADIUS="$layout_radius" \
  CAMERA_LAYOUT_HEIGHT="$CAMERA_LAYOUT_HEIGHT" \
  CAMERA_LOOK_AT_X=0.0 \
  CAMERA_LOOK_AT_Y=0.0 \
  CAMERA_LOOK_AT_Z="$look_at_z" \
  TARGET_CENTER_X="$TARGET_CENTER_X" \
  TARGET_CENTER_Y="$TARGET_CENTER_Y" \
  TARGET_ALTITUDE="$target_altitude" \
  TARGET_AMP_X="$TARGET_AMP_X" \
  TARGET_AMP_Y="$TARGET_AMP_Y" \
  TARGET_VERTICAL_AMP="$TARGET_VERTICAL_AMP" \
  TARGET_ANGULAR_RATE="$TARGET_ANGULAR_RATE" \
  BAG_DURATION_SEC="$BAG_DURATION_SEC" \
  BAG_PREFIX="$bag_prefix" \
  "$WS_DIR/run_pf_sim.sh" capture60

  bag_dir="$(latest_bag_dir "$bag_prefix")"
  {
    echo "Config ${cfg}:"
    echo "  bag: ${bag_dir:-missing}"
    echo "  world: $world_path"
    echo "  layout_radius: $layout_radius"
    echo "  camera_height: $CAMERA_LAYOUT_HEIGHT"
    echo "  target_altitude: $target_altitude"
    echo "  look_at_z: $look_at_z"
    echo "  note: $note"
    if [[ "$cfg" == "F" ]]; then
      echo "  warning: config F may place the drone outside the rendered camera FOV with the current lens model."
    fi
    echo
  } >>"$MANIFEST"
done

echo "Manifest written to: $MANIFEST"
