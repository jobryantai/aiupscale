#!/bin/bash
shopt -s nocaseglob nullglob
set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

INPUT_DIR="$BASE_DIR/inputfile"
WORK_INPUT_FRAMES="$BASE_DIR/workspaces/inputframes"
WORK_OUTPUT_FRAMES="$BASE_DIR/workspaces/outputframes"
FINAL_OUTPUT_DIR="$BASE_DIR/outputfile"

mkdir -p "$INPUT_DIR" "$WORK_INPUT_FRAMES" "$WORK_OUTPUT_FRAMES" "$FINAL_OUTPUT_DIR"

if [ -d "venv" ]; then
source venv/bin/activate
elif [ -d ".venv" ]; then
source .venv/bin/activate
fi

VIDEO_FILE=$(find "$INPUT_DIR" -maxdepth 1 \( -name "*.mov" -o -name "*.MOV" -o -name "*.mp4" -o -name "*.MP4" -o -name "*.avi" -o -name "*.AVI" \) | head -n 1)
if [ -z "$VIDEO_FILE" ]; then
echo "Error: No video file found in $INPUT_DIR!"
exit 1
fi

VIDEO_FILENAME=$(basename -- "$VIDEO_FILE")
VIDEO_NAME_NO_EXT="${VIDEO_FILENAME%.*}"

FRAMES_DIR="$WORK_INPUT_FRAMES/$VIDEO_NAME_NO_EXT"
OUTPUT_FRAMES_DIR="$WORK_OUTPUT_FRAMES/$VIDEO_NAME_NO_EXT"
mkdir -p "$FRAMES_DIR" "$OUTPUT_FRAMES_DIR"

echo "Found source video: $VIDEO_FILENAME"
echo "Input frames directory: $FRAMES_DIR"
echo "Output frames directory: $OUTPUT_FRAMES_DIR"

if ! command -v ffmpeg &> /dev/null; then
sudo apt update && sudo apt install -y ffmpeg
fi

show_progress() {
local current="${1:-0}"
local total="${2:-0}"
local start_ts="${3:-$(date +%s)}"
local label="${4:-Upscaling}"

if [ "$total" -le 0 ]; then
    return
fi

local now_ts elapsed pct remaining eta_str
now_ts=$(date +%s)
elapsed=$((now_ts - start_ts))
[ "$elapsed" -lt 1 ] && elapsed=1
pct=$((current * 100 / total))

if [ "$current" -gt 0 ]; then
    remaining=$(( (elapsed * (total - current)) / current ))
    eta_str=$(printf "%02d:%02d:%02d" $((remaining / 3600)) $(((remaining % 3600) / 60)) $((remaining % 60)))
else
    eta_str="--:--:--"
fi

printf "\r[%s] %d/%d (%d%%) | ETA: %s" "$label" "$current" "$total" "$pct" "$eta_str"
if [ "$current" -ge "$total" ]; then
    echo ""
fi
}

EXTRACT_DONE_MARKER="$FRAMES_DIR/.extraction_complete"
if [ ! -f "$EXTRACT_DONE_MARKER" ]; then
find "$FRAMES_DIR" -maxdepth 1 -type f -name "*.png" -delete
echo "Extracting frames..."
ffmpeg -i "$VIDEO_FILE" -qscale:v 1 "$FRAMES_DIR/%08d.png"
touch "$EXTRACT_DONE_MARKER"
else
echo "Resuming: frames already extracted in $FRAMES_DIR"
fi

STAGE_DIR="$BASE_DIR/workspaces/.pending_frames/$VIDEO_NAME_NO_EXT"
rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

SCAN_STATS=$(python3 - "$FRAMES_DIR" "$OUTPUT_FRAMES_DIR" "$STAGE_DIR" << 'PYSCAN'
import os, sys

in_dir, out_dir, stage_dir = sys.argv[1], sys.argv[2], sys.argv[3]

with os.scandir(in_dir) as it:
    in_names = sorted(e.name for e in it if e.name.lower().endswith(".png") and e.is_file())

with os.scandir(out_dir) as it:
    out_names = {e.name for e in it if e.name.lower().endswith(".png") and e.is_file()}

already_done = 0
pending_count = 0
for name in in_names:
    if name in out_names:
        already_done += 1
    else:
        src = os.path.join(in_dir, name)
        dst = os.path.join(stage_dir, name)
        os.symlink(src, dst)
        pending_count += 1

print(f"{len(in_names)} {already_done} {pending_count}")
PYSCAN
)

read -r TOTAL_FRAMES ALREADY_DONE PENDING_COUNT <<< "$SCAN_STATS"

if [ "$TOTAL_FRAMES" -eq 0 ]; then
    echo "Error: No extracted frames found in $FRAMES_DIR!"
    exit 1
fi

echo "Upscaling frames ($ALREADY_DONE already done, $PENDING_COUNT remaining of $TOTAL_FRAMES)..."
START_TS=$(date +%s)
show_progress "$ALREADY_DONE" "$TOTAL_FRAMES" "$START_TS" "Upscaling"

if [ "$PENDING_COUNT" -gt 0 ]; then
STAGE_OUT_DIR="$BASE_DIR/workspaces/.pending_out/$VIDEO_NAME_NO_EXT"
rm -rf "$STAGE_OUT_DIR"
mkdir -p "$STAGE_OUT_DIR"

python3 upscale_cuda.py "$STAGE_DIR" "$STAGE_OUT_DIR" "4" &
UPSCALE_PID=$!

while kill -0 "$UPSCALE_PID" 2>/dev/null; do
    NEW_DONE=$(find "$STAGE_OUT_DIR" -maxdepth 1 -type f -name "*.png" 2>/dev/null | wc -l)
    CURRENT_TOTAL=$((ALREADY_DONE + NEW_DONE))
    [ "$CURRENT_TOTAL" -gt "$TOTAL_FRAMES" ] && CURRENT_TOTAL="$TOTAL_FRAMES"
    show_progress "$CURRENT_TOTAL" "$TOTAL_FRAMES" "$START_TS" "Upscaling"
    sleep 2
done

wait "$UPSCALE_PID"

find "$STAGE_OUT_DIR" -maxdepth 1 -type f -name "*.png" -exec mv -f {} "$OUTPUT_FRAMES_DIR/" +
rm -rf "$STAGE_DIR" "$STAGE_OUT_DIR"
fi

FINAL_DONE=$(find "$OUTPUT_FRAMES_DIR" -maxdepth 1 -type f -name "*.png" | wc -l)
show_progress "$FINAL_DONE" "$TOTAL_FRAMES" "$START_TS" "Upscaling"

FINAL_OUTPUT="$FINAL_OUTPUT_DIR/${VIDEO_NAME_NO_EXT}_upscaled.mp4"
if [ ! -f "$FINAL_OUTPUT" ]; then
echo "Stitching frames into $FINAL_OUTPUT..."
FPS=$(ffprobe -v 0 -select_streams v:0 -show_entries stream=r_frame_rate -of default=noprint_wrappers=1:nokey=1 "$VIDEO_FILE")

    ffmpeg -y -framerate "$FPS" -i "$OUTPUT_FRAMES_DIR/%08d.png" -i "$VIDEO_FILE" -map 0:v:0 -map "1:a?" -c:v h264_nvenc -preset p4 -cq 19 -b:v 0 -pix_fmt yuv420p -c:a aac -b:a 192k "$FINAL_OUTPUT"
else
echo "Final output already exists: $FINAL_OUTPUT"
fi

echo "Done! Final output saved to: $FINAL_OUTPUT"
