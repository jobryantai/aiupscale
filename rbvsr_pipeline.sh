#!/bin/bash

# Tunable inference & I/O settings (override via env when calling rbvsr_pipeline.sh)
MAX_SEQ_LEN="${MAX_SEQ_LEN:-${RBVSR_MAX_SEQ_LEN:-16}}"
SAVE_WORKERS="${SAVE_WORKERS:-${RBVSR_SAVE_WORKERS:-8}}"
CHUNK_TIMING="${CHUNK_TIMING:-${RBVSR_CHUNK_TIMING:-1}}"

shopt -s nocaseglob nullglob
set -e

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$BASE_DIR"

VENV_PY="$BASE_DIR/venv_rbvsr/bin/python"
UPSCALE_SCRIPT="$BASE_DIR/upscale_RBVSR_cuda.py"

if [ ! -x "$VENV_PY" ]; then
    echo "Error: Virtual environment Python not found or not executable at $VENV_PY"
    exit 1
fi

if [ ! -f "$UPSCALE_SCRIPT" ]; then
    echo "Error: Upscale script not found at $UPSCALE_SCRIPT"
    exit 1
fi

INPUT_DIR="$BASE_DIR/inputfile"
WORK_INPUT_FRAMES="$BASE_DIR/workspaces/inputframes"
WORK_OUTPUT_FRAMES="$BASE_DIR/workspaces/outputframes"
FINAL_OUTPUT_DIR="$BASE_DIR/outputfile"

mkdir -p "$INPUT_DIR" "$WORK_INPUT_FRAMES" "$WORK_OUTPUT_FRAMES" "$FINAL_OUTPUT_DIR"

# Keep venv_rbvsr first on PATH for any child tools/scripts
export PATH="$BASE_DIR/venv_rbvsr/bin:$PATH"
export MAX_SEQ_LEN SAVE_WORKERS CHUNK_TIMING

VIDEO_FILE=$(find "$INPUT_DIR" -maxdepth 1 \( -name "*.mov" -o -name "*.mp4" -o -name "*.avi" \) | head -n 1)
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

# ---------- 1. Extract frames only if needed ----------
EXTRACT_DONE_MARKER="$FRAMES_DIR/.extraction_complete"
if [ ! -f "$EXTRACT_DONE_MARKER" ]; then
    find "$FRAMES_DIR" -maxdepth 1 -type f -name "*.png" -delete
    echo "Extracting frames..."
    ffmpeg -i "$VIDEO_FILE" -qscale:v 1 "$FRAMES_DIR/%08d.png"
    touch "$EXTRACT_DONE_MARKER"
else
    echo "Resuming: frames already extracted in $FRAMES_DIR"
fi

# ---------- 2. Upscale frames with RealBasicVSR ----------
echo "Starting RealBasicVSR upscale..."
"$VENV_PY" -u "$UPSCALE_SCRIPT" "$FRAMES_DIR" "$OUTPUT_FRAMES_DIR"

# ---------- 3. Stitch upscaled frames into MP4 ----------
FPS="30000/1001"
if [ -n "${VIDEO_FILE:-}" ] && [ -f "$VIDEO_FILE" ]; then
    PROBED_FPS=$(ffprobe -v error -select_streams v:0 -show_entries stream=r_frame_rate -of default=nw=1:nk=1 "$VIDEO_FILE" 2>/dev/null || true)
    [ -n "$PROBED_FPS" ] && FPS="$PROBED_FPS"
fi

if [ -n "${TEST_FRAMES:-}" ]; then
    FINAL_OUTPUT="$FINAL_OUTPUT_DIR/${VIDEO_NAME_NO_EXT}_test_${TEST_FRAMES}f.mp4"
else
    FINAL_OUTPUT="$FINAL_OUTPUT_DIR/${VIDEO_NAME_NO_EXT}_upscaled.mp4"
fi

if [ ! -f "$FINAL_OUTPUT" ] || [ -n "${TEST_FRAMES:-}" ] || [ "${FORCE_STITCH:-0}" = "1" ]; then
    FFMPEG_ARGS=(
        -y
        -framerate "$FPS"
        -i "$OUTPUT_FRAMES_DIR/%08d.png"
    )
    if [ -n "${VIDEO_FILE:-}" ] && [ -f "$VIDEO_FILE" ]; then
        FFMPEG_ARGS+=(
            -i "$VIDEO_FILE"
            -map "0:v:0"
            -map "1:a?"
        )
    fi
    if [ -n "${TEST_FRAMES:-}" ]; then
        FFMPEG_ARGS+=(-frames:v "$TEST_FRAMES")
    fi
    FFMPEG_ARGS+=(
        -c:v h264_nvenc
        -preset p5
        -rc vbr
        -cq 23
        -b:v 0
        -pix_fmt yuv420p
    )
    if [ -n "${VIDEO_FILE:-}" ] && [ -f "$VIDEO_FILE" ]; then
        FFMPEG_ARGS+=(-c:a copy)
    fi
    FFMPEG_ARGS+=(
        -movflags +faststart
        "$FINAL_OUTPUT"
    )

    printf 'FFMPEG CMD:'
    printf ' %q' ffmpeg "${FFMPEG_ARGS[@]}"
    printf '
'
    ffmpeg "${FFMPEG_ARGS[@]}"
else
    echo "Final output already exists: $FINAL_OUTPUT"
fi

echo "Done! Final output saved to: $FINAL_OUTPUT"
echo "[PIPELINE] MAX_SEQ_LEN=$MAX_SEQ_LEN SAVE_WORKERS=$SAVE_WORKERS CHUNK_TIMING=$CHUNK_TIMING"
