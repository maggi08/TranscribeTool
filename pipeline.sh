#!/usr/bin/env bash
# =============================================================================
# pipeline.sh — one-shot: channel → links.txt → MP4s → transcripts
#
# Usage:
#   ./pipeline.sh <channel> <output_dir> [--limit N] [--tabs videos,shorts,streams] [--frames]
#
# Example:
#   ./pipeline.sh @ja_wizu ~/videos/ja_wizu
#   ./pipeline.sh @ja_wizu ~/videos/ja_wizu --limit 3        # smoke test
#   ./pipeline.sh @ja_wizu ~/videos/ja_wizu --frames         # + key frames, OCR, .srt
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ $# -lt 2 ]; then
    echo "Usage: $0 <channel> <output_dir> [--limit N] [--tabs ...]"
    echo ""
    echo "Example:"
    echo "  $0 @channelname ~/videos/channelname"
    echo "  $0 @channelname ~/videos/channelname --limit 3"
    exit 1
fi

CHANNEL="$1"
OUTPUT_DIR="$2"
shift 2

# --frames is ours; everything else goes to parse.sh.
FRAMES=0
PARSE_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--frames" ]; then FRAMES=1; else PARSE_ARGS+=("$arg"); fi
done

mkdir -p "$OUTPUT_DIR"
LINKS="$OUTPUT_DIR/links.txt"
STEPS=3; [ "$FRAMES" = 1 ] && STEPS=4

echo ""
echo "### [1/$STEPS] Parsing channel: $CHANNEL"
"$SCRIPT_DIR/parse.sh" "$CHANNEL" -o "$LINKS" ${PARSE_ARGS[@]+"${PARSE_ARGS[@]}"}

echo ""
if [ "$FRAMES" = 1 ]; then
    # Frames need the picture, so video instead of the usual audio-only download.
    echo "### [2/$STEPS] Downloading video to: $OUTPUT_DIR"
    "$SCRIPT_DIR/download.sh" "$LINKS" -o "$OUTPUT_DIR"
    echo ""
    echo "### [3/$STEPS] Transcribing (+ timed .srt): $OUTPUT_DIR"
    "$SCRIPT_DIR/transcribe.sh" "$OUTPUT_DIR" --srt
    echo ""
    echo "### [4/$STEPS] Key frames + OCR: $OUTPUT_DIR"
    "$SCRIPT_DIR/frames.sh" "$OUTPUT_DIR"
else
    echo "### [2/$STEPS] Downloading audio to: $OUTPUT_DIR"
    "$SCRIPT_DIR/download.sh" --audio-only "$LINKS" -o "$OUTPUT_DIR"
    echo ""
    echo "### [3/$STEPS] Transcribing: $OUTPUT_DIR"
    "$SCRIPT_DIR/transcribe.sh" "$OUTPUT_DIR"
fi

echo ""
echo "### Pipeline complete."
echo "    Links:       $LINKS"
echo "    Media:       $OUTPUT_DIR"
echo "    Transcripts: $OUTPUT_DIR/*.txt"
if [ "$FRAMES" = 1 ]; then
    echo "    Timelines:   $OUTPUT_DIR/*.frames.md"
fi
