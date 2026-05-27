#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <segment_id> <gpu_id> [num_steps]" >&2
  exit 2
fi

SEGMENT="$1"
GPU_ID="$2"
NUM_STEPS="${3:-35}"

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${PROJECT_ROOT}/outputs/waymo_front_3clips/${SEGMENT}"
ANCHOR_PATH="${OUT_DIR}/anchor/FRONT_frame000.png"
RENDER_DIR="${OUT_DIR}/rendered"
GEN_DIR="${OUT_DIR}/generated"
LOG_DIR="${OUT_DIR}/logs"
VIDEO_NAME="front_steps${NUM_STEPS}"

mkdir -p "${GEN_DIR}" "${LOG_DIR}"

set +u
source "/home/ubuntu/miniconda3/bin/activate" cosmos-predict1
set -u
cd "${PROJECT_ROOT}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" CUDA_HOME="${CONDA_PREFIX}" PYTHONPATH="${PROJECT_ROOT}" \
python cosmos_predict1/diffusion/inference/diffusion_only.py \
  --checkpoint_dir checkpoints \
  --input_image_path "${ANCHOR_PATH}" \
  --rendered_tensor_dir "${RENDER_DIR}" \
  --rendered_images_path rendered_warp_images.pt \
  --rendered_masks_path rendered_warp_masks.pt \
  --video_save_folder "${GEN_DIR}" \
  --video_save_name "${VIDEO_NAME}" \
  --prompt "A video captured from a front-facing camera mounted on a car driving on a road." \
  --num_steps "${NUM_STEPS}" \
  --guidance 1 \
  --height 704 \
  --width 1280 \
  --fps 24 \
  --disable_guardrail \
  --disable_prompt_encoder \
  --offload_diffusion_transformer \
  --offload_tokenizer \
  --offload_text_encoder_model \
  --offload_prompt_upsampler \
  --offload_guardrail_models \
  --save_output_video_numpy \
  2>&1 | tee "${LOG_DIR}/diffusion_steps${NUM_STEPS}.log"

python - <<PY
from pathlib import Path
import cv2
import numpy as np

clip = Path("${PROJECT_ROOT}") / "waymo_preprocessed" / "${SEGMENT}" / "FRONT"
gen_path = Path("${GEN_DIR}") / "${VIDEO_NAME}.mp4"
contact_path = Path("${GEN_DIR}") / "${VIDEO_NAME}_contact_sheet.jpg"
compare_path = Path("${GEN_DIR}") / "${VIDEO_NAME}_source_vs_generated.jpg"

real = np.load(clip / "videos/FRONT.npy", mmap_mode="r")
cap = cv2.VideoCapture(str(gen_path))
count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if count <= 0:
    raise SystemExit(f"Could not read generated video: {gen_path}")

indices = np.linspace(0, max(min(real.shape[0], count) - 1, 0), 8).astype(int)
generated_frames = []
for idx in indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    if ok:
        frame = cv2.resize(frame, (320, 176))
        cv2.putText(frame, f"f{idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        generated_frames.append(frame)

while len(generated_frames) < 8:
    generated_frames.append(np.zeros_like(generated_frames[0]))
sheet = np.vstack([np.hstack(generated_frames[:4]), np.hstack(generated_frames[4:8])])
cv2.imwrite(str(contact_path), sheet)

cap = cv2.VideoCapture(str(gen_path))
indices = np.linspace(0, max(min(real.shape[0], count) - 1, 0), 6).astype(int)
rows = []
for label, kind in [("real", "real"), ("gen", "gen")]:
    row_frames = []
    for idx in indices:
        if kind == "real":
            frame = real[idx]
        else:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                frame = np.zeros_like(real[0])
        frame = cv2.resize(frame, (256, 144))
        cv2.putText(frame, f"{label} f{idx}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        row_frames.append(frame)
    rows.append(np.hstack(row_frames))
cap.release()
cv2.imwrite(str(compare_path), np.vstack(rows))
print(contact_path)
print(compare_path)
PY
