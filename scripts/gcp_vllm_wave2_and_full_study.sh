#!/usr/bin/env bash
set -euo pipefail

# Self-hosted vLLM Wave 2 generator (+ optional Full Study runner) for GCP 1x NVIDIA L4 24GB Spot VM.
# Defaults to RUN_FULL_STUDY=0 (generate Wave 2 data, package WAVE2_VLLM_DATA.zip, optionally sync to GCS,
# and optionally shutdown VM via AUTO_SHUTDOWN=1 to avoid idle compute costs).

PLAN_PATH="${PLAN_PATH:-configs/generation_plan_5seen_9unseen_vllm.json}"
HUMAN_SPLITS_DIR="${HUMAN_SPLITS_DIR:-data/splits_stage2_ready}"
CF_DIR="${CF_DIR:-data/counterfactual_stage2_v2}"
MANIFEST_FILE="${MANIFEST_FILE:-${CF_DIR}/wave2_vllm_seen_manifest.jsonl}"
OUT_DIR="${OUT_DIR:-outputs/wave2_vllm}"
PY_BIN="${PY_BIN:-python3}"
VLLM_WORKERS="${VLLM_WORKERS:-16}"
IN_FLIGHT="${IN_FLIGHT:-32}"
VLLM_PORT="${VLLM_PORT:-8000}"
GCS_SYNC_URI="${GCS_SYNC_URI:-}"
RUN_FULL_STUDY="${RUN_FULL_STUDY:-0}"
AUTO_SHUTDOWN="${AUTO_SHUTDOWN:-0}"

mkdir -p "${OUT_DIR}"

VLLM_PID=""
cleanup_vllm() {
  if [ -n "${VLLM_PID}" ] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[vLLM] Stopping server PID=${VLLM_PID}..."
    kill "${VLLM_PID}" || true
    for _ in $(seq 1 30); do
      if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        break
      fi
      sleep 1
    done
    kill -9 "${VLLM_PID}" 2>/dev/null || true
    VLLM_PID=""
    sleep 3
  fi
}
trap cleanup_vllm EXIT

sync_path_to_gcs() {
  local src_path="$1"
  if [ -n "${GCS_SYNC_URI}" ] && command -v gcloud >/dev/null 2>&1; then
    echo "[SYNC] Uploading ${src_path} -> ${GCS_SYNC_URI}..."
    gcloud storage cp "${src_path}" "${GCS_SYNC_URI}/" || true
  fi
}

serve_and_generate() {
  local model_id="$1"
  local extra_flags="$2"
  local safe_name
  safe_name="$(echo "${model_id}" | tr '/:' '__')"
  local vllm_log="${OUT_DIR}/vllm_${safe_name}.log"

  echo "[vLLM] Launching ${model_id} on port ${VLLM_PORT}..."
  # shellcheck disable=SC2086
  "${PY_BIN}" -m vllm.entrypoints.openai.api_server \
    --model "${model_id}" \
    --port "${VLLM_PORT}" \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    ${extra_flags} > "${vllm_log}" 2>&1 &
  VLLM_PID=$!

  local ready=0
  for _ in $(seq 1 450); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "[ERROR] vLLM exited unexpectedly for ${model_id}. Tail of ${vllm_log}:"
      tail -n 50 "${vllm_log}" || true
      exit 1
    fi
    if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 2
  done
  if [ "${ready}" -ne 1 ]; then
    echo "[ERROR] Timed out waiting for vLLM server (${model_id})."
    tail -n 50 "${vllm_log}" || true
    exit 1
  fi
  echo "[vLLM] ${model_id} ready. Generating counterfactuals (workers=${VLLM_WORKERS})..."

  VLLM_BASE_URL="http://127.0.0.1:${VLLM_PORT}/v1" \
  VLLM_API_KEY="vllm-local" \
  GENERATION_MAX_IN_FLIGHT_PER_KEY="${IN_FLIGHT}" \
  "${PY_BIN}" scripts/run_counterfactual_gen.py \
    --split all \
    --splits-dir "${HUMAN_SPLITS_DIR}" \
    --output-dir "${CF_DIR}" \
    --manifest "${MANIFEST_FILE}" \
    --manifest-models "${model_id}" \
    --claim-extractors "${model_id}" \
    --fallback-claim-extractor "${model_id}" \
    --reuse-any-cached-skeleton \
    --workers "${VLLM_WORKERS}" \
    --model-workers 1

  cleanup_vllm
}

echo "[1/4] Verifying GPU & installing vLLM + runtime dependencies..."
nvidia-smi
if ! "${PY_BIN}" -c "import vllm" >/dev/null 2>&1; then
  "${PY_BIN}" -m pip install -q --upgrade vllm httpx pydantic python-dotenv tqdm transformers sentencepiece protobuf
fi

echo "[2/4] Wave 2 Seen #4: THUDM/glm-4-9b-chat..."
serve_and_generate "THUDM/glm-4-9b-chat" "--dtype auto --trust-remote-code"

echo "[3/4] Wave 2 Seen #5: microsoft/phi-4 (FP8 on L4 24GB)..."
serve_and_generate "microsoft/phi-4" "--quantization fp8 --enforce-eager"

echo "[4/4] Packaging Wave 2 data archive..."
DATA_ZIP="${OUT_DIR}/WAVE2_VLLM_DATA.zip"
"${PY_BIN}" - <<PY
from pathlib import Path
import zipfile

cf_dir = Path("${CF_DIR}")
out_zip = Path("${DATA_ZIP}")
targets = [
    cf_dir / "counterfactual_records.jsonl",
    cf_dir / "quarantine.jsonl",
    cf_dir / "counterfactual_train_THUDM_glm-4-9b-chat.jsonl",
    cf_dir / "counterfactual_dev_THUDM_glm-4-9b-chat.jsonl",
    cf_dir / "counterfactual_train_microsoft_phi-4.jsonl",
    cf_dir / "counterfactual_dev_microsoft_phi-4.jsonl",
]
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for p in targets:
        if p.is_file():
            zf.write(p, arcname=p.as_posix())
print("Created:", out_zip)
PY
sync_path_to_gcs "${DATA_ZIP}"

if [ "${RUN_FULL_STUDY}" = "1" ]; then
  echo "[FULL STUDY] Preparing clean dedup + Hybrid v4 + launching Full Study..."
  "${PY_BIN}" scripts/prepare_full_study_bundle.py \
    --plan "${PLAN_PATH}" \
    --human-splits-dir "${HUMAN_SPLITS_DIR}" \
    --counterfactual-file "${CF_DIR}/counterfactual_records.jsonl" \
    --quarantine-file "${CF_DIR}/quarantine.jsonl" \
    --skip-bundle
  PLAN_PATH="${PLAN_PATH}" \
  COUNTERFACTUAL_FILE="${CF_DIR}/counterfactual_records_dedup.jsonl" \
  GCS_SYNC_URI="${GCS_SYNC_URI}" \
    bash scripts/gcp_launch_full_study.sh
fi

if [ "${AUTO_SHUTDOWN}" = "1" ]; then
  echo "[SHUTDOWN] Work complete. Shutting down VM to stop compute billing..."
  sudo shutdown -h now || true
fi
