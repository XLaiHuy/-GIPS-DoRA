#!/usr/bin/env bash
set -euo pipefail

# Single-command GCP 1x L4 24GB + 375GB Local NVMe SSD runner for GIPS-DoRA Phase 2 Full Study (32 runs).

PLAN_PATH="${PLAN_PATH:-configs/generation_plan_5seen_9unseen_vllm.json}"
HUMAN_SPLITS_DIR="${HUMAN_SPLITS_DIR:-data/splits_stage2_ready}"
DEFAULT_CF="data/counterfactual_stage2_v2/counterfactual_records_dedup.jsonl"
if [ ! -f "${DEFAULT_CF}" ]; then
  DEFAULT_CF="data/counterfactual_stage2_v2/counterfactual_records.jsonl"
fi
COUNTERFACTUAL_FILE="${COUNTERFACTUAL_FILE:-${DEFAULT_CF}}"
HYBRID_FILE="${HYBRID_FILE:-data/hybrid_stage2_v4/hybrid_sequences.jsonl}"
OUT_BASE="${OUT_BASE:-outputs/full_study_phase2}"
PREFIX_CACHE_DIR="${PREFIX_CACHE_DIR:-/mnt/nvme/prefix_cache}"
PY_BIN="${PY_BIN:-python3}"
EPOCHS_OVERRIDE="${EPOCHS_OVERRIDE:-}"
MIN_EPOCHS_OVERRIDE="${MIN_EPOCHS_OVERRIDE:-}"
QWEN_BATCH_SIZE="${QWEN_BATCH_SIZE:-}"
GCS_SYNC_URI="${GCS_SYNC_URI:-}"

mkdir -p "${OUT_BASE}"

sync_to_gcs() {
  if [ -n "${GCS_SYNC_URI}" ] && command -v gcloud >/dev/null 2>&1; then
    echo "[SYNC] Syncing reports to ${GCS_SYNC_URI}..."
    gcloud storage rsync -r "${OUT_BASE}" "${GCS_SYNC_URI}" || true
  fi
}

echo "[1/6] Verifying GPU, NVMe mount, and pinned packages..."
nvidia-smi || true
if [ ! -d "/mnt/nvme" ] || ! mountpoint -q /mnt/nvme; then
  echo "FATAL: /mnt/nvme is not mounted; refusing to write prefix cache onto boot disk!" >&2
  exit 2
fi
mkdir -p "${PREFIX_CACHE_DIR}" "${HF_HOME:-/mnt/nvme/hf_cache}"
export HF_HOME="${HF_HOME:-/mnt/nvme/hf_cache}"

"${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed \
  "torch>=2.5,<3.0" \
  "transformers>=4.51.0,<4.52.0" \
  "sentencepiece>=0.2.0,<0.3" \
  "protobuf>=4.25,<6.0" \
  "scikit-learn>=1.5,<1.7" \
  "numpy>=1.26,<2.3" \
  "scipy>=1.13,<1.16" \
  "tqdm>=4.66,<5.0" \
  "bitsandbytes>=0.43.0,<0.47" \
  "accelerate>=0.30.0,<1.6" \
  "python-dotenv>=1.0,<2.0" \
  "httpx>=0.27,<0.29"

EXTRA_STAGE_ARGS=()
if [ -n "${EPOCHS_OVERRIDE}" ]; then
  EXTRA_STAGE_ARGS+=(--epochs-override "${EPOCHS_OVERRIDE}")
fi
if [ -n "${MIN_EPOCHS_OVERRIDE}" ]; then
  EXTRA_STAGE_ARGS+=(--min-epochs-override "${MIN_EPOCHS_OVERRIDE}")
fi
QWEN_EXTRA_ARGS=(${EXTRA_STAGE_ARGS[@]+"${EXTRA_STAGE_ARGS[@]}"})
if [ -n "${QWEN_BATCH_SIZE}" ]; then
  QWEN_EXTRA_ARGS+=(--qwen-batch-size "${QWEN_BATCH_SIZE}")
fi

echo "[2/6] Running Classical & Deep Learning Baselines (9 runs, balanced CRF marginals)..."
"${PY_BIN}" scripts/run_baselines.py \
  --models tfidf_svm textcnn bilstm_crf \
  --seeds 42 43 44 \
  --balance-classes \
  --batch-size 64 \
  --plan "${PLAN_PATH}" \
  --human-splits-dir "${HUMAN_SPLITS_DIR}" \
  --counterfactual-files "${COUNTERFACTUAL_FILE}" \
  --hybrid-files "${HYBRID_FILE}" \
  --output-dir "${OUT_BASE}/baselines"
sync_to_gcs

echo "[3/6] Running PEFT Encoder Full Study (XLM-RoBERTa-large, 13 runs + Geometry Sweep)..."
"${PY_BIN}" scripts/run_stage4_experiments.py \
  --profile gcp_full_xlmr \
  --plan "${PLAN_PATH}" \
  --human-splits-dir "${HUMAN_SPLITS_DIR}" \
  --counterfactual-file "${COUNTERFACTUAL_FILE}" \
  --hybrid-file "${HYBRID_FILE}" \
  --prefix-cache-dir "${PREFIX_CACHE_DIR}" \
  --output-root "${OUT_BASE}/xlmr_large" \
  ${EXTRA_STAGE_ARGS[@]+"${EXTRA_STAGE_ARGS[@]}"}
sync_to_gcs

echo "[4/6] Cleaning temporary XLM-R NVMe prefix cache before Qwen tier..."
rm -rf "${PREFIX_CACHE_DIR:?}/"*

echo "[5/6] Running PEFT Decoder LLM Full Study (Qwen2.5-3B, 10 runs + Geometry Sweep)..."
"${PY_BIN}" scripts/run_stage4_experiments.py \
  --profile gcp_full_qwen3b \
  --plan "${PLAN_PATH}" \
  --human-splits-dir "${HUMAN_SPLITS_DIR}" \
  --counterfactual-file "${COUNTERFACTUAL_FILE}" \
  --hybrid-file "${HYBRID_FILE}" \
  --prefix-cache-dir "${PREFIX_CACHE_DIR}" \
  --output-root "${OUT_BASE}/qwen25_3b" \
  ${QWEN_EXTRA_ARGS[@]+"${QWEN_EXTRA_ARGS[@]}"}
rm -rf "${PREFIX_CACHE_DIR:?}/"*
sync_to_gcs

echo "[6/6] Aggregating Paper Tables (Markdown + LaTeX + 10,000 Document Bootstrap)..."
"${PY_BIN}" scripts/aggregate_full_study_paper.py \
  --study-root "${OUT_BASE}" \
  --plan "${PLAN_PATH}" \
  --bootstrap-resamples 10000 \
  --require-document-bootstrap
sync_to_gcs

echo "[DONE] Packaging reports into ${OUT_BASE}/FULL_STUDY_REPORTS.zip..."
"${PY_BIN}" - <<PY
from pathlib import Path
import zipfile

base = Path("${OUT_BASE}")
zip_path = base / "FULL_STUDY_REPORTS.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.suffix in {".md", ".json", ".tex"}:
            zf.write(p, arcname=p.relative_to(base).as_posix())
print("Created:", zip_path)
PY
sync_to_gcs
