#!/bin/bash

# ============================================================================
# Ablation Study Automation Script for Time-QMA on Agriculture Dataset
# ============================================================================
# Settings:
#   - Forecasting Horizons (pred_len): [6, 8, 10, 12]
#   - Lookback Window (seq_len):       8
#   - Label Window (label_len):        4
#
# Variants:
#   A. Full Model:      All modalities enabled
#   B. w/o Vision:      Disable vision modality
#   C. w/o News:        Disable news (dynamic) modality
#   D. w/o Prompt:      Disable prompt (static) modality
#   E. w/o Gating:      Replace gated fusion with concat fusion
# ============================================================================

set -e  # Exit immediately if any command fails (can be relaxed inside loop)

# ============================================================================
# 1. ENVIRONMENT SETUP
# ============================================================================

# GPU Configuration
export CUDA_VISIBLE_DEVICES=0

# Virtual environment directory
VENV_DIR="venv"

# Ensure logs directory exists
LOGS_DIR="logs/ablation_agri"
mkdir -p "$LOGS_DIR"

# Define Summary Report File
REPORT_FILE="$LOGS_DIR/summary_report.txt"

# Initialize Report File with Header
echo "========================================================" > "$REPORT_FILE"
echo "ABLATION STUDY SUMMARY REPORT - Time-QMA (Agriculture)" >> "$REPORT_FILE"
echo "Date: $(date)" >> "$REPORT_FILE"
echo "========================================================" >> "$REPORT_FILE"
echo "Variant | Horizon | Status | Extracted Metric (MSE)" >> "$REPORT_FILE"
echo "--------------------------------------------------------" >> "$REPORT_FILE"

# Project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# cd "$PROJECT_ROOT" 

echo "============================================================================"
echo "  Time-QMA Ablation Study - Agriculture Dataset"
echo "============================================================================"
echo "Project Root: $PWD"
echo "GPU: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Logs Directory: $LOGS_DIR"
echo "Report File: $REPORT_FILE"
echo "============================================================================"
echo ""

# ============================================================================
# 2. CREATE AND ACTIVATE PYTHON VIRTUAL ENVIRONMENT
# ============================================================================

echo "[SETUP] Setting up Python virtual environment..."

if [ ! -d "$VENV_DIR" ]; then
    echo "[SETUP] Creating virtual environment at: $VENV_DIR"
    python3 -m venv "$VENV_DIR" || { echo "ERROR: Could not create virtual environment"; exit 1; }
    
    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip setuptools wheel --quiet
    if [ -f "requirements.txt" ]; then
        pip install -r requirements.txt --quiet || { echo "ERROR: Could not install requirements"; exit 1; }
    fi
else
    echo "[SETUP] Using existing virtual environment at: $VENV_DIR"
    source "$VENV_DIR/bin/activate"
fi

echo "[SETUP] Virtual environment activated"
echo ""

# ============================================================================
# 3. EXPERIMENT CONFIGURATION
# ============================================================================

SEQ_LEN=8       
LABEL_LEN=4     
PRED_LENS=(6 8 10 12)

COMMON_ARGS="--domain Agriculture --auto_config --is_training 1 --seq_len $SEQ_LEN --label_len $LABEL_LEN"
# Format: "VariantName|SpecificArguments"
declare -a VARIANTS=(
    "Full_Model|--enable_vision 1 --enable_news 1 --enable_prompt 1 --fusion_type gated"
    "No_Vision|--enable_vision 0 --enable_news 1 --enable_prompt 1 --fusion_type gated"
    "No_News|--enable_vision 1 --enable_news 0 --enable_prompt 1 --fusion_type gated"
    "No_Prompt|--enable_vision 1 --enable_news 1 --enable_prompt 0 --fusion_type gated"
    "No_Gating|--enable_vision 1 --enable_news 1 --enable_prompt 1 --fusion_type concat"
)

# ============================================================================
# 4. RUN ABLATION STUDY
# ============================================================================

TOTAL_VARIANTS=${#VARIANTS[@]}
TOTAL_HORIZONS=${#PRED_LENS[@]}
TOTAL_RUNS=$((TOTAL_VARIANTS * TOTAL_HORIZONS))
CURRENT_RUN=0
FAILED=0

echo "Starting ablation study: $TOTAL_VARIANTS Variants x $TOTAL_HORIZONS Horizons = $TOTAL_RUNS Total Runs"
echo ""

for variant in "${VARIANTS[@]}"; do
    # Cắt chuỗi để lấy tên variant và tham số
    VARIANT_NAME="${variant%%|*}"
    VARIANT_ARGS="${variant##*|}"

    for horizon in "${PRED_LENS[@]}"; do
        CURRENT_RUN=$((CURRENT_RUN + 1))
        LOG_FILENAME="Agri_${VARIANT_NAME}_H${horizon}.log"
        LOG_FILE="$LOGS_DIR/${LOG_FILENAME}"

        echo "----------------------------------------------------------------------------"
        echo "  Run [$CURRENT_RUN/$TOTAL_RUNS] | Variant: $VARIANT_NAME | Horizon: $horizon"
        echo "----------------------------------------------------------------------------"
        
        CMD="python run.py $COMMON_ARGS $VARIANT_ARGS --pred_len $horizon"
        
        # Tạm tắt 'set -e' để bắt lỗi
        set +e
        if $CMD > "$LOG_FILE" 2>&1; then
            STATUS="SUCCESS"
            echo "[SUCCESS] Log: $LOG_FILE"
            
            # --- EXTRACT METRIC LOGIC ---
            # Tìm dòng chứa MSE cuối cùng
            METRIC=$(grep -i "MSE" "$LOG_FILE" | tail -n 1)
            
            if [ -z "$METRIC" ]; then METRIC="N/A (Check Log)"; fi
        else
            STATUS="FAILED"
            echo "[ERROR] Failed! See log for details."
            METRIC="Crashed"
            FAILED=$((FAILED + 1))
        fi
        set -e

        # Ghi vào file báo cáo
        printf "%-12s | H%-3s | %-7s | %s\n" "$VARIANT_NAME" "$horizon" "$STATUS" "$METRIC" >> "$REPORT_FILE"
    done
    echo ""
done

# ============================================================================
# 5. SUMMARY
# ============================================================================

echo "============================================================================"
echo "  Ablation Study Finished"
echo "============================================================================"
echo "Total Runs Planned: $TOTAL_RUNS"
echo "Failures: $FAILED"
echo "Report saved to: $REPORT_FILE"
echo ""
echo "--- QUICK PREVIEW OF REPORT ---"
cat "$REPORT_FILE"
echo "============================================================================"