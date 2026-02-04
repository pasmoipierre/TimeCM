#!/bin/bash
# TimeCM Experiment Runner - Reproduces mm-tsflib benchmark results
# Usage: ./scripts/run_experiments.sh [Domain] [pred_len]

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Training hyperparameters
BATCH_SIZE=32
TRAIN_EPOCHS=10
PATIENCE=5
LEARNING_RATE=0.0001
SEED=2024
D_MODEL=64
N_HEADS=8
E_LAYERS=2
D_FF=256

ROOT_PATH="./data/"
CHECKPOINT_BASE="./checkpoints"
RESULTS_FILE="./results/results.csv"

# Domain configurations
declare -A MONTHLY_DOMAINS=(["Agriculture"]="Algriculture" ["Climate"]="Climate" ["Economy"]="Economy" ["Security"]="Security" ["SocialGood"]="SocialGood" ["Traffic"]="Traffic")
MONTHLY_SEQ_LEN=8
MONTHLY_LABEL_LEN=4
MONTHLY_PRED_LENS=(6 8 10 12)

declare -A WEEKLY_DOMAINS=(["Energy"]="Energy" ["Health_US"]="Public_Health")
WEEKLY_SEQ_LEN=24
WEEKLY_LABEL_LEN=12
WEEKLY_PRED_LENS=(12 24 36 48)

declare -A DAILY_DOMAINS=(["Environment"]="Environment")
DAILY_SEQ_LEN=96
DAILY_LABEL_LEN=48
DAILY_PRED_LENS=(48 96 192 336)

print_header() { echo -e "\n${BLUE}═══════════════════════════════════════${NC}\n${BLUE}  $1${NC}\n${BLUE}═══════════════════════════════════════${NC}"; }

run_experiment() {
    local DOMAIN=$1 FOLDER=$2 SEQ_LEN=$3 LABEL_LEN=$4 PRED_LEN=$5 PERIODICITY=$6 FREQ=$7
    local CHECKPOINT_DIR="${CHECKPOINT_BASE}/${DOMAIN}_H${PRED_LEN}"
    
    echo -e "${YELLOW}► ${DOMAIN} | seq=${SEQ_LEN}, pred=${PRED_LEN}${NC}"
    mkdir -p "${CHECKPOINT_BASE}" "$(dirname ${RESULTS_FILE})"
    
    [ -f "${CHECKPOINT_DIR}/checkpoint.pth" ] && { echo -e "${GREEN}  ✓ Already completed${NC}"; return 0; }
    
    python run.py --is_training 1 --data_format mmtsflib --root_path "${ROOT_PATH}" \
        --domain "${DOMAIN}" --checkpoints "${CHECKPOINT_DIR}/" \
        --seq_len ${SEQ_LEN} --label_len ${LABEL_LEN} --pred_len ${PRED_LEN} \
        --periodicity ${PERIODICITY} --freq "${FREQ}" \
        --batch_size ${BATCH_SIZE} --train_epochs ${TRAIN_EPOCHS} --patience ${PATIENCE} \
        --learning_rate ${LEARNING_RATE} --d_model ${D_MODEL} --n_heads ${N_HEADS} \
        --e_layers ${E_LAYERS} --d_ff ${D_FF} --features S --target OT --seed ${SEED}
}

SINGLE_DOMAIN=${1:-""}
SINGLE_PRED_LEN=${2:-""}

print_header "TimeCM Experiments"
echo "Config: batch=${BATCH_SIZE}, epochs=${TRAIN_EPOCHS}, lr=${LEARNING_RATE}"

# Monthly domains
for DOMAIN in "${!MONTHLY_DOMAINS[@]}"; do
    [ -n "$SINGLE_DOMAIN" ] && [ "$SINGLE_DOMAIN" != "$DOMAIN" ] && continue
    [ ! -d "${ROOT_PATH}${MONTHLY_DOMAINS[$DOMAIN]}" ] && continue
    for PRED_LEN in "${MONTHLY_PRED_LENS[@]}"; do
        [ -n "$SINGLE_PRED_LEN" ] && [ "$SINGLE_PRED_LEN" != "$PRED_LEN" ] && continue
        run_experiment "$DOMAIN" "${MONTHLY_DOMAINS[$DOMAIN]}" $MONTHLY_SEQ_LEN $MONTHLY_LABEL_LEN $PRED_LEN 12 "M"
    done
done

# Weekly domains
for DOMAIN in "${!WEEKLY_DOMAINS[@]}"; do
    [ -n "$SINGLE_DOMAIN" ] && [ "$SINGLE_DOMAIN" != "$DOMAIN" ] && continue
    [ ! -d "${ROOT_PATH}${WEEKLY_DOMAINS[$DOMAIN]}" ] && continue
    for PRED_LEN in "${WEEKLY_PRED_LENS[@]}"; do
        [ -n "$SINGLE_PRED_LEN" ] && [ "$SINGLE_PRED_LEN" != "$PRED_LEN" ] && continue
        run_experiment "$DOMAIN" "${WEEKLY_DOMAINS[$DOMAIN]}" $WEEKLY_SEQ_LEN $WEEKLY_LABEL_LEN $PRED_LEN 52 "W"
    done
done

# Daily domains
for DOMAIN in "${!DAILY_DOMAINS[@]}"; do
    [ -n "$SINGLE_DOMAIN" ] && [ "$SINGLE_DOMAIN" != "$DOMAIN" ] && continue
    [ ! -d "${ROOT_PATH}${DAILY_DOMAINS[$DOMAIN]}" ] && continue
    for PRED_LEN in "${DAILY_PRED_LENS[@]}"; do
        [ -n "$SINGLE_PRED_LEN" ] && [ "$SINGLE_PRED_LEN" != "$PRED_LEN" ] && continue
        run_experiment "$DOMAIN" "${DAILY_DOMAINS[$DOMAIN]}" $DAILY_SEQ_LEN $DAILY_LABEL_LEN $PRED_LEN 365 "D"
    done
done

print_header "Complete"
echo "Results: ${CHECKPOINT_BASE}/"
