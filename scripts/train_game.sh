export CUDA_VISIBLE_DEVICES=0

# Input paths (modify these as needed)
align_lambda=0.1
REC_MODEL_PATH="./rec_model/game.pt"
CKPT_DIR="./checkpoints/game"
OUTPUT_DIR="./output/game/full_la_${align_lambda}_rating"
LOG_DIR="game_logs"

python main.py \
  --mode train \
  --batch_size 32 \
  --accumulate_grad_batches 4 \
  --dataset osa_data \
  --data_dir data/ref/game/ \
  --cans_num 20 \
  --prompt_path ./prompt/game.txt \
  --rec_embed SASRec \
  --llm_tuning lora \
  --llm_path meta-llama/Llama-3.2-3B-Instruct \
  --rec_model_path "${REC_MODEL_PATH}" \
  --ckpt_dir "${CKPT_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --log_dir "${LOG_DIR}" \
  --lr_warmup_start_lr 5e-6 \
  --lr 2e-4 \
  --lr_decay_min_lr 5e-6 \
  --use_rating \
  --align_lambda "${align_lambda}" \
  --max_epochs 5
