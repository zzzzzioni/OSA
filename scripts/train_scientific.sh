export CUDA_VISIBLE_DEVICES=0

# Input paths (modify these as needed)
align_lambda=0.5
REC_MODEL_PATH="./rec_model/scientific.pt"
CKPT_DIR="./checkpoints/scientific"
OUTPUT_DIR="./output/scientific"
LOG_DIR="scientific_logs"

python main.py \
  --mode train \
  --batch_size 16 \
  --accumulate_grad_batches 8 \
  --dataset osa_data \
  --data_dir data/ref/scientific/ \
  --cans_num 20 \
  --prompt_path ./prompt/scientific.txt \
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
