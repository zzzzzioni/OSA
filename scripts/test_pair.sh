export CUDA_VISIBLE_DEVICES=0

# Input paths (modify these as needed)
SCIENTIFIC_REC_MODEL_PATH="./rec_model/scientific.pt"
SCIENTIFIC_CKPT_PATH=""
SCIENTIFIC_OUTPUT_DIR="./output/scientific/strong"
SCIENTIFIC_LOG_DIR="scientific_logs/strong"

MOVIE_REC_MODEL_PATH="./rec_model/movie.pt"
MOVIE_CKPT_PATH=""
MOVIE_OUTPUT_DIR="./output/movie/strong"
MOVIE_LOG_DIR="movie_logs/strong"

GAME_REC_MODEL_PATH="./rec_model/game.pt"
GAME_CKPT_PATH=""
GAME_OUTPUT_DIR="./output/game/strong"
GAME_LOG_DIR="game_logs/strong"

echo "scientific strong"
python main.py \
--mode test \
--batch_size 32 \
--accumulate_grad_batches 4 \
--dataset osa_pair_data \
--data_dir data/ref/scientific/ \
--prompt_path ./prompt/scientific_pair.txt \
--llm_tuning lora \
--llm_path meta-llama/Llama-3.2-3B-Instruct \
--rec_embed SASRec \
--rec_model_path "${SCIENTIFIC_REC_MODEL_PATH}" \
--ckpt_path "" \
--output_dir "${SCIENTIFIC_OUTPUT_DIR}" \
--log_dir "${SCIENTIFIC_LOG_DIR}" \
--pair_type strong \

echo "scientific subtle"
python main.py \
--mode test \
--batch_size 32 \
--accumulate_grad_batches 4 \
--dataset osa_pair_data \
--data_dir data/ref/scientific/ \
--prompt_path ./prompt/scientific_pair.txt \
--llm_tuning lora \
--llm_path meta-llama/Llama-3.2-3B-Instruct \
--rec_embed SASRec \
--rec_model_path "${SCIENTIFIC_REC_MODEL_PATH}" \
--ckpt_path "${SCIENTIFIC_CKPT_PATH}" \
--output_dir "./output/scientific/subtle" \
--log_dir "scientific_logs/subtle" \
--pair_type subtle \

echo "movie strong"
python main.py \
--mode test \
--batch_size 32 \
--accumulate_grad_batches 4 \
--dataset osa_pair_data \
--data_dir data/ref/ml-1m/ \
--prompt_path ./prompt/movie_pair.txt \
--llm_tuning lora \
--llm_path meta-llama/Llama-3.2-3B-Instruct \
--rec_embed SASRec \
--rec_model_path "${MOVIE_REC_MODEL_PATH}" \
--ckpt_path "" \
--output_dir "${MOVIE_OUTPUT_DIR}" \
--log_dir "${MOVIE_LOG_DIR}" \
--pair_type strong \

echo "movie subtle"
python main.py \
--mode test \
--batch_size 32 \
--accumulate_grad_batches 4 \
--dataset osa_pair_data \
--data_dir data/ref/ml-1m/ \
--prompt_path ./prompt/movie_pair.txt \
--llm_tuning lora \
--llm_path meta-llama/Llama-3.2-3B-Instruct \
--rec_embed SASRec \
--rec_model_path "${MOVIE_REC_MODEL_PATH}" \
--ckpt_path "${MOVIE_CKPT_PATH}" \
--output_dir "./output/movie/subtle" \
--log_dir "movie_logs/subtle" \
--pair_type subtle \

echo "game strong"
python main.py \
--mode test \
--batch_size 32 \
--accumulate_grad_batches 4 \
--dataset osa_pair_data \
--data_dir data/ref/game/ \
--prompt_path ./prompt/game_pair.txt \
--llm_tuning lora \
--llm_path meta-llama/Llama-3.2-3B-Instruct \
--rec_embed SASRec \
--rec_model_path "${GAME_REC_MODEL_PATH}" \
--ckpt_path "" \
--output_dir "${GAME_OUTPUT_DIR}" \
--log_dir "${GAME_LOG_DIR}" \
--pair_type strong \

echo "game subtle"
python main.py \
--mode test \
--batch_size 32 \
--accumulate_grad_batches 4 \
--dataset osa_pair_data \
--data_dir data/ref/game/ \
--prompt_path ./prompt/game_pair.txt \
--llm_tuning lora \
--llm_path meta-llama/Llama-3.2-3B-Instruct \
--rec_embed SASRec \
--rec_model_path "${GAME_REC_MODEL_PATH}" \
--ckpt_path "${GAME_CKPT_PATH}" \
--output_dir "./output/game/subtle" \
--log_dir "game_logs/subtle" \
--pair_type subtle \