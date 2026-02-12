CUDA_VISIBLE_DEVICES=0 \

python SASRec_train.py \
  --data_dir data/ref/movie \
  --out_path rec_model/movie.pt \
  --hidden_size 64 \
  --state_size 20 \
  --dropout 0.5 \
  --num_heads 1 \
  --epochs 100 \
  --batch_size 128 \
  --lr 0.001 \
  --device cuda