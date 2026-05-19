# [SIGIR 2026] OSA: Ordinal Semantic Anchoring for Hybrid CF–LLM Recommendation

OSA (Ordinal Semantic Anchoring) is a hybrid collaborative filtering–large language model (CF–LLM) framework that incorporates fine-grained user preference strength into LLM-based recommendation using explicit ratings. OSA represents rating levels as numeric textual tokens and uses their token embeddings as semantic anchors to align user–item interaction representations from a CF model in the LLM latent space.

## Motivation

<div align="center">
  <img src="figs/mot.png" width="70%" />
</div>

## Overview

<div align="center">
  <img src="figs/overview.png" width="50%" />
</div>

## Prerequisites

- **Python**: 3.8 or higher
- **CUDA**: Required for GPU training (PyTorch will install compatible CUDA version automatically)
- **GPU**: A100 80GB GPU recommended (as used in our experiments)
- **Hugging Face Account**: Required for downloading Llama-3.2-3B-Instruct model

## Environment Setup

1. Clone the repository:
   ```sh
   git clone <repository_url>
   cd OSA
   ```

2. Install dependencies:
   ```sh
   pip install -r requirements.txt
   ```

3. Prepare the pre-trained LLM model:
   - Download [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) from Hugging Face
   - Set the `llm_path` argument in training scripts to your local path or use `meta-llama/Llama-3.2-3B-Instruct` if you have Hugging Face authentication configured

## Datasets

We use the following datasets:

1. **MovieLens-1M**: [MovieLens 1M Dataset](https://grouplens.org/datasets/movielens/1m/)
2. **Amazon 2018**:
   - [Industrial & Scientific](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) (used as "scientific" in our code)
   - [Video Games](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) (used as "game" in our code)

After downloading and preprocessing the datasets, place them in the following directory structure:
```
data/ref/
├── movie/          # MovieLens-1M preprocessed data
├── scientific/   # Amazon Industrial & Scientific preprocessed data
└── game/          # Amazon Video Games preprocessed data
```

Each dataset directory should contain:
- `train_data.df` (or `.parquet`)
- `val_data.df` (or `.parquet`)
- `test_data.df` (or `.parquet`)
- `item_meta.parquet` (with columns: `id`, `title`)

## Training

All experiments were conducted on a single A100 80GB GPU.

### Step 1: Train SASRec Models

First, train the SASRec collaborative filtering models for each dataset. You can use the provided script `scripts/train_SASRec.sh` as a template and modify the `--data_dir` and `--out_path` arguments for each dataset:

```sh
cd scripts
sh train_SASRec.sh
```

For different datasets, modify the script to change:
- `--data_dir`: Path to the dataset directory (e.g., `data/ref/movie`, `data/ref/scientific`, `data/ref/game`)
- `--out_path`: Output path for the trained model (e.g., `rec_model/movie.pt`, `rec_model/scientific.pt`, `rec_model/game.pt`)


### Step 2: Train OSA Models

After training the SASRec models, train the OSA models:

**MovieLens-1M:**
```sh
sh train_movie.sh
```

**Scientific (Amazon Industrial & Scientific):**
```sh
sh train_scientific.sh
```

**Game (Amazon Video Games):**
```sh
sh train_game.sh
```

The training scripts will:
- Load the pre-trained SASRec model from `rec_model/`
- Train the OSA model with ordinal semantic anchoring
- Save checkpoints to `checkpoints/`
- Save outputs to `output/`
- Log training progress to TensorBoard logs

## Evaluation

Evaluation is automatically performed during training. After each validation epoch, the model is evaluated on the test.

If you want to perform pairwise evaluation, use the test scripts:

```sh
# For pairwise evaluation
sh test_pair.sh
```

## Acknowledgments

Parts of our implementation are adapted from the [LLaRA codebase](https://github.com/ljy0ustc/LLaRA).

