# main.py
import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
import logging
import math
import torch.nn.functional as F

from recommender.sasrec import SASRec

class SASRecDFDataset(Dataset):
    def __init__(self, df: pd.DataFrame, state_size: int):
        self.df = df.reset_index(drop=True)
        self.state_size = state_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        return list(row["seq"]), int(row["next"]), int(row["len_seq"])

def collate_fn(batch, state_size: int, pad_token: int):
    seqs, labels, lens = zip(*batch)
    padded, lens_out = [], []
    for s, L in zip(seqs, lens):
        s = s[-state_size:]
        L = min(L, state_size)
        pad_len = state_size - L
        padded.append(s[-L:] + [pad_token] * pad_len)
        lens_out.append(L)
    return (
        torch.tensor(padded, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(lens_out, dtype=torch.long)
    )

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, total_cnt = 0.0, 0
    for states, labels, lens in tqdm(loader, desc="Train", leave=False):
        states, labels, lens = states.to(device), labels.to(device), lens.to(device)
        logits = model(states, lens)
        if logits.dim() == 1:  # (C,) -> (1, C)
            logits = logits.unsqueeze(0)
        if labels.dim() == 0:  # () -> (1,)
            labels = labels.unsqueeze(0)
        labels = labels.long()
        loss = criterion(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        bs = states.size(0)
        total_loss += loss.item() * bs
        total_cnt += bs
    return total_loss / max(total_cnt, 1)

def _mask_pad(logits: torch.Tensor, pad_token: int | None):
    if pad_token is not None and 0 <= pad_token < logits.size(1):
        logits[:, pad_token] = float("-inf")
    return logits

@torch.no_grad()
def evaluate(model, loader, criterion, device, ks=(1,5,10,20), pad_token: int | None = None):
    model.eval()
    total_loss, total_cnt = 0.0, 0
    hits = {k: 0 for k in ks}
    ndcgs = {k: 0.0 for k in ks}

    for states, labels, lens in tqdm(loader, desc="Eval", leave=False):
        states, labels, lens = states.to(device), labels.to(device), lens.to(device)
        logits = model(states, lens)  # [B, num_items]
        logits = _mask_pad(logits, pad_token)

        # loss
        loss = criterion(logits, labels)
        bs = states.size(0)
        total_loss += loss.item() * bs
        total_cnt  += bs

        # top-k
        for k in ks:
            topk = torch.topk(logits, k, dim=-1).indices  # [B, k]
            # hit@k
            hit = (topk == labels.unsqueeze(1)).any(dim=1).float()  # [B]
            hits[k] += hit.sum().item()

            eq = (topk == labels.unsqueeze(1))
            rank_pos = torch.argmax(eq.int(), dim=1)  # [B]
            has = eq.any(dim=1)
            # DCG
            dcg = torch.zeros_like(has, dtype=torch.float32)
            dcg[has] = 1.0 / torch.log2(rank_pos[has].float() + 2.0)
            ndcgs[k] += dcg.sum().item()

    avg_loss = total_loss / max(total_cnt, 1)
    metrics = {"loss": avg_loss}
    for k in ks:
        metrics[f"hit@{k}"] = hits[k] / max(total_cnt, 1)
        metrics[f"ndcg@{k}"] = ndcgs[k] / max(total_cnt, 1)
    metrics["acc"] = metrics["hit@1"]
    return metrics

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_df_split(data_dir: str, stage: str):
    name = {"train": "train_data.df", "val": "val_data.df", "test": "test_data.df"}[stage]
    return pd.read_pickle(os.path.join(data_dir, name))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--hidden_size", type=int, default=64)
    ap.add_argument("--state_size", type=int, default=50)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--num_heads", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2_emb", type=float, default=1e-4, help="weight decay (L2 regularization)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    log_path = os.path.splitext(args.out_path)[0] + ".log"
    logging.basicConfig(filename=log_path, level=logging.INFO, format="%(asctime)s - %(message)s")
    logger = logging.getLogger()

    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_df = load_df_split(args.data_dir, "train")
    val_df   = load_df_split(args.data_dir, "val")
    test_df  = load_df_split(args.data_dir, "test")

    item_num = max(
        max([max(s) if len(s) > 0 else -1 for s in train_df["seq"]]),
        max([max(s) if len(s) > 0 else -1 for s in val_df["seq"]]) if len(val_df) > 0 else -1,
        max([max(s) if len(s) > 0 else -1 for s in test_df["seq"]]) if len(test_df) > 0 else -1,
        int(train_df["next"].max()),
        int(val_df["next"].max() if len(val_df) > 0 else -1),
        int(test_df["next"].max() if len(test_df) > 0 else -1)
    ) + 1

    train_ds = SASRecDFDataset(train_df, args.state_size)
    val_ds   = SASRecDFDataset(val_df, args.state_size)

    pad_token = item_num
    def _collate(b): return collate_fn(b, args.state_size, pad_token)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=_collate)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    model = SASRec(args.hidden_size, item_num, args.state_size, args.dropout, device, args.num_heads).to(device)
    model.pad_token_id = pad_token
    model.item_num = item_num
    model.state_size = args.state_size
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2_emb)

    best_val = float("inf")
    ks = (1, 5, 10, 20)

    for epoch in range(1, args.epochs+1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device, ks=ks, pad_token=pad_token)

        if epoch % 20 == 0 or epoch == 1:
            msg = (f"[Epoch {epoch:03d}] "
                f"train_loss={train_loss:.4f}  "
                f"val_loss={val_metrics['loss']:.4f}  "
                f"acc@1={val_metrics['hit@1']:.4f}  "
                f"hit@5={val_metrics['hit@5']:.4f}  ndcg@5={val_metrics['ndcg@5']:.4f}  "
                f"hit@10={val_metrics['hit@10']:.4f} ndcg@10={val_metrics['ndcg@10']:.4f}")
            print(msg); logger.info(msg)

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(model, args.out_path)
            logger.info(f"Saved best model at epoch {epoch} to {args.out_path}")

if __name__ == "__main__":
    main()