# data/osa_pair_data.py
import os.path as op
import random
import pandas as pd
import torch.utils.data as data
import re
from typing import List, Any


class OsaPairData(data.Dataset):
    """
    Pairwise dataset that matches OsaData interface (same keys),
    so you can plug into the existing TrainCollater without any change.

    It reads pre-built pairwise session files that already include:
      - user_id, seq, len_seq, seq_rating
      - cand_iids (len=2), cand_labels (len=2), cand_ratings (len=2, optional)
      - target_iid (winner), target_rating, pair_type

    No negative sampling: cans/cans_name come from cand_iids directly.
    correct_answer is derived from cand_labels (winner item title).
    """

    def __init__(
        self,
        data_dir: str,
        stage: str = "test",
        item_meta_name: str = "item_meta.parquet",
        sep: str = ", ",
        min_len_seq: int = 1,
        seed: int = 42,
        strong_filename: str = "strong_data.df",
        subtle_filename: str = "subtle_data.df",
        pair_type: str = "strong",  # "strong" or "subtle"
    ):
        super().__init__()
        self.data_dir = data_dir
        self.stage = stage
        self.item_meta_name = item_meta_name
        self.sep = sep
        self.min_len_seq = min_len_seq
        self.seed = seed

        self.strong_filename = strong_filename
        self.subtle_filename = subtle_filename
        if pair_type not in ["strong", "subtle"]:
            raise ValueError(f"pair_type must be one of ['strong','subtle'], got {pair_type}")
        self.pair_type = pair_type

        self.is_movie = ("movie" in (self.data_dir or "").lower())
        self._mv_suffixes = [", The", ", A", ", An"]

        random.seed(self.seed)

        # 1) meta (id -> title)
        self.item_id2title = self._load_item_id2title(op.join(self.data_dir, self.item_meta_name))

        # 2) load pairwise session
        session_path = self._resolve_pair_path()
        self.session_data = self._load_session_df(session_path)

        # 3) derive / filter
        if "len_seq" not in self.session_data.columns:
            self.session_data["len_seq"] = self.session_data["seq"].apply(len)

        self.session_data = self.session_data[self.session_data["len_seq"] >= self.min_len_seq].reset_index(drop=True)

        # 4) title/string columns
        self._add_title_cols_inplace()

    def __len__(self):
        return len(self.session_data)

    def __getitem__(self, i: int):
        row = self.session_data.iloc[i]

        seq = row["seq"]
        len_seq = int(row["len_seq"])

        uid = int(row["user_id"]) if ("user_id" in row and pd.notna(row["user_id"])) else -1

        # pair candidates (must be length 2)
        cand_iids = list(map(int, row["cand_iids"]))
        cand_labels = list(map(int, row["cand_labels"]))

        if len(cand_iids) != len(cand_labels):
            raise ValueError(f"[OsaPairData] cand_iids/labels length mismatch at idx={i}: "
                             f"{len(cand_iids)} vs {len(cand_labels)}")

        if len(cand_iids) != 2:
            raise ValueError(f"[OsaPairData] cand_iids must have length 2 at idx={i}, got {len(cand_iids)}")

        cans_name = [self.item_id2title.get(int(x), f"<UNK:{int(x)}>") for x in cand_iids]

        # seq_rating (optional)
        seq_rating = row["seq_rating"] if "seq_rating" in row else None
        target_rating = int(row["target_rating"]) if ("target_rating" in row and pd.notna(row["target_rating"])) else 0

        if 1 in cand_labels:
            win_idx = int(cand_labels.index(1))
        else:
            win_idx = 0

        winner_iid = int(cand_iids[win_idx])
        winner_name = cans_name[win_idx]

        if "target_iid" in row and pd.notna(row["target_iid"]):
            ti = int(row["target_iid"])
            if ti != winner_iid:
                raise ValueError(
                    f"[OsaPairData] target_iid != label-winner at idx={i}: target_iid={ti}, label_winner={winner_iid}"
                )

        cand_ratings = row["cand_ratings"] if "cand_ratings" in row else None

        sample = {
            "user_id": uid,

            "seq": seq,
            "seq_rating": seq_rating,
            "target_rating": target_rating,

            "seq_name": row["seq_title"],
            "len_seq": len_seq,
            "seq_str": row["seq_str"],

            "cans": cand_iids,
            "cans_name": cans_name,
            "cans_str": self.sep.join(cans_name),
            "len_cans": len(cand_iids),
            "item_id": winner_iid,
            "item_name": winner_name,
            "correct_answer": winner_name,

            "cand_labels": cand_labels,
            "cand_ratings": cand_ratings,
            "pair_type": row["pair_type"] if "pair_type" in row else self.pair_type,
        }
        return sample

    # -------------------------
    # internal helpers
    # -------------------------
    def _resolve_pair_path(self) -> str:
        filename = self.strong_filename if self.pair_type == "strong" else self.subtle_filename
        path = op.join(self.data_dir, filename)
        if not op.isfile(path):
            raise FileNotFoundError(f"[OsaPairData] file not found: {path}")
        return path

    def _load_session_df(self, path: str) -> pd.DataFrame:
        ext = op.splitext(path)[1].lower()
        if ext in [".df", ".pkl", ".pickle"]:
            df = pd.read_pickle(path)
        elif ext == ".parquet":
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"[OsaPairData] unsupported extension: {ext} ({path})")

        def to_list(x: Any) -> List[int]:
            if isinstance(x, list):
                return x
            try:
                return list(x)
            except Exception:
                return [int(x)]

        required = ["seq", "cand_iids", "cand_labels"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise KeyError(f"[OsaPairData] missing required columns {missing}, got {list(df.columns)}")

        df["seq"] = df["seq"].apply(to_list)
        df["cand_iids"] = df["cand_iids"].apply(to_list)
        df["cand_labels"] = df["cand_labels"].apply(to_list)

        if "seq_rating" in df.columns:
            df["seq_rating"] = df["seq_rating"].apply(to_list)

        if "cand_ratings" in df.columns:
            df["cand_ratings"] = df["cand_ratings"].apply(to_list)

        # user_id normalize
        if "user_id" in df.columns:
            df["user_id"] = df["user_id"].apply(lambda x: int(x) if pd.notna(x) else -1)
        elif "uid" in df.columns:
            df["user_id"] = df["uid"].apply(lambda x: int(x) if pd.notna(x) else -1)

        # target winner id normalize
        if "target_iid" in df.columns:
            df["target_iid"] = df["target_iid"].apply(int)

        if "target_rating" in df.columns:
            df["target_rating"] = df["target_rating"].apply(int)

        if "pair_type" in df.columns:
            df["pair_type"] = df["pair_type"].astype(str)

        return df.reset_index(drop=True)

    def _load_item_id2title(self, item_meta_path: str) -> dict[int, str]:
        meta = pd.read_parquet(item_meta_path)

        if "id" not in meta.columns:
            for cand in ["item_id", "iid", "movie_id"]:
                if cand in meta.columns:
                    meta = meta.rename(columns={cand: "id"})
                    break

        if "title" not in meta.columns:
            for cand in ["name", "item_title"]:
                if cand in meta.columns:
                    meta = meta.rename(columns={cand: "title"})
                    break

        if "id" not in meta.columns or "title" not in meta.columns:
            raise KeyError(f"[OsaPairData] item_meta needs (id,title). got {list(meta.columns)}")

        titles = meta["title"].astype(str)
        if self.is_movie:
            titles = titles.map(self._clean_movie_title)

        return dict(zip(meta["id"].astype(int).tolist(), titles.tolist()))

    def _clean_movie_title(self, s: str) -> str:
        if not isinstance(s, str):
            return s
        s = re.sub(r"\s*\(\d{4}\)\s*$", "", s)
        for sub in self._mv_suffixes:
            if sub in s:
                return sub[2:] + " " + s.replace(sub, "").strip()
        return s.strip()

    def _add_title_cols_inplace(self):
        def seq_to_title(seq):
            return [self.item_id2title.get(int(i), f"<UNK:{int(i)}>") for i in seq]

        self.session_data["seq_title"] = self.session_data["seq"].apply(seq_to_title)
        self.session_data["seq_str"] = self.session_data["seq_title"].apply(lambda xs: self.sep.join(xs))
