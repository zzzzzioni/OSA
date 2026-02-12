# data/osa_data.py
import os
import os.path as op
import random
import pandas as pd
import torch.utils.data as data
import re

class OsaData(data.Dataset):
    """
    Dataset used by DInterface(dataset="osa_data").

    Expected session df columns:
      - user_id (optional)
      - seq: List[int]
      - next: int
      - len_seq: int (optional; if missing computed)
      - seq_rating: List[int/float] (optional)

    Expected item_meta.parquet columns:
      - id: int
      - title: str  (or name/item_title fallback)
    """

    def __init__(
        self,
        data_dir: str,
        stage: str = "train",     
        item_meta_name: str = "item_meta.parquet",
        cans_num: int = 20,
        sep: str = ", ",
        min_len_seq: int = 3,
        seed: int = 42,
        train_filename: str = "train_data.df",
        val_filename: str = "val_data.df",
        test_filename: str = "test_data.df",
    ):
        super().__init__()
        self.data_dir = data_dir
        self.stage = stage
        self.item_meta_name = item_meta_name
        self.cans_num = cans_num
        self.sep = sep
        self.min_len_seq = min_len_seq
        self.seed = seed

        self.train_filename = train_filename
        self.val_filename = val_filename
        self.test_filename = test_filename

        self.is_movie = ("movie" in (self.data_dir or "").lower())
        self._mv_suffixes = [", The", ", A", ", An"]
        

        random.seed(self.seed)

        self.item_id2title = self._load_item_id2title(op.join(self.data_dir, self.item_meta_name))
        self.all_item_ids = list(self.item_id2title.keys())
        self.all_item_set = set(self.all_item_ids)

        session_path = self._resolve_stage_path()
        self.session_data = self._load_session_df(session_path)

        if "len_seq" not in self.session_data.columns:
            self.session_data["len_seq"] = self.session_data["seq"].apply(len)

        self.session_data = self.session_data[self.session_data["len_seq"] >= self.min_len_seq].reset_index(drop=True)

        self._add_title_cols_inplace()

    def __len__(self):
        return len(self.session_data)

    def __getitem__(self, i: int):
        row = self.session_data.iloc[i]

        seq = row["seq"]
        nxt = int(row["next"])
        len_seq = int(row["len_seq"])

        uid = int(row["user_id"]) if "user_id" in row and pd.notna(row["user_id"]) else -1

        # negative sampling (deterministic)
        candidates = self._negative_sampling(seq, nxt, uid=uid, idx=i)
        cans_name = [self.item_id2title.get(int(x), f"<UNK:{int(x)}>") for x in candidates]

        # seq_rating (optional)
        seq_rating = row["seq_rating"] if "seq_rating" in row else None
        target_rating = int(row["target_rating"])

        sample = {
            "user_id": int(row["user_id"]) if "user_id" in row else None,

            "seq": seq,
            "seq_rating": seq_rating, 
            "target_rating": target_rating,

            "seq_name": row["seq_title"],
            "len_seq": len_seq,
            "seq_str": row["seq_str"],

            "cans": candidates,
            "cans_name": cans_name,
            "cans_str": self.sep.join(cans_name),
            "len_cans": self.cans_num,

            "item_id": nxt,
            "item_name": row["next_item_name"],
            "correct_answer": row["next_item_name"],
        }
        return sample

    # -------------------------
    # internal helpers
    # -------------------------
    def _resolve_stage_path(self) -> str:
        if self.stage == "train":
            filename = self.train_filename
        elif self.stage == "val":
            filename = self.val_filename
        elif self.stage == "test":
            filename = self.test_filename
        else:
            raise ValueError(f"Unknown stage: {self.stage}")

        path = op.join(self.data_dir, filename)
        if not op.isfile(path):
            raise FileNotFoundError(f"[OsaData] file not found: {path}")
        return path

    def _load_session_df(self, path: str) -> pd.DataFrame:
        ext = op.splitext(path)[1].lower()

        if ext in [".df", ".pkl", ".pickle"]:
            df = pd.read_pickle(path)
        elif ext == ".parquet":
            df = pd.read_parquet(path)
        else:
            raise ValueError(f"[OsaData] unsupported extension: {ext} ({path})")

        def to_list(x):
            if isinstance(x, list):
                return x
            try:
                return list(x)
            except Exception:
                return [int(x)]

        if "seq" not in df.columns or "next" not in df.columns:
            raise KeyError(f"[OsaData] need columns ['seq','next'], got {list(df.columns)}")

        df["seq"] = df["seq"].apply(to_list)
        df["next"] = df["next"].apply(int)

        if "seq_rating" in df.columns:
            df["seq_rating"] = df["seq_rating"].apply(to_list)

        if "target_rating" in df.columns:
            df["target_rating"] = df["target_rating"].apply(int)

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
            raise KeyError(f"[OsaData] item_meta needs (id,title). got {list(meta.columns)}")
        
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
        self.session_data["next_item_name"] = self.session_data["next"].apply(
            lambda i: self.item_id2title.get(int(i), f"<UNK:{int(i)}>")
        )

    def _negative_sampling(self, seq, next_item: int, uid: int, idx: int):
        seen = set(seq)
        pool = list(self.all_item_set - seen - {int(next_item)})

        seed = (
            (self.seed * 1000003)
            ^ ((uid + 1) * 9176)
            ^ (int(next_item) * 13)
            ^ (idx * 9973)
            ^ (hash(self.stage) & 0xFFFFFFFF)
        ) & 0xFFFFFFFF

        rng = random.Random(seed)

        need_neg = self.cans_num - 1
        if len(pool) >= need_neg:
            negs = rng.sample(pool, need_neg)
        else:
            negs = rng.choices(pool, k=need_neg) if len(pool) > 0 else []

        candidates = negs + [int(next_item)]
        rng.shuffle(candidates)
        return candidates
