import inspect
import importlib
import pytorch_lightning as pl
from torch.utils.data import DataLoader
import pandas as pd
import random
import torch
import os
import re

# -------------------------
# Collater
# -------------------------
class TrainCollater:
    def __init__(
        self,
        prompt_list=None,
        llm_tokenizer=None,
        train=False,
        terminator="\n",
        max_step=1,
        pad_item_id=None,
        pad_to_max_in_batch=True,
        use_rating=False,
    ):
        self.prompt_list = prompt_list
        self.llm_tokenizer = llm_tokenizer
        self.train = train
        self.terminator = terminator
        self.max_step = max_step
        self.cur_step = 1
        self.pad_item_id = pad_item_id
        self.pad_to_max_in_batch = pad_to_max_in_batch
        self.use_rating = use_rating    

    def _pad_1d_list(self, xs, pad_val, L):
        if len(xs) >= L:
            xs = xs[-L:]
        return xs + [pad_val] * (L - len(xs))


    def __call__(self, batch):
        if isinstance(self.prompt_list, list) and len(self.prompt_list) > 0:
            instruction = random.choice(self.prompt_list)
            inputs_text = instruction if isinstance(instruction, list) else [instruction] * len(batch)
        else:
            sample0 = batch[0]
            instruction = sample0["instruction_input"] if "instruction_input" in sample0 else ""
            inputs_text = instruction if isinstance(instruction, list) else [instruction] * len(batch)

        inputs_text = list(inputs_text)

        thresh_hold = self.cur_step / max(self.max_step, 1)
        p = random.random()

        use_ph = (p >= thresh_hold) and self.train
        # - else(train & p>=thresh) => PH
        flag = bool(use_ph)

        for i, sample in enumerate(batch):
            input_text = inputs_text[i]

            if "[HistoryHere]" in input_text:
                seq_names = sample.get("seq_name", [])
                seq_rating = sample.get("seq_rating", [])  
                L = min(len(seq_names), len(seq_rating))   
                
                if not use_ph:
                    if self.use_rating:
                        insert_prompt = ", ".join([
                            f"{seq_names[j]} [HistoryEmb] Rating: {seq_rating[j]}"
                            for j in range(L)
                        ])
                    else:
                        insert_prompt = ", ".join([
                            f"{seq_names[j]} [HistoryEmb]"
                            for j in range(L)
                        ])
                else:
                    if self.use_rating:
                        insert_prompt = ", ".join([
                        f"{seq_names[j]} [PH] Rating: {seq_rating[j]}"
                            for j in range(L)
                        ])
                    else:
                        insert_prompt = ", ".join([
                        f"{seq_names[j]} [PH]"
                            for j in range(L)
                        ])

                input_text = input_text.replace("[HistoryHere]", insert_prompt)

            if "[CansHere]" in input_text:
                cans_names = sample["cans_name"]
                if not use_ph:
                    insert_prompt = ", ".join([t + " [CansEmb]" for t in cans_names])
                else:
                    insert_prompt = ", ".join([t + " [PH]" for t in cans_names])
                input_text = input_text.replace("[CansHere]", insert_prompt)

            inputs_text[i] = input_text

        self.cur_step += 1
        targets_text = [sample["correct_answer"] for sample in batch]
        seq_list = [list(sample["seq"]) for sample in batch]
        cans_list = [list(sample["cans"]) for sample in batch]

        max_seq_len = max(len(s) for s in seq_list)
        max_cans_len = max(len(c) for c in cans_list)

        if self.pad_to_max_in_batch:
            if self.pad_item_id is None:
                pad_val = 0
            else:
                pad_val = int(self.pad_item_id)

            seq_list = [self._pad_1d_list(s, pad_val, max_seq_len) for s in seq_list]
            cans_list = [self._pad_1d_list(c, pad_val, max_cans_len) for c in cans_list]

        seq_tensor = torch.tensor(seq_list, dtype=torch.long)
        cans_tensor = torch.tensor(cans_list, dtype=torch.long)

        len_seq_tensor = torch.tensor([int(sample["len_seq"]) for sample in batch], dtype=torch.long)
        len_cans_tensor = torch.tensor([int(sample["len_cans"]) for sample in batch], dtype=torch.long)
        item_id_tensor = torch.tensor([int(sample["item_id"]) for sample in batch], dtype=torch.long)

        seq_rating_list = [list(sample.get("seq_rating", [])) for sample in batch]
        target_rating_list = [sample.get("target_rating", 0) for sample in batch]
        target_rating_list = [
            int(x[0]) if isinstance(x, (list, tuple)) and len(x) > 0 else int(x)
            for x in target_rating_list
        ]

        if self.pad_to_max_in_batch:
            pad_r = 0
            seq_rating_list = [self._pad_1d_list(r, pad_r, max_seq_len) for r in seq_rating_list]

        seq_rating_tensor = torch.tensor(seq_rating_list, dtype=torch.long)     
        target_rating_tensor = torch.tensor(target_rating_list, dtype=torch.long) 


        # -------------------------
        # tokenize + pack batch
        # -------------------------
        if self.train:
            targets_text = [t + self.terminator for t in targets_text]
            inputs_pair = [[p, t] for p, t in zip(inputs_text, targets_text)]

            batch_tokens = self.llm_tokenizer(
                inputs_pair,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=2048,
                add_special_tokens=True,
                return_attention_mask=True,
                return_token_type_ids=True,
            )

            new_batch = {
                "tokens": batch_tokens,
                "seq": seq_tensor,
                "cans": cans_tensor,
                "len_seq": len_seq_tensor,
                "len_cans": len_cans_tensor,
                "item_id": item_id_tensor,
                "seq_rating": seq_rating_tensor,
                "target_rating": target_rating_tensor,
                "flag": flag,
            }
        else:
            batch_tokens = self.llm_tokenizer(
                inputs_text,
                return_tensors="pt",
                padding="longest",
                truncation=True,
                max_length=2048,
                add_special_tokens=True,
                return_attention_mask=True,
            )
            cans_name = [sample["cans_name"] for sample in batch]

            new_batch = {
                "tokens": batch_tokens,
                "seq": seq_tensor,
                "cans": cans_tensor,
                "len_seq": len_seq_tensor,
                "len_cans": len_cans_tensor,
                "item_id": item_id_tensor,
                "seq_rating": seq_rating_tensor,
                "target_rating": target_rating_tensor,
                "correct_answer": targets_text,
                "cans_name": cans_name,
                "flag": False,
            }
        return new_batch


# -------------------------
# DataModule
# -------------------------
class DInterface(pl.LightningDataModule):
    def __init__(
        self,
        llm_tokenizer=None,
        num_workers=8,
        dataset="",
        max_eval_users=10000,
        **kwargs,
    ):
        super().__init__()
        self.num_workers = num_workers
        self.llm_tokenizer = llm_tokenizer
        self.dataset = dataset
        self.kwargs = kwargs

        self.batch_size = kwargs["batch_size"]
        self.max_epochs = kwargs["max_epochs"]
        self.use_rating = kwargs.get("use_rating", False)
        self.max_eval_users = max_eval_users

        self.load_data_module()
        self.load_prompt(kwargs["prompt_path"])

        self.trainset = self.instancialize(stage="train")
        self.valset = self.instancialize(stage="val")
        self.testset = self.instancialize(stage="test")

        self.max_steps = self.max_epochs * (len(self.trainset) // max(self.batch_size, 1))

        self._val_sampled = False
        self._test_sampled = False

        self.pad_item_id = self.kwargs.get("padding_item_id", None)

    def _maybe_sample_eval_users(self, ds):
        df = getattr(ds, "session_data", None)
        if df is None or "user_id" not in df.columns:
            return ds
        users = df["user_id"].unique()
        if len(users) > self.max_eval_users:
            sampled = set(random.sample(list(users), self.max_eval_users))
            ds.session_data = df[df["user_id"].isin(sampled)].reset_index(drop=True)
        return ds

    def train_dataloader(self):
        return DataLoader(
            self.trainset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
            drop_last=True,
            collate_fn=TrainCollater(
                prompt_list=self.prompt_list,
                llm_tokenizer=self.llm_tokenizer,
                train=True,
                max_step=self.max_steps,
                pad_item_id=self.pad_item_id,
                use_rating=self.use_rating,
            ),
        )

    def val_dataloader(self):
        if not self._val_sampled:
            self.valset = self._maybe_sample_eval_users(self.valset)
            self._val_sampled = True

        val_loader = DataLoader(
            self.valset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            collate_fn=TrainCollater(
                prompt_list=self.prompt_list,
                llm_tokenizer=self.llm_tokenizer,
                train=False,
                pad_item_id=self.pad_item_id,
                use_rating=self.use_rating,
            ),
        )
        if not self._test_sampled:
            self.testset = self._maybe_sample_eval_users(self.testset)
            self._test_sampled = True

        test_loader = DataLoader(
            self.testset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            collate_fn=TrainCollater(
                prompt_list=self.prompt_list,
                llm_tokenizer=self.llm_tokenizer,
                train=False,
                pad_item_id=self.pad_item_id,
                use_rating=self.use_rating,
            ),
        )

        return [val_loader, test_loader]
         

    def test_dataloader(self):
        if not self._test_sampled:
            self.testset = self._maybe_sample_eval_users(self.testset)
            self._test_sampled = True

        return DataLoader(
            self.testset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
            collate_fn=TrainCollater(
                prompt_list=self.prompt_list,
                llm_tokenizer=self.llm_tokenizer,
                train=False,
                pad_item_id=self.pad_item_id,
                use_rating=self.use_rating,
            ),
        )

    def load_data_module(self):
        name = self.dataset
        camel_name = "".join([i.capitalize() for i in name.split("_")])
        try:
            self.data_module = getattr(importlib.import_module("." + name, package=__package__), camel_name)
        except Exception as e:
            raise ValueError(f"Invalid Dataset File Name or Invalid Class Name data.{name}.{camel_name}") from e

    def instancialize(self, **other_args):
        sig = inspect.signature(self.data_module.__init__)
        class_args = [
            name for name, p in sig.parameters.items()
            if name != "self" and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        ]
        inkeys = self.kwargs.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = self.kwargs[arg]
        args1.update(other_args)
        return self.data_module(**args1)

    def load_prompt(self, prompt_path):
        if os.path.isfile(prompt_path):
            with open(prompt_path, "r") as f:
                raw_prompts = f.read().splitlines()
            self.prompt_list = [p.strip() for p in raw_prompts if p.strip()]
        else:
            self.prompt_list = []
