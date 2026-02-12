import inspect
import torch
import importlib
from torch import nn
from torch.nn import functional as F
import torch.optim.lr_scheduler as lrs
from datetime import datetime
import re
from collections import Counter

import pytorch_lightning as pl

from transformers import LlamaForCausalLM, LlamaTokenizer
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments
import random
from pandas.core.frame import DataFrame
import os.path as op
import os
import time  
import math
import re
from optims import LinearWarmupCosineLRScheduler
import numpy as np
from peft import get_peft_config, get_peft_model, get_peft_model_state_dict, LoraConfig, TaskType, PeftModel
from .anchor import RatingAnchors

class MInterface(pl.LightningModule):
    def __init__(self, 
                 **kargs):
        super().__init__()
        self.save_hyperparameters()
        self.load_llm(self.hparams.llm_path)
        self.load_rec_model(self.hparams.rec_model_path)
        self.load_projector()

        self.llama_model.config.use_cache = False


        if hasattr(self.llama_model, "enable_input_require_grads"):
            self.llama_model.enable_input_require_grads()

        try:
            self.llama_model.gradient_checkpointing_enable(use_reentrant=False)
        except TypeError:
            self.llama_model.gradient_checkpointing_enable()

        self.rating_anchors = RatingAnchors(
            self.llama_model,
            self.llama_tokenizer,
            rating_strs=["1","2","3","4","5"]
        )

        anchors = self.rating_anchors.get_anchor_embeddings()
        
        # Track best validation metric for test evaluation
        self.best_val_metric = float('-inf')


    def forward(self, batch, return_aux=False):
        input_ids = batch["tokens"].input_ids
        attn_mask = batch["tokens"].attention_mask
        pad_id = self.llama_tokenizer.pad_token_id

        labels = input_ids.masked_fill(input_ids == pad_id, -100)

        if hasattr(batch["tokens"], "token_type_ids") and batch["tokens"].token_type_ids is not None:
            prompt_mask = (batch["tokens"].token_type_ids == 0)
            loss_mask = torch.roll(prompt_mask, shifts=1, dims=1)
            loss_mask[:, 0] = False
            labels = labels.masked_fill(loss_mask, -100)

        labels = labels.masked_fill(attn_mask == 0, -100)

        input_embeds, aux = self.wrap_emb(batch, return_aux=True)

        outputs = self.llama_model(
            inputs_embeds=input_embeds,
            attention_mask=attn_mask,
            return_dict=True,
            labels=labels,
            use_cache=False,
        )

        if return_aux:
            return outputs, aux
        return outputs

    def generate(self, batch,temperature=0.8,do_sample=False,num_beams=1,max_gen_length=64,min_gen_length=1,repetition_penalty=1.0,length_penalty=1.0, num_return_sequences=1):
        input_embeds = self.wrap_emb(batch)
        generate_ids = self.llama_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=batch["tokens"].attention_mask,
            temperature=temperature,
            do_sample=do_sample,
            num_beams=num_beams,
            max_new_tokens=max_gen_length,
            min_new_tokens=min_gen_length,
            pad_token_id=self.llama_tokenizer.pad_token_id,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            num_return_sequences=num_return_sequences
            )
        output_text=self.llama_tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        outputs=[text.strip() for text in output_text]
        return outputs

    def training_step(self, batch, batch_idx):
        if self.scheduler:
            self.scheduler.step(self.trainer.global_step, self.current_epoch, self.trainer.max_steps)
        
        self.log("flag_ratio", float(batch["flag"]), on_step=True, on_epoch=True, prog_bar=True, batch_size=batch["seq"].size(0))

        if batch["flag"]:
            for _, param in self.projector.named_parameters():
                param.requires_grad = False
        else:
            for _, param in self.projector.named_parameters():
                param.requires_grad = True

        out, aux = self(batch, return_aux=True)

        lm_loss = self.configure_loss(out)

        align_loss = self.alignment_loss(
            hist_proj=aux["hist_proj"],
            tgt_proj=aux["tgt_proj"],
            seq_ratings=batch["seq_rating"],
            target_rating=batch["target_rating"],
            len_seq=batch["len_seq"],
            gamma=self.hparams.align_gamma,
        )

        loss = lm_loss + self.hparams.align_lambda * align_loss
        bs = batch["seq"].size(0)
        self.log("loss", loss, on_step=True, on_epoch=True, prog_bar=True, batch_size=bs)
        self.log("lm_loss", lm_loss, on_step=True, on_epoch=True, prog_bar=False, batch_size=bs)
        self.log("align_loss", align_loss, on_step=True, on_epoch=True, prog_bar=False, batch_size=bs)

        if self.scheduler:
            self.log("lr", self.scheduler.optimizer.param_groups[0]["lr"], on_step=True, on_epoch=True, prog_bar=True, batch_size=bs)

        return loss

        
    def on_validation_epoch_start(self):
        self.llama_model.config.use_cache = True
        self.val_content = {"generate": [], "real": [], "cans": []}
        self.test_in_val_content = {"generate": [], "real": [], "cans": []}

    @torch.no_grad()
    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        generate_output = self.generate(batch)

        output = []
        for i, gen in enumerate(generate_output):
            real = batch["correct_answer"][i]
            cans = batch["cans_name"][i]
            gen = (gen or "").strip().split("\n")[0]
            output.append((gen, real, cans, dataloader_idx))
        return output

    def on_validation_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        for gen, real, cans, dlidx in outputs:
            if dlidx == 0:  # val
                self.val_content["generate"].append(gen)
                self.val_content["real"].append(real)
                self.val_content["cans"].append(cans)
            else:           # test (during val loop)
                self.test_in_val_content["generate"].append(gen)
                self.test_in_val_content["real"].append(real)
                self.test_in_val_content["cans"].append(cans)

    def on_validation_epoch_end(self):
        if not os.path.exists(self.hparams.output_dir):
            os.makedirs(self.hparams.output_dir)

        res_file = os.path.join(self.hparams.output_dir, "results.txt")

        df_val = DataFrame(self.val_content)
        df_val.to_csv(op.join(self.hparams.output_dir, "valid.csv"), index=False)

        val_hr1 = self.calculate_metrics(self.val_content)

        with open(res_file, "a") as f:
            f.write(
                f"[Validation] "
                f"HR={val_hr1}\n"
            )

        print(
            f"[Validation] "
            f"HR={val_hr1}"
        )

        self.log("val_hr", val_hr1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_metric", val_hr1, on_step=False, on_epoch=True, prog_bar=True)

        # Only run test evaluation when this is the best validation metric
        is_best = val_hr1 > self.best_val_metric
        if is_best:
            self.best_val_metric = val_hr1

        if is_best and hasattr(self, "test_in_val_content") and len(self.test_in_val_content.get("generate", [])) > 0:
            df_test = DataFrame(self.test_in_val_content)
            df_test.to_csv(op.join(self.hparams.output_dir, "test.csv"), index=False)

            t_hr1 = self.calculate_metrics(self.test_in_val_content)

            with open(res_file, "a") as f:
                f.write(
                    f"[Test] "
                    f"HR={t_hr1}\n"
                )

            print(
                f"[Test] "
                f"HR={t_hr1}"
            )

            # Lightning log (test)
            self.log("test_hr", t_hr1, on_step=False, on_epoch=True, prog_bar=True)
            self.log("test_metric", t_hr1, on_step=False, on_epoch=True, prog_bar=True)


    def on_test_epoch_start(self):
        self.llama_model.config.use_cache = True
        self._test_t0 = time.time()
        self.test_content={
            "generate":[],
            "real":[],
            "cans":[],
        }

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        generate_output = self.generate(batch)
        output = []
        for i, generate in enumerate(generate_output):
            real = batch["correct_answer"][i]
            cans = batch["cans_name"][i]
            generate = generate.strip().split("\n")[0]
            output.append((generate, real, cans))
        return output

    def on_test_batch_end(self, outputs, batch, batch_idx, dataloader_idx):
        for generate, real, cans in outputs:
            self.test_content["generate"].append(generate)
            self.test_content["real"].append(real)
            self.test_content["cans"].append(cans)

    def _on_pointwise_test_epoch_end(self, total_infer_time: float):
        df = DataFrame(self.test_content)
        if not os.path.exists(self.hparams.output_dir):
            os.makedirs(self.hparams.output_dir)
        df.to_csv(op.join(self.hparams.output_dir, "test.csv"))

        hr1 = self.calculate_metrics(self.test_content)
        metric = hr1
        self.log("test_hr", hr1, on_step=False, on_epoch=True, prog_bar=True)
        self.log("metric", metric, on_step=False, on_epoch=True, prog_bar=True)
        n_users = len(self.test_content.get("generate", []))
        avg_infer_time = total_infer_time / max(1, n_users)

        self.log(
            "test_total_infer_time_s",
            float(total_infer_time),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "test_avg_infer_time_per_user_s",
            float(avg_infer_time),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        res_file = os.path.join(self.hparams.output_dir, "results.txt")
        with open(res_file, "a") as f:
            f.write(
                f"\n [Test mode={self.hparams.add}]"
                f"HR={hr1}, "
                f"test_total_infer_time_s={total_infer_time:.4f}, "
                f"test_avg_infer_time_per_user_s={avg_infer_time:.6f}, "
                f"users={n_users}\n"
                f"metric={metric:.4f}\n"
            )
        print(
            f"[Test mode={self.hparams.add}]"
            f"HR={hr1}, "
            f"test_total_infer_time_s={total_infer_time:.4f}, "
            f"test_avg_infer_time_per_user_s={avg_infer_time:.6f}, "
            f"users={n_users}\n"
            f"metric={metric:.4f}\n"
        )

    def on_pair_test_epoch_end(self, total_infer_time: float):
        """Pairwise test summary; used when running with pairwise dataset."""
        if not os.path.exists(self.hparams.output_dir):
            os.makedirs(self.hparams.output_dir)

        df = DataFrame(self.test_content)
        df.to_csv(op.join(self.hparams.output_dir, "test.csv"), index=False)

        pair_acc = self.calculate_pairwise_acc(self.test_content)
        metric = pair_acc

        self.log(
            "test_pair_acc",
            pair_acc,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log("metric", metric, on_step=False, on_epoch=True, prog_bar=True)

        n_users = len(self.test_content.get("generate", []))
        avg_infer_time = total_infer_time / max(1, n_users)

        self.log(
            "test_total_infer_time_s",
            float(total_infer_time),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        self.log(
            "test_avg_infer_time_per_user_s",
            float(avg_infer_time),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        res_file = os.path.join(self.hparams.output_dir, "results.txt")
        with open(res_file, "a") as f:
            f.write(
                f"[Test] "
                f"pair_acc={pair_acc}, "
                f"test_total_infer_time_s={total_infer_time:.4f}, "
                f"test_avg_infer_time_per_user_s={avg_infer_time:.6f}, "
                f"users={n_users}\n"
                f"metric={metric:.4f}\n"
            )

        print(
            f"[Test] "
            f"pair_acc={pair_acc}, "
            f"test_total_infer_time_s={total_infer_time:.4f}, "
            f"test_avg_infer_time_per_user_s={avg_infer_time:.6f}, "
            f"users={n_users}\n"
            f"metric={metric:.4f}\n"
        )

    def on_test_epoch_end(self):
        total_infer_time = time.time() - getattr(self, "_test_t0", time.time())

        # If using pairwise dataset, run pairwise test summary; otherwise run vanilla test summary.
        if getattr(self.hparams, "dataset", "") == "osa_pair_data":
            return self.on_pair_test_epoch_end(total_infer_time)
        else:
            return self._on_pointwise_test_epoch_end(total_infer_time)




    def configure_optimizers(self):
        if hasattr(self.hparams, 'weight_decay'):
            weight_decay = self.hparams.weight_decay
        else:
            weight_decay = 0
        optimizer = torch.optim.Adam([
            {'params': self.projector.parameters(), 'lr': self.hparams.lr, 'weight_decay':weight_decay},
            {'params': self.llama_model.parameters(), 'lr': self.hparams.lr}
        ])

        if self.hparams.lr_scheduler is None:
            return optimizer
        else:
            max_step = self.trainer.max_steps
            warmup_steps = max_step // 20
            if self.hparams.lr_scheduler == 'cosine':
                self.scheduler = LinearWarmupCosineLRScheduler(optimizer,
                                                  max_step=max_step,
                                                  min_lr=self.hparams.lr_decay_min_lr,
                                                  init_lr=self.hparams.lr,
                                                  warmup_steps=warmup_steps,
                                                  warmup_start_lr=self.hparams.lr_warmup_start_lr)
            else:
                self.scheduler = None
                raise ValueError('Invalid lr_scheduler type!')
            return optimizer

    def configure_loss(self, out, labels=None):
        loss = self.hparams.loss.lower()
        if loss == 'lm':
            return out.loss
        else:
            raise ValueError("Invalid Loss Type!")
        
    def on_save_checkpoint(self, checkpoint):
        if self.hparams.save == 'part':
            checkpoint.pop('optimizer_states')
            to_be_removed = []
            for key, value in checkpoint['state_dict'].items():
                try:
                    if not self.get_parameter(key).requires_grad:
                        to_be_removed.append(key)
                except AttributeError:
                    to_be_removed.append(key)
            for key in to_be_removed:
                checkpoint['state_dict'].pop(key)
        elif self.hparams.save == 'all':
            pass
        
    def load_llm(self, llm_path):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        print('Loading LLAMA')
        # --- Tokenizer ---
        self.llama_tokenizer = AutoTokenizer.from_pretrained(llm_path, use_fast=False)
        if self.llama_tokenizer.pad_token is None:
            self.llama_tokenizer.pad_token = self.llama_tokenizer.eos_token
        self.llama_tokenizer.padding_side = "right"

        added = self.llama_tokenizer.add_special_tokens({
            'pad_token': self.llama_tokenizer.pad_token,  
            'additional_special_tokens': ['[PH]','[HistoryEmb]','[CansEmb]','[ItemEmb]']
        })

        dtype = torch.bfloat16
        self.llama_model = AutoModelForCausalLM.from_pretrained(
            llm_path,
            torch_dtype=dtype,
            device_map="auto"
        )

        if added > 0:
            self.llama_model.resize_token_embeddings(len(self.llama_tokenizer))

        mode = getattr(self.hparams, 'llm_tuning', 'lora')
        if mode == 'lora':
            from peft import PeftModel, LoraConfig, TaskType, get_peft_model
            if getattr(self.hparams, 'peft_dir', None):
                self.llama_model = PeftModel.from_pretrained(
                    self.llama_model,
                    self.hparams.peft_dir,
                    is_trainable=True
                )
            else:
                if getattr(self.hparams, 'peft_config', None):
                    peft_config = LoraConfig(**LoraConfig.from_json_file(self.hparams.peft_config))
                else:
                    peft_config = LoraConfig(
                        task_type=TaskType.CAUSAL_LM,
                        inference_mode=False,
                        r=self.hparams.lora_r,
                        lora_alpha=self.hparams.lora_alpha,
                        lora_dropout=self.hparams.lora_dropout,
                        target_modules=['k_proj','v_proj','q_proj','o_proj','gate_proj','up_proj','down_proj']
                    )
                self.peft_config = peft_config
                self.llama_model = get_peft_model(self.llama_model, peft_config)
            self.llama_model.print_trainable_parameters()

        elif mode == 'freeze':
            for _, param in self.llama_model.named_parameters():
                param.requires_grad = False

        elif mode == 'freeze_lora':
            from peft import PeftModel, LoraConfig, TaskType, get_peft_model
            if getattr(self.hparams, 'peft_dir', None):
                self.llama_model = PeftModel.from_pretrained(
                    self.llama_model,
                    self.hparams.peft_dir,
                    is_trainable=True
                )
            else:
                if getattr(self.hparams, 'peft_config', None):
                    peft_config = LoraConfig(**LoraConfig.from_json_file(self.hparams.peft_config))
                else:
                    peft_config = LoraConfig(
                        task_type=TaskType.CAUSAL_LM,
                        inference_mode=False,
                        r=self.hparams.lora_r,
                        lora_alpha=self.hparams.lora_alpha,
                        lora_dropout=self.hparams.lora_dropout,
                        target_modules=['k_proj','v_proj','q_proj','o_proj','gate_proj','up_proj','down_proj']
                    )
                self.peft_config = peft_config
                self.llama_model = get_peft_model(self.llama_model, peft_config)

            for _, param in self.llama_model.named_parameters():
                param.requires_grad = False
            self.llama_model.print_trainable_parameters()
        else:
            raise NotImplementedError(f"Unknown llm_tuning mode: {mode}")

        print('Loading LLAMA Done')

    def load_projector(self):
        name = self.hparams.model_name
        camel_name = ''.join([i.capitalize() for i in name.split('_')])
        try:
            Model = getattr(importlib.import_module(
                '.'+name, package=__package__), camel_name)
        except:
            raise ValueError(
                f'Invalid Module File Name or Invalid Class Name {name}.{camel_name}!')
        self.projector = self.instancialize(Model, rec_size=2*self.hparams.rec_size, llm_size=self.llama_model.config.hidden_size)

    def instancialize(self, Model, **other_args):
        class_args = inspect.getargspec(Model.__init__).args[1:]
        inkeys = self.hparams.keys()
        args1 = {}
        for arg in class_args:
            if arg in inkeys:
                args1[arg] = getattr(self.hparams, arg)
        args1.update(other_args)
        return Model(**args1)

    def load_rec_model(self, rec_model_path):
        print('Loading Rec Model')
        from recommender.sasrec import SASRec  

        self.rec_model = torch.load(rec_model_path, map_location="cpu", weights_only=False)
        self.rec_model.eval()
        for name, param in self.rec_model.named_parameters():
            param.requires_grad = False
        print('Loding Rec model Done')

    def encode_items(self, seq):
        item_rec_embs = self.rec_model.cacu_x(seq)
        item_txt_embs=self.projector(item_rec_embs)
        return item_txt_embs

    def _user_state(self, seq, len_seq):
        with torch.no_grad():
            return self.rec_model.cacul_h(seq, len_seq)  # [B,d_rec]

    def encode_ui_hist(self, seq, len_seq):
        s_u = self._user_state(seq, len_seq)
        e_hist = self.rec_model.cacu_x(seq)             # [B,L,d_rec]
        s_u_hist = s_u.unsqueeze(1).expand(-1, seq.size(1), -1)
        return self.projector(torch.cat([s_u_hist, e_hist], dim=-1))

    def encode_ui_cans(self, hist_seq, hist_len, cans):
        s_u = self._user_state(hist_seq, hist_len)
        e_c = self.rec_model.cacu_x(cans)               # [B,C,d_rec]
        s_u_c = s_u.unsqueeze(1).expand(-1, cans.size(1), -1)
        return self.projector(torch.cat([s_u_c, e_c], dim=-1))

    def encode_ui_tgt(self, hist_seq, hist_len, item_id):
        s_u = self._user_state(hist_seq, hist_len)
        e_tgt = self.rec_model.cacu_x(item_id)
        if e_tgt.dim() == 3: e_tgt = e_tgt.squeeze(1)
        return self.projector(torch.cat([s_u, e_tgt], dim=-1))

    def embed_tokens(self, token_ids):
        embeds = self.llama_model.base_model.embed_tokens(token_ids)
        return embeds
    
    def wrap_emb(self, batch, return_aux=False):
        input_ids = batch["tokens"].input_ids
        base_embeds = self.llama_model.get_input_embeddings()(input_ids)  # [B,T,D]

        his_token_id  = self.llama_tokenizer("[HistoryEmb]", return_tensors="pt", add_special_tokens=False).input_ids.item()
        cans_token_id = self.llama_tokenizer("[CansEmb]",    return_tensors="pt", add_special_tokens=False).input_ids.item()
        item_token_id = self.llama_tokenizer("[ItemEmb]",    return_tensors="pt", add_special_tokens=False).input_ids.item()

        hist_proj = self.encode_ui_hist(batch["seq"], batch["len_seq"])                 # [B,L,D]
        cans_proj = self.encode_ui_cans(batch["seq"], batch["len_seq"], batch["cans"])  # [B,C,D]
        tgt_proj  = self.encode_ui_tgt(batch["seq"], batch["len_seq"], batch["item_id"])# [B,D]

        # dtype/device align
        hist_proj = hist_proj.to(device=base_embeds.device, dtype=base_embeds.dtype)
        cans_proj = cans_proj.to(device=base_embeds.device, dtype=base_embeds.dtype)
        tgt_proj  = tgt_proj.to(device=base_embeds.device, dtype=base_embeds.dtype)
        if tgt_proj.dim() == 3 and tgt_proj.size(1) == 1:
            tgt_proj = tgt_proj[:, 0]

        B, T, D = base_embeds.shape

        out_embeds = base_embeds.clone()

        for i in range(B):
            ids = input_ids[i]

            # history
            pos_h = (ids == his_token_id).nonzero(as_tuple=False).view(-1)
            if pos_h.numel() > 0:
                L = int(batch["len_seq"][i].item())
                K = min(L, pos_h.numel())
                out_embeds[i, pos_h[:K], :] = hist_proj[i, :K, :]

            # candidates
            pos_c = (ids == cans_token_id).nonzero(as_tuple=False).view(-1)
            if pos_c.numel() > 0:
                C = int(batch["len_cans"][i].item())
                K = min(C, pos_c.numel())
                out_embeds[i, pos_c[:K], :] = cans_proj[i, :K, :]

            # target
            pos_t = (ids == item_token_id).nonzero(as_tuple=False).view(-1)
            if pos_t.numel() > 0:
                out_embeds[i, pos_t[0], :] = tgt_proj[i, :]

        if return_aux:
            return out_embeds, {"hist_proj": hist_proj, "tgt_proj": tgt_proj}
        return out_embeds





    def _align_loss(self, v: torch.Tensor, r: torch.Tensor, anchors: torch.Tensor, gamma: float):
        """
        v: [N, d_llm]
        r: [N]  (1~5)
        anchors: [5, d_llm]  (rating "1".."5" embeddings)
        """
        # r: 1~5 -> idx: 0~4
        ridx = (r.long() - 1).clamp(0, 4)

        a = anchors.index_select(0, ridx)  # [N, d_llm]

        v = F.normalize(v, dim=-1)
        a = F.normalize(a, dim=-1)

        cossim = (v * a).sum(dim=-1)  # [N]
        w = 1.0 + gamma * (r.float() - 3.0).abs()  # [N]
        return ((1.0 - cossim) * w).mean()


    def alignment_loss(self, hist_proj, tgt_proj, seq_ratings, target_rating, len_seq, gamma: float):
        anchors = self.rating_anchors.get_anchor_embeddings()  # [5, d_llm]

        # --- hist mask (valid positions only) ---
        B, L, D = hist_proj.shape
        idx = torch.arange(L, device=hist_proj.device).unsqueeze(0).expand(B, L)
        valid = idx < len_seq.unsqueeze(1)  # [B,L]

        # hist flatten
        v_hist = hist_proj[valid]                 # [N, d]
        r_hist = seq_ratings[valid].to(v_hist.device)  # [N]

        loss_hist = self._align_loss(v_hist, r_hist, anchors, gamma=gamma)

        # target
        loss_tgt = self._align_loss(tgt_proj, target_rating.to(tgt_proj.device), anchors, gamma=gamma)

        return loss_hist + loss_tgt
    

    def calculate_metrics(self, eval_content):
        """
        Compute Hit@1 only.
        """
        valid_num = 0
        correct_hit1 = 0

        gens = eval_content["generate"]
        reals = eval_content["real"]
        canss = eval_content["cans"]

        for i, gen in enumerate(gens):
            real = reals[i]
            cans = canss[i]

            gen = (gen or "").strip().lower()
            real = (real or "").strip().lower()
            cans = [(c or "").strip().lower() for c in cans]

            pos_list = []
            for c in cans:
                if not c:
                    continue
                m = re.search(re.escape(c), gen)
                if m is not None:
                    pos_list.append((m.start(), c))

            if len(pos_list) == 0:
                continue

            pos_list.sort(key=lambda x: x[0])
            matched = [c for _, c in pos_list]

            valid_num += 1

            # Hit@1: earliest mentioned candidate
            top1 = matched[0]
            if real == top1:
                correct_hit1 += 1

        hr1 = (correct_hit1 / valid_num) if valid_num > 0 else 0.0

        return round(hr1, 4)
    
    
    def calculate_pairwise_acc(
        self,
        eval_content,
        *,
        normalize: bool = True,
        missing_policy: str = "drop",
        verbose_missing: bool = False,
    ) -> float:
        import re

        if missing_policy not in ("drop", "count_as_wrong"):
            raise ValueError("missing_policy must be 'drop' or 'count_as_wrong'")

        YEAR_RE = re.compile(r"\(\s*\d{4}\s*\)")
        QUOTE_RE = re.compile(r"[\"'`´“”‘’]")
        NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
        ARTICLE_RE = re.compile(r"\b(the|a|an)\b")
        WS_RE = re.compile(r"\s+")

        def norm_text(s: str) -> str:
            s = (s or "").strip().lower()
            s = YEAR_RE.sub("", s)
            s = QUOTE_RE.sub(" ", s)
            s = ARTICLE_RE.sub(" ", s)
            s = NON_ALNUM_RE.sub(" ", s)
            s = WS_RE.sub(" ", s).strip()
            return s

        gens = eval_content.get("generate", [])
        reals = eval_content.get("real", [])

        total = hit = missing = 0

        for idx, (gen, real) in enumerate(zip(gens, reals)):
            gen = gen or ""
            real = real or ""

            if (not gen.strip()) or (not real.strip()):
                missing += 1
                if missing_policy == "drop":
                    continue
                total += 1
                continue

            total += 1

            g = norm_text(gen) if normalize else gen.strip().lower()
            r = norm_text(real) if normalize else real.strip().lower()

            if r and (r in g):
                hit += 1

        acc = hit / total if total else 0.0
        return float(round(acc, 4))
