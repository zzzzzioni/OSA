# anchors.py
from typing import List
import torch
import torch.nn as nn

class RatingAnchors(nn.Module):
    """
    Anchors from LLM embedding table using plain digit strings: "1".."5".
    """
    def __init__(self, llm_model: nn.Module, tokenizer, rating_strs: List[str]):
        super().__init__()
        self.llm_model = llm_model
        self.tokenizer = tokenizer
        self.rating_strs = rating_strs

        token_ids = []
        for s in rating_strs:
            ids = tokenizer.encode(s, add_special_tokens=False)
            token_ids.append(ids[0])

        self.register_buffer("token_ids", torch.tensor(token_ids, dtype=torch.long), persistent=False)

    def get_anchor_embeddings(self) -> torch.Tensor:
        emb_layer = self.llm_model.get_input_embeddings()
        return emb_layer(self.token_ids.to(emb_layer.weight.device))  # [5, d_llm]
