import torch
from torch import nn
class _PointWiseFFN(nn.Module):
    def __init__(self, hidden_units: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.conv2 = nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):  # x: (B, T, H)
        residual = x
        y = x.transpose(1, 2)              # (B, H, T)
        y = self.conv1(y)
        y = self.dropout(y)
        y = self.relu(y)
        y = self.conv2(y)
        y = self.dropout(y)
        y = y.transpose(1, 2)              # (B, T, H)
        return y + residual


class SASRec(nn.Module):
    def __init__(self, hidden_size, item_num, state_size, dropout, device, num_heads=1):
        super().__init__()
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.item_num = int(item_num)      
        self.device = device

        self.item_embeddings = nn.Embedding(item_num + 1, hidden_size)
        nn.init.normal_(self.item_embeddings.weight, 0, 1)

        self.positional_embeddings = nn.Embedding(state_size, hidden_size)
        self.emb_dropout = nn.Dropout(dropout)

        self.ln_attn = nn.LayerNorm(hidden_size)
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,   # (B,T,H)
        )

        self.ln_ffn = nn.LayerNorm(hidden_size)
        self.ffn = _PointWiseFFN(hidden_size, dropout)

        self.last_ln = nn.LayerNorm(hidden_size)

        self.s_fc = nn.Linear(hidden_size, item_num)

    def _causal_mask(self, T: int, device):
        return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)

    def forward(self, states, len_states):
        """
        states: (B, T)  with padding index self.item_num
        len_states: (B,) effective lengths
        return: (B, item_num)
        """
        B, T = states.shape
        states = states.to(self.device)
        len_states = len_states.to(self.device)

        x = self.item_embeddings(states)  # (B,T,H)

        pos = torch.arange(T, device=self.device)
        x = x + self.positional_embeddings(pos)  # broadcast (T,H) -> (B,T,H)
        x = self.emb_dropout(x)

        # key_padding_mask: True means "padding, ignore"
        key_padding_mask = (states == self.item_num)  # (B,T)

        attn_mask = self._causal_mask(T, self.device)  # (T,T) bool

        q = self.ln_attn(x)
        attn_out, _ = self.mha(
            q, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = q + attn_out  # residual

        x = self.ln_ffn(x)
        x = self.ffn(x)

        x = self.last_ln(x)

        # last state at position len_states-1
        idx = (len_states - 1).clamp(min=0, max=T - 1)  # (B,)
        state_hidden = x[torch.arange(B, device=self.device), idx]  # (B,H)

        supervised_output = self.s_fc(state_hidden)  # (B, item_num)
        return supervised_output

    def forward_eval(self, states, len_states):
        return self.forward(states, len_states)

    def cacul_h(self, states, len_states):
        B, T = states.shape
        states = states.to(self.device)
        len_states = len_states.to(self.device)

        x = self.item_embeddings(states)
        pos = torch.arange(T, device=self.device)
        x = x + self.positional_embeddings(pos)
        x = self.emb_dropout(x)

        key_padding_mask = (states == self.item_num)
        attn_mask = self._causal_mask(T, self.device)

        q = self.ln_attn(x)
        attn_out, _ = self.mha(q, x, x, attn_mask=attn_mask, key_padding_mask=key_padding_mask, need_weights=False)
        x = q + attn_out

        x = self.ln_ffn(x)
        x = self.ffn(x)
        x = self.last_ln(x)

        idx = (len_states - 1).clamp(min=0, max=T - 1)
        state_hidden = x[torch.arange(B, device=self.device), idx]
        return state_hidden

    def cacu_x(self, x):
        return self.item_embeddings(x.to(self.device))
