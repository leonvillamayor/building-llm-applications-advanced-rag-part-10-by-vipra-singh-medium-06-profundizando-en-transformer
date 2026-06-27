"""
Scaled Dot-Product Attention y Multi-Head Attention desde cero.
Contexto: lo que ocurre dentro de un encoder tipo BERT/bge/E5
que usamos para indexar documentos en un pipeline RAG.

Matemática (Vaswani et al., 2017):
    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) ) V
    MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O
        donde head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


# ---------------------------------------------------------------------------
# 1. Scaled Dot-Product Attention
# ---------------------------------------------------------------------------
def scaled_dot_product_attention(
    query: Tensor,  # (B, h, T, d_k)
    key: Tensor,    # (B, h, T, d_k)
    value: Tensor,  # (B, h, T, d_v)
    mask: Tensor | None = None,  # (B, 1, T, T) o None
) -> tuple[Tensor, Tensor]:
    """Devuelve (output, attention_weights)."""
    d_k = query.size(-1)

    # QK^T  -> (B, h, T, T): similitud entre cada par de tokens.
    scores = torch.matmul(query, key.transpose(-2, -1))

    # Escalar por sqrt(d_k) estabiliza gradientes cuando d_k crece.
    # Sin esto, los logits se saturan y softmax produce distribuciones
    # casi one-hot -> embeddings poco informativos en RAG.
    scores = scores / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    # softmax fila a fila -> pesos de atención (filas suman 1).
    attn = F.softmax(scores, dim=-1)
    return torch.matmul(attn, value), attn


# ---------------------------------------------------------------------------
# 2. Multi-Head Attention
# ---------------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model debe ser divisible por num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # dimensión por cabeza

        # Proyecciones aprendidas (en BERT/bge están en el checkpoint).
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

    def _split_heads(self, x: Tensor) -> Tensor:
        # (B, T, d_model) -> (B, h, T, d_k)
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.d_k).transpose(1, 2)

    def forward(
        self,
        x: Tensor,             # (B, T, d_model)  -> self-attention
        context: Tensor | None = None,  # para cross-attention (decoder)
        mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        context = x if context is None else context
        q = self._split_heads(self.w_q(x))
        k = self._split_heads(self.w_k(context))
        v = self._split_heads(self.w_v(context))

        out, attn = scaled_dot_product_attention(q, k, v, mask)

        # (B, h, T, d_k) -> (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(x.size(0), x.size(1), self.d_model)
        return self.w_o(out), attn


# ---------------------------------------------------------------------------
# 3. Mini-demo: trazar las dimensiones y pesos de atención
# ---------------------------------------------------------------------------
@dataclass
class DemoConfig:
    batch_size: int = 1
    seq_len: int = 6           # p.ej. 6 subword tokens
    d_model: int = 16          # mini para inspección humana
    num_heads: int = 4
    vocab_size: int = 50


def run_demo() -> None:
    cfg = DemoConfig()
    torch.manual_seed(42)

    # Simulamos embeddings de salida del embedding layer + positional.
    x = torch.randn(cfg.batch_size, cfg.seq_len, cfg.d_model)

    mha = MultiHeadAttention(cfg.d_model, cfg.num_heads)
    out, attn = mha(x)

    print("Input       :", tuple(x.shape))     # (B, T, d_model)
    print("Output      :", tuple(out.shape))   # (B, T, d_model)
    print("Attn weights:", tuple(attn.shape))  # (B, h, T, T)

    # Inspeccionemos una cabeza: qué token atiende a cuál.
    head0 = attn[0, 0].detach()
    print("\nPesos de atención — cabeza 0 (fila=query, col=key):")
    for i, row in enumerate(head0):
        weights = " ".join(f"{v:.2f}" for v in row)
        print(f"  token {i}: [{weights}]")


if __name__ == "__main__":
    run_demo()