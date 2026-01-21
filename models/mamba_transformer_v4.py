import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):

    def __init__(self, H):
        super().__init__()
        assert H.bert_n_emb % H.bert_n_head == 0
        # key, query, value projections for all heads
        self.key = nn.Linear(H.bert_n_emb, H.bert_n_emb)
        self.query = nn.Linear(H.bert_n_emb, H.bert_n_emb)
        self.value = nn.Linear(H.bert_n_emb, H.bert_n_emb)
        # regularization
        self.attn_drop = nn.Dropout(H.attn_pdrop)
        self.resid_drop = nn.Dropout(H.resid_pdrop)
        # output projection
        self.proj = nn.Linear(H.bert_n_emb, H.bert_n_emb)
        self.n_head = H.bert_n_head
        self.causal = True if H.sampler == 'autoregressive' else False
        if self.causal:
            block_size = np.prod(H.latent_shape)
            mask = torch.tril(torch.ones(block_size, block_size))
            self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x, layer_past=None):
        B, T, C = x.size()

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)

        present = torch.stack((k, v))
        if self.causal and layer_past is not None:
            past_key, past_value = layer_past
            k = torch.cat((past_key, k), dim=-2)
            v = torch.cat((past_value, v), dim=-2)

        # causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))

        if self.causal and layer_past is None:
            att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))

        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)
        y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)
        # re-assemble all head outputs side by side
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.resid_drop(self.proj(y))
        return y, present


class Block(nn.Module):
    """ an unassuming Transformer block """

    def __init__(self, H):
        super().__init__()
        self.ln1 = nn.LayerNorm(H.bert_n_emb)
        self.ln2 = nn.LayerNorm(H.bert_n_emb)
        self.attn = CausalSelfAttention(H)
        self.mlp = nn.Sequential(
            nn.Linear(H.bert_n_emb, 4 * H.bert_n_emb),
            nn.GELU(),  # nice
            nn.Linear(4 * H.bert_n_emb, H.bert_n_emb),
            nn.Dropout(H.resid_pdrop),
        )

    def forward(self, x, layer_past=None, return_present=False):

        attn, present = self.attn(self.ln1(x), layer_past)
        x = x + attn
        x = x + self.mlp(self.ln2(x))

        if layer_past is not None or return_present:
            return x, present
        return x
    
class RevIN(nn.Module):
    def __init__(self, num_features: int, eps=1e-5, affine=True, subtract_last=False):

        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        self.subtract_last = subtract_last
        if self.affine:
            self._init_params()

    def forward(self, x, mode:str):
        if mode == 'norm':
            self._get_statistics(x)
            x = self._normalize(x)
        elif mode == 'denorm':
            x = self._denormalize(x)
        else: raise NotImplementedError
        return x

    def _init_params(self):
        # initialize RevIN params: (C,)
        self.affine_weight = nn.Parameter(torch.ones(self.num_features))
        self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

    def _get_statistics(self, x):
        dim2reduce = tuple(range(1, x.ndim-1))
        if self.subtract_last:
            self.last = x[:,-1,:].unsqueeze(1)
        else:
            self.mean = torch.mean(x, dim=dim2reduce, keepdim=True).detach()
        self.stdev = torch.sqrt(torch.var(x, dim=dim2reduce, keepdim=True, unbiased=False) + self.eps).detach()

    def _normalize(self, x):
        if self.subtract_last:
            x = x - self.last
        else:
            x = x - self.mean
        x = x / self.stdev
        if self.affine:
            x = x * self.affine_weight
            x = x + self.affine_bias
        return x

    def _denormalize(self, x):
        if self.affine:
            x = x - self.affine_bias
            x = x / (self.affine_weight + self.eps*self.eps)
        x = x * self.stdev
        if self.subtract_last:
            x = x + self.last
        else:
            x = x + self.mean
        return x

def get_conv(layers, n_embd, conv_len, vocab_size):
    assert n_embd % (conv_len * layers) == 0 and conv_len % layers == 0, ""
    assert 1 <= layers <= 2
    result = []
    for _ in vocab_size:
        r = []
        for l in range(layers):
            r.append(nn.Conv1d(n_embd * (l + 1) // conv_len, n_embd // (layers - l), conv_len, conv_len // layers, layers // 2))  # todo: padding fishy?
            r.append(nn.ReLU())
        result.append(nn.Sequential(*r))

    return nn.ModuleList(result)

def get_transpose_conv(layers, n_embd, conv_len, vocab_size):
    result = []
    for _ in vocab_size:
        r = []
        for l in range(layers):
            r.append(nn.ConvTranspose1d(n_embd // (l + 1), n_embd * layers // ((l + 1) * conv_len), conv_len, conv_len // layers))
            r.append(nn.ReLU())
        result.append(nn.Sequential(*r))

    return nn.ModuleList(result)

from .torchnssd import Mamba2
from .mfca_block_linear import Encoder_MFCA_Stacked


class Mamba_Transformer(nn.Module):

    def __init__(self, H):
        super().__init__()

        self.vocab_size = [h + 1 for h in H.codebook_size]
        self.n_embd = H.bert_n_emb
        self.conv_len = H.conv_len
        self.block_size = H.block_size // self.conv_len
        self.n_layers = H.bert_n_layers
        self.codebook_size = H.codebook_size
        self.causal = H.sampler == 'autoregressive'

        self.conv = get_conv(H.conv_layers, H.bert_n_emb, H.conv_len, H.codebook_size)
        self.transpose_conv = get_transpose_conv(H.conv_layers, H.bert_n_emb, H.conv_len, H.codebook_size)

        if self.causal:
            self.vocab_size = H.codebook_size

        self.tok_emb = nn.ModuleList([nn.Embedding(vs, self.n_embd // self.conv_len) for vs in self.vocab_size])
        self.emb_red = nn.Linear(self.n_embd * len(self.vocab_size), self.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.block_size, self.n_embd))
        self.bar_pos_emb = nn.Parameter(torch.zeros(1, self.conv_len, self.n_embd // self.conv_len))
        self.start_tok = nn.Parameter(torch.zeros(1, 1, self.n_embd))
        self.drop = nn.Dropout(H.embd_pdrop)

        # Encoder MFCA Stacked Blocks with Shared Attention
        self.blocks = nn.Sequential(*[Encoder_MFCA_Stacked(
            q_len=256,
            d_model=512,
            n_heads=8,
            shared_attention=None,  # Pass the shared attention module
            norm='LayerNorm',
            dps=[0.3, 0.3, 0.3, 0., 0.1],
            d_state=16,
            d_k=64,
            d_v=64,
            d_ff=2048,
            activation='gelu',
            expand=2,
            res_attention=False,
            n_layers=1,
            pre_norm=False,
            store_attn=False,
            device='cuda'
        ) for _ in range(self.n_layers)])

        # Decoder head
        self.ln_f = nn.LayerNorm(self.n_embd)
        self.head = nn.ModuleList([nn.Linear(self.n_embd // self.conv_len, cs, bias=False) for cs in self.codebook_size])

    def forward(self, idx, t=None):
        # Forward logic as before
        bpe = self.bar_pos_emb[0, torch.arange(self.conv_len).repeat(idx.shape[1] // self.conv_len)]
        token_embeddings = [t(idx[:, :, i]) + bpe for i, t in enumerate(self.tok_emb)]
        token_embeddings = [c(token_embeddings[i].transpose(1, 2)).transpose(1, 2) for i, c in enumerate(self.conv)]
        token_embeddings = torch.cat(token_embeddings, -1)
        token_embeddings = self.emb_red(token_embeddings)
        token_embeddings = F.relu(token_embeddings)

        if self.causal:
            token_embeddings = torch.cat(
                (self.start_tok.repeat(token_embeddings.size(0), 1, 1), token_embeddings),
                dim=1
            )

        t = token_embeddings.shape[1]
        assert t <= self.block_size, "Cannot forward, model block size is exhausted."

        position_embeddings = self.pos_emb[:, :t, :]

        x = token_embeddings + position_embeddings
        x = self.drop(x)
        x = self.blocks(x)
        x = self.ln_f(x)

        x = [d(x.transpose(1, 2)).transpose(1, 2) for i, d in enumerate(self.transpose_conv)]

        if x[0].shape[1] > idx.shape[1]:
            pad = x[0].shape[1] - idx.shape[1]
            assert pad % 2 == 0
            pad //= 2
            x = [_x[:, pad:-pad] for _x in x]

        logits = [h(x[i]) for i, h in enumerate(self.head)]

        return logits