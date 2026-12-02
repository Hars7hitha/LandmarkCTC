import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedStreamFusion(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.emb_s = nn.Linear(126 + 2, d)
        self.emb_d = nn.Linear(132 + 2, d)
        self.emb_c = nn.Linear(27, d)
        self.gate = nn.Linear(3 * d, 3 * d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        vis = x[..., 285:287]
        es = self.emb_s(torch.cat([x[..., 0:126], vis], -1))
        ed = self.emb_d(torch.cat([x[..., 126:258], vis], -1))
        ec = self.emb_c(x[..., 258:285])
        gs, gd, gc = torch.sigmoid(self.gate(torch.cat([es, ed, ec], -1))).chunk(3, -1)
        return self.norm(gs * es + gd * ed + gc * ec)


class TransformerEnc(nn.Module):
    def __init__(self, d, layers, heads, ff, dropout, max_len=2000):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x, lens):
        T = x.size(1)
        pad = torch.arange(T, device=x.device)[None, :] >= lens[:, None]
        return self.enc(x + self.pe[:T], src_key_padding_mask=pad)


class BiLSTMEnc(nn.Module):
    def __init__(self, d, layers, dropout):
        super().__init__()
        self.rnn = nn.LSTM(d, d // 2, num_layers=layers, batch_first=True, bidirectional=True,
                           dropout=dropout if layers > 1 else 0.0)

    def forward(self, x, lens):
        packed = nn.utils.rnn.pack_padded_sequence(x, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return out


class CTCModel(nn.Module):
    def __init__(self, n_vocab, d, encoder, dropout):
        super().__init__()
        self.front = GatedStreamFusion(d)
        self.sub = nn.Sequential(nn.Conv1d(d, d, 3, stride=2, padding=1), nn.GELU())
        self.drop = nn.Dropout(dropout)
        self.enc = encoder
        self.head = nn.Linear(d, n_vocab)

    def forward(self, x, x_len):
        z = self.front(x)
        z = self.sub(z.transpose(1, 2)).transpose(1, 2)
        lens = ((x_len + 1) // 2).clamp(max=z.size(1))
        h = self.enc(self.drop(z), lens)
        return F.log_softmax(self.head(h), dim=-1), lens


def build_model(kind, n_vocab, d=128, layers=3, heads=4, ff=256, dropout=0.2):
    if kind == "transformer":
        enc = TransformerEnc(d, layers, heads, ff, dropout)
    elif kind == "lstm":
        enc = BiLSTMEnc(d, layers, dropout)
    else:
        raise ValueError(kind)
    return CTCModel(n_vocab, d, enc, dropout)


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)