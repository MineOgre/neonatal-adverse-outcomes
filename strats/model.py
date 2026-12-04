"""STraTS and iSTraTS (Tipirneni & Reddy, 2022), as used in this study.

Adapted from the original STraTS code (github.com/sindhura97/STraTS, MIT
licence; see THIRD_PARTY_NOTICES.md). Parameter names and the order in which
parameters are created follow that code.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CVE(nn.Module):
    """Continuous value embedding of a scalar (time or value)."""

    def __init__(self, hid_dim):
        super().__init__()
        int_dim = int(np.sqrt(hid_dim))
        self.W1 = nn.Parameter(torch.empty(1, int_dim))
        self.b1 = nn.Parameter(torch.zeros(int_dim))
        self.W2 = nn.Parameter(torch.empty(int_dim, hid_dim))
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

    def forward(self, x):
        x = torch.unsqueeze(x, -1)
        return torch.matmul(torch.tanh(torch.matmul(x, self.W1) + self.b1[None, None, :]), self.W2)


class FusionAtt(nn.Module):
    """Attention weights over the observations of a child."""

    def __init__(self, hid_dim):
        super().__init__()
        self.W = nn.Parameter(torch.empty(hid_dim, hid_dim))
        self.b = nn.Parameter(torch.zeros(hid_dim))
        self.u = nn.Parameter(torch.empty(hid_dim, 1))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.u)

    def forward(self, x, mask):
        att = torch.tanh(torch.matmul(x, self.W) + self.b[None, None, :])
        att = torch.matmul(att, self.u)[:, :, 0]
        att = att + (1 - mask) * torch.finfo(att.dtype).min
        return torch.softmax(att, dim=-1)


class Transformer(nn.Module):
    """Transformer layers without layer normalisation (residuals are averaged)."""

    def __init__(self, args):
        super().__init__()
        self.N = args.num_layers
        self.d = args.hid_dim
        self.dff = self.d * 2
        self.attention_dropout = args.attention_dropout
        self.dropout = args.dropout
        self.h = args.num_heads
        self.dk = self.d // self.h
        self.all_head_size = self.dk * self.h
        self.Wq = nn.Parameter(self.init_proj((self.N, self.h, self.d, self.dk)))
        self.Wk = nn.Parameter(self.init_proj((self.N, self.h, self.d, self.dk)))
        self.Wv = nn.Parameter(self.init_proj((self.N, self.h, self.d, self.dk)))
        self.Wo = nn.Parameter(self.init_proj((self.N, self.all_head_size, self.d)))
        self.W1 = nn.Parameter(self.init_proj((self.N, self.d, self.dff)))
        self.b1 = nn.Parameter(torch.zeros((self.N, 1, 1, self.dff)))
        self.W2 = nn.Parameter(self.init_proj((self.N, self.dff, self.d)))
        self.b2 = nn.Parameter(torch.zeros((self.N, 1, 1, self.d)))

    @staticmethod
    def init_proj(shape):
        scale = np.sqrt(6 / (shape[-1] + shape[-2]))
        return torch.rand(shape) * 2 * scale - scale

    def forward(self, x, mask):
        bsz, max_len, _ = x.size()
        # Only padded keys are masked, not padded queries. With all keys of a
        # padded query masked, the GPU kernels for heads of 4+ dimensions return NaN, which
        # reaches the prediction through the pooling (0 * NaN). The observations of a child
        # get the same result either way.
        attn_mask = (1 - mask[:, None, :]) * torch.finfo(x.dtype).min
        attn_mask = attn_mask[:, None, :, :].expand(-1, -1, max_len, -1)
        for i in range(self.N):
            q = torch.einsum('bld,hde->bhle', x, self.Wq[i])
            k = torch.einsum('bld,hde->bhle', x, self.Wk[i])
            v = torch.einsum('bld,hde->bhle', x, self.Wv[i])
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask.expand(-1, self.h, -1, -1),
                dropout_p=self.attention_dropout if self.training else 0.0, is_causal=False)
            all_head_op = torch.matmul(attn_out.permute(0, 2, 1, 3).reshape(bsz, max_len, -1), self.Wo[i])
            x = (F.dropout(all_head_op, self.dropout, self.training) + x) / 2
            ffn_op = torch.matmul(F.gelu(torch.matmul(x, self.W1[i]) + self.b1[i]), self.W2[i]) + self.b2[i]
            x = (F.dropout(ffn_op, self.dropout, self.training) + x) / 2
        return x


class Strats(nn.Module):
    """STraTS (model_type 'strats') or iSTraTS ('istrats').

    Heads: pretraining predicts one value per variable (forecast_head);
    fine-tuning after pretraining puts binary_head on top of forecast_head;
    training without pretraining has binary_head only.
    """

    def __init__(self, args, pretrain, finetune):
        super().__init__()
        self.args = args
        self.pretrain = pretrain
        self.finetune = finetune
        if args.model_type != 'istrats':
            self.demo_emb = nn.Sequential(nn.Linear(args.D, args.hid_dim * 2), nn.Tanh(),
                                          nn.Linear(args.hid_dim * 2, args.hid_dim))
        ts_demo_emb_size = args.hid_dim + args.D if args.model_type == 'istrats' else args.hid_dim * 2
        if pretrain:
            self.forecast_head = nn.Linear(ts_demo_emb_size, args.V)
        elif finetune:
            self.forecast_head = nn.Linear(ts_demo_emb_size, args.V)
            self.binary_head = nn.Linear(args.V, 1)
        else:
            self.binary_head = nn.Linear(ts_demo_emb_size, 1)
        if not pretrain:
            self.pos_class_weight = torch.tensor(args.pos_class_weight)
        self.cve_time = CVE(args.hid_dim)
        self.cve_value = CVE(args.hid_dim)
        self.variable_emb = nn.Embedding(args.V, args.hid_dim)
        self.transformer = Transformer(args)
        self.fusion_att = FusionAtt(args.hid_dim)
        self.dropout = args.dropout
        self.V = args.V

    def forward(self, values, times, varis, obs_mask, demo, labels=None,
                forecast_values=None, forecast_mask=None, return_logits=False):
        bsz = values.size(0)
        if self.training:
            # Variable dropout: all observations of a variable are hidden with probability `dropout`
            with torch.no_grad():
                var_mask = (torch.rand((bsz, self.V), device=values.device) <= self.dropout).int()
                for v in range(self.V):
                    obs_mask = obs_mask * (1 - (varis == v).int() * var_mask[:, v:v + 1])

        demo_emb = self.demo_emb(demo) if self.args.model_type == 'strats' else demo
        triplet_emb = self.cve_time(times) + self.cve_value(values) + self.variable_emb(varis)
        triplet_emb = F.dropout(triplet_emb, self.dropout, self.training)
        contextual_emb = self.transformer(triplet_emb, obs_mask)
        attention_weights = self.fusion_att(contextual_emb, obs_mask)[:, :, None]
        pooled = triplet_emb if self.args.model_type == 'istrats' else contextual_emb
        ts_demo_emb = torch.cat(((pooled * attention_weights).sum(dim=1), demo_emb), dim=-1)

        if self.pretrain:
            pred = self.forecast_head(ts_demo_emb)
            out = (forecast_mask * (pred - forecast_values) ** 2).sum() / forecast_mask.sum()
        else:
            logits = (self.binary_head(self.forecast_head(ts_demo_emb)) if self.finetune
                      else self.binary_head(ts_demo_emb))[:, 0]
            if labels is not None:
                out = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=self.pos_class_weight)
            else:
                out = logits if return_logits else torch.sigmoid(logits)
        return out
