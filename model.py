"""Two-stream verification encoder. Attention weights are not explanations."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Stream(nn.Module):
    def __init__(self, features, dim=48):
        super().__init__()
        self.project = nn.Linear(features, dim)
        block = nn.TransformerEncoderLayer(dim, 4, dim * 2, .1, batch_first=True)
        self.encoder = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.empty = nn.Parameter(torch.zeros(dim))

    def forward(self, x, mask):
        h = self.project(x)
        t = torch.arange(x.size(1), device=x.device).float()[:, None]
        f = torch.exp(torch.arange(0, h.size(-1), 2, device=x.device) * (-math.log(10000) / h.size(-1)))
        pos = torch.zeros(x.size(1), h.size(-1), device=x.device)
        pos[:, 0::2], pos[:, 1::2] = torch.sin(t * f), torch.cos(t * f)
        safe = mask.clone()
        safe[:, 0] = True  # avoid all-masked attention rows
        h = self.encoder(h + pos, src_key_padding_mask=~safe)
        pooled = (h * mask[..., None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]
        return torch.where(mask.any(1)[:, None], pooled, self.empty)


class AuthModel(nn.Module):
    def __init__(self, key_features, mouse_features, mode='gated', dim=48):
        super().__init__()
        self.mode = mode
        self.keyboard = Stream(key_features, dim)
        self.mouse = Stream(mouse_features, dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2 + 2, 32), nn.ReLU(), nn.Linear(32, 2))
        self.output = nn.Linear(dim, 32)

    def forward(self, key, mouse, key_mask, mouse_mask):
        k, m = self.keyboard(key, key_mask), self.mouse(mouse, mouse_mask)
        present = torch.stack([key_mask.any(1), mouse_mask.any(1)], 1)
        if not present.any(1).all():
            raise ValueError('No behavioral evidence: require more input or step-up authentication.')
        if self.mode == 'keyboard':
            h = k
        elif self.mode == 'mouse':
            h = m
        else:
            logits = self.gate(torch.cat([k, m, present.float()], 1)) if self.mode == 'gated' else torch.zeros_like(present, dtype=k.dtype)
            w = logits.masked_fill(~present, -1e4).softmax(1)
            h = w[:, :1] * k + w[:, 1:] * m
        return F.normalize(self.output(h), dim=-1)


def supervised_contrastive(z, users, temperature=.1):
    scores = z @ z.T / temperature
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    positives = users[:, None].eq(users[None, :]) & ~eye
    valid = positives.any(1)
    if not valid.any():
        raise ValueError('Batch must include multiple windows per training user.')
    logits = scores.masked_fill(eye, -1e4)
    logp = logits - logits.logsumexp(1, keepdim=True)
    return -(logp * positives).sum(1)[valid].div(positives.sum(1)[valid]).mean()


class ContinuousPolicy:
    """Illustrative policy; calibrate separately before deployment."""
    def __init__(self, threshold, failures=3):
        self.threshold, self.required, self.bad = threshold, failures, 0

    def update(self, similarity=None):
        if similarity is None:
            return 'insufficient_evidence'
        self.bad = self.bad + 1 if similarity < self.threshold else 0
        return 'step_up_authentication' if self.bad >= self.required else 'continue_monitoring'
