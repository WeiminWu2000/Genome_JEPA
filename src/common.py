"""Shared model loading, data access and representation utilities for the GenomeOcean CPT study."""
import json, math, os
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
BASE = ROOT / 'assets/GenomeOcean-100M-44b24d0'
BASE_REVISION = '44b24d0f3b2a6d5dd8a0113ebda51f1615374000'
BPE = Path(os.environ.get('GJ_BPE_DIR', ROOT / 'data/genomeocean-bpe-256-v1'))
UNK, CLS, SEP, PAD, MASK = 0, 1, 2, 3, 4
WIN = 256


def load_base(dtype=torch.float32, device='cuda'):
    from transformers import MistralForCausalLM
    m = MistralForCausalLM.from_pretrained(BASE, torch_dtype=dtype, attn_implementation='sdpa')
    m.config.use_cache = False
    return m.to(device)


def load_eval_model(spec, device='cuda', encoder='online'):
    """spec: 'A' (original checkpoint) or a path to a weights file written by train.py."""
    m = load_base(torch.float32, device)
    if spec != 'A':
        sd = torch.load(spec, map_location='cpu', weights_only=True)
        sd = sd[encoder]
        missing, unexpected = m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=True), None
    m.eval().requires_grad_(False)
    return m


# ---------------------------------------------------------------- data
class Windows:
    """Read-only access to the uint16 window memmaps. Pad cells are rewritten to PAD."""
    def __init__(self, split='train'):
        self.x = np.memmap(BPE / f'{split}_windows.uint16.bin', np.uint16, 'r').reshape(-1, WIN)
        self.L = np.fromfile(BPE / f'{split}_windows.lengths.uint16.bin', np.uint16).astype(np.int64)

    def batch(self, rows):
        rows = np.asarray(rows)
        order = np.argsort(rows)                       # sorted reads are faster on GPFS
        x = np.asarray(self.x[rows[order]], dtype=np.int64)
        inv = np.empty_like(order); inv[order] = np.arange(len(order))
        x = x[inv]; L = self.L[rows]
        x[np.arange(WIN)[None] >= L[:, None]] = PAD
        return torch.from_numpy(x), torch.from_numpy(L)


def valid_mask(L, T, device=None):
    return torch.arange(T, device=device)[None] < L.to(device)[:, None]


def last_index(L):
    return (L - 1).clamp_min(0)


# ---------------------------------------------------------------- forward helpers
def hidden(model, ids, layers=None):
    """Causal forward without an attention mask.  With right padding and a causal mask, valid
    positions never attend to padding, so outputs at valid positions are exact (verified in tests).
    Returns final (post-norm) hidden state and optionally a dict of intermediate layer outputs."""
    if layers is None:
        return model.model(input_ids=ids, use_cache=False).last_hidden_state, None
    n = model.config.num_hidden_layers
    got, hooks = {}, []
    for l in layers:
        if l < n:   # residual stream after block l (1-based), before the final RMSNorm
            hooks.append(model.model.layers[l - 1].register_forward_hook(
                lambda mod, inp, out, l=l: got.__setitem__(l, out[0] if isinstance(out, tuple) else out)))
    try:
        last = model.model(input_ids=ids, use_cache=False).last_hidden_state
    finally:
        for h in hooks: h.remove()
    got[n] = last if n in layers else None
    return last, {l: got[l] for l in layers}


def pool(h, L, how):
    m = valid_mask(L, h.shape[1], h.device)
    if how == 'mean':
        return (h * m[..., None]).sum(1) / L.to(h.device)[:, None]
    if how == 'last':
        return h[torch.arange(h.shape[0], device=h.device), last_index(L).to(h.device)]
    raise ValueError(how)


def ntp_loss(logits, ids, L, reduction='mean'):
    """Predict token t+1 from prefix <= t for t+1 < L (includes the final [SEP]); padding ignored."""
    T = ids.shape[1]
    tgt = ids[:, 1:].clone()
    tgt[~valid_mask(L - 1, T - 1, ids.device)] = -100
    return F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1), ignore_index=-100, reduction=reduction)


def json_dump(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False)); tmp.replace(path)
