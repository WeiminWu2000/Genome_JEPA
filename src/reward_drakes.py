"""In-loop scorer backed by DRAKES' published FINE-TUNING reward model (reward_oracle_ft.ckpt).

This is the model DRAKES itself optimises against; their separate reward_oracle_eval.ckpt is the judge and
is never loaded here.  Architecture is rebuilt locally from gReLU and only tensors are loaded
(weights_only=True), so no downloaded code is executed.

Interface matches reward2.load_reward: load_reward_drakes(path) -> (callable codes -> np.ndarray, kind).
The callable takes a LongTensor of A=0,C=1,G=2,T=3 codes, shape (n, 200), exactly as design.py produces.
"""
import os, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).parent))
PYLIBS = Path(__file__).resolve().parents[1] / 'external' / 'pylibs'
if PYLIBS.is_dir() and str(PYLIBS) not in sys.path:
    sys.path.insert(0, str(PYLIBS))

HEPG2_COL = 0          # column order of the DRAKES reward head: HepG2, K562, SK-N-SH
BATCH = 256


def build_enformer(n_tasks, n_transformers):
    from grelu.model.models import EnformerModel, BaseModel
    from grelu.model.heads import ConvHead
    m = EnformerModel(crop_len=0, n_tasks=5313, channels=1536, n_transformers=11, n_heads=8, key_len=64,
                      attn_dropout=0.05, pos_dropout=0.01, ff_dropout=0.4, final_act_func=None, final_pool_func=None)
    m.embedding.transformer_tower.blocks = m.embedding.transformer_tower.blocks[:n_transformers]
    return BaseModel(embedding=m.embedding, head=ConvHead(n_tasks=n_tasks, in_channels=3072, pool_func='avg'))


def load_grelu(path, n_tasks, n_transformers, device='cuda'):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    sd = {k[6:]: v for k, v in ck['state_dict'].items() if k.startswith('model.')}
    m = build_enformer(n_tasks, n_transformers)
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval().requires_grad_(False)


@torch.no_grad()
def predict_enformer(m, codes, device='cuda', col=HEPG2_COL, bs=BATCH):
    out = []
    for i in range(0, len(codes), bs):
        x = torch.nn.functional.one_hot(codes[i:i + bs].long().to(device), 4).float().transpose(1, 2)
        out.append(m(x).squeeze(-1)[:, col].float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def load_reward_drakes(path, device='cuda'):
    m = load_grelu(path, n_tasks=3, n_transformers=11, device=device)
    return (lambda s, device=device: predict_enformer(m, s, device=device)), 'DRAKES_reward_oracle_ft'
