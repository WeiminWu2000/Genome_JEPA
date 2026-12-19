"""A stronger in-loop reward model for round 3 of the design study.

Architecture C: a residual dilated tower, wider and deeper than RewardCNN (architecture A, dev 0.779 /
test 0.691) and OracleCNN (architecture B).  Trained on split R only, exactly like the round-2 reward model,
so the separation from the check oracles (split O) and from the DRAKES judges is unchanged.  Several seeds are
trained and averaged: scoring 30k sequences costs ~1 s per member, so an ensemble is free inside the loop.

    python src/reward2.py --seeds 3 --epochs 40
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).parent))
from common import ROOT, json_dump
from reward import load, train_cnn, predict_cnn, pearson, spearman


class RewardCNN2(nn.Module):
    """residual dilated tower at constant resolution, avg+max pooling"""
    def __init__(self, ch=256, dils=(1, 2, 4, 8, 16, 32), drop=0.1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(4, ch, 15, padding=7), nn.BatchNorm1d(ch), nn.GELU())
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv1d(ch, ch, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(ch), nn.GELU(),
            nn.Dropout(drop), nn.Conv1d(ch, ch, 1), nn.BatchNorm1d(ch)) for d in dils])
        self.act = nn.GELU()
        self.head = nn.Sequential(nn.Linear(2 * ch, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 1))

    def forward(self, x):
        h = self.stem(x)
        for b in self.blocks: h = self.act(h + b(h))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], -1)).squeeze(-1)


class Ensemble:
    def __init__(self, states, cls=RewardCNN2, device='cuda'):
        self.ms = []
        for st in states:
            m = cls().to(device); m.load_state_dict(st); m.eval().requires_grad_(False); self.ms.append(m)
    def __call__(self, s, device='cuda'):
        return np.mean([predict_cnn(m, s, device=device) for m in self.ms], axis=0)


def load_reward(path, device='cuda'):
    """returns a callable s -> np.ndarray, for either a single RewardCNN or an ensemble of RewardCNN2"""
    ck = torch.load(path, map_location=device, weights_only=True)
    if 'states' in ck:
        return Ensemble(ck['states'], device=device), ck['kind']
    from reward import RewardCNN
    m = RewardCNN().to(device); m.load_state_dict(ck['state']); m.eval().requires_grad_(False)
    return (lambda s, device=device: predict_cnn(m, s, device=device)), ck['kind']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--out', default='models/reward2.pt')
    a = ap.parse_args(); t0 = time.time()
    torch.backends.cudnn.benchmark = True
    states, infos = [], []
    for i in range(a.seeds):
        print(f'=== member {i} ===', flush=True)
        m, info = train_cnn(RewardCNN2, 'R', 2000 + 13 * i, epochs=a.epochs)
        states.append({k: v.cpu() for k, v in m.state_dict().items()}); infos.append(info)
        print(f'  member {i} best dev {info["dev_pearson"]:.4f} at epoch {info["best_epoch"]}', flush=True)
    torch.save(dict(kind=f'RewardCNN2x{a.seeds}', states=states), ROOT / a.out)
    ens = Ensemble(states)
    rec = dict(kind=f'RewardCNN2x{a.seeds}', trained_on='R', seeds=a.seeds, epochs=a.epochs,
               members=[{k: v for k, v in d.items() if k != 'curve'} for d in infos], seconds=time.time() - t0)
    for split in ('dev', 'test'):
        s, y = load(split); p = ens(s)
        rec[split] = dict(pearson=pearson(p, y.numpy()), spearman=spearman(p, y.numpy()))
        rec[f'{split}_members'] = [pearson(predict_cnn(m, s), y.numpy()) for m in ens.ms]
    json_dump(rec, ROOT / a.out.replace('.pt', '.json'))
    print(json.dumps({k: v for k, v in rec.items() if k != 'members'}, indent=1))


if __name__ == '__main__':
    main()
