"""Pre-registered rule: for a trained checkpoint, use the encoder (online/EMA) with the higher mean GUE dev MCC
(selected view).  Prints the encoder name.  Usage: python src/pick_encoder.py <run> <tag>"""
import json, sys
run, tag = sys.argv[1], sys.argv[2]
s = {e: json.load(open(f'results/{run}/ckpt_{tag}_{e}_dev.json'))['gue_linear']['selected_dev_mean'] for e in ('online', 'ema')}
print(max(s, key=lambda e: (s[e], e == 'online')))
