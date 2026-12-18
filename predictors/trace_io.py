"""Loading of routing traces (collect/collect_traces.py) for the predictor scripts."""
import json
import numpy as np


def load(paths, heuristic=False):
    """Concatenate traces: (arrays, meta of the first trace). Arrays per token: topk [N, L, k] (the experts each layer
    used, ascending ids), topk_ranked (the same, best first), token_id, seq_id, phase (0 = prefill, 1 = decode) and,
    with heuristic=True, xlayer_full [N, L, 8, E] (the heuristic's logits for the next 8 layers)."""
    keys = ["topk", "topk_ranked", "token_id", "seq_id", "phase"] + (["xlayer_full"] if heuristic else [])
    parts = []; meta = None; seq_off = 0
    for p in paths:
        z = np.load(p, allow_pickle=False)
        meta = meta or json.loads(str(z["meta"]))
        d = {k: z[k] for k in keys}
        d["seq_id"] = d["seq_id"] + seq_off
        seq_off = d["seq_id"].max() + 1
        parts.append(d)
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}, meta
