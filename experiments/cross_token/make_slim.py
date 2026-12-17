"""Writes the small files under data/ from the full traces and prediction dumps (run on the machine that holds traces/).

  data/traces_slim/<Model>__<set>.npz       routing and token ids only: meta, token_id, seq_id, pos, phase, topk, topk_ranked.
                                            Left out: the router logits, the cross-layer gate output (the heuristic) and the
                                            hidden states, which are several GB.
  data/predictions_slim/<Model>__promoe.npz the first k predictions of every predictor at leads 1, 2, 4 and 8, [N, L, 4, k]
                                            uint8 (255 = no prediction), rows = the tokens of the promoe trace:
       tables, tables_only, gate            our predictor, its vote tables alone, the heuristic (predictors/fast.py --dump)
       mlp                                  ProMoE's MLP trained for leads 1, 2, 4, 8 (baselines/build.py --suffix _mlp8)
       gate_xt, mlp_xt, mlp_xt_decode       the heuristic and the MLP extended across token boundaries (baselines/cross_token.py)
"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
T = os.path.join(ROOT, "traces"); LEADS = [1, 2, 4, 8]
for short in ["OLMoE-1B-7B-0924-Instruct", "Qwen1.5-MoE-A2.7B-Chat", "DeepSeek-V2-Lite-Chat"]:
    for st in ("train", "promoe"):
        z = np.load(f"{T}/{short}__{st}.npz")
        os.makedirs(f"{ROOT}/data/traces_slim", exist_ok=True)
        np.savez_compressed(f"{ROOT}/data/traces_slim/{short}__{st}.npz", **{k: z[k] for k in ("meta", "token_id", "seq_id", "pos", "phase", "topk", "topk_ranked")})
    k = int(json.loads(str(z["meta"]))["topk"]); out = dict(horizons=np.array(LEADS), phase=z["phase"], seq_id=z["seq_id"])
    for tag, names in (("warm", ("tables", "tables_only", "gate")), ("baselines_mlp8", ("mlp",)), ("baselines_xt", ("gate_xt", "mlp_xt", "mlp_xt_decode"))):
        p = np.load(f"{T}/predictions/{short}__promoe__{tag}.npz"); hs = [int(h) for h in p["horizons"]]
        for nm in names: out[nm] = np.ascontiguousarray(p[nm][:, :, [hs.index(d) for d in LEADS], :k])
    os.makedirs(f"{ROOT}/data/predictions_slim", exist_ok=True)
    np.savez_compressed(f"{ROOT}/data/predictions_slim/{short}__promoe.npz", **out)
    print(short, "done", flush=True)
