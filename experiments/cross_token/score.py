"""Accuracy of every predictor in data/predictions_slim on the generated tokens of the promoe set, by lead:
over all layers, over the layers predicted across a token boundary (T < d), and over the rest (T >= d).
Accuracy = share of a layer's k true experts that are among the k predicted; a layer without a prediction counts as a miss.
Needs only data/ (no traces/, no GPU):   python experiments/cross_token/score.py
To score your own predictor, add an array [N, L, 4, k] uint8 (leads 1, 2, 4, 8; 255 = no prediction) to PRED below."""
import os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "..", "data")


def score(pred, tk, dec, d):
    """pred [N, L, k], tk [N, L, k] true experts, dec [N] generated tokens. Returns (all, T < d, T >= d)."""
    N, L, k = tk.shape
    hit = np.zeros((N, L), np.int64)
    for j in range(k): hit += ((pred == tk[..., j:j + 1]) & (pred != 255)).any(-1)
    per_layer = hit[dec].sum(0) / (dec.sum() * k)
    return per_layer.mean(), per_layer[:d].mean(), per_layer[d:].mean()


if __name__ == "__main__":
    for short in ["OLMoE-1B-7B-0924-Instruct", "Qwen1.5-MoE-A2.7B-Chat", "DeepSeek-V2-Lite-Chat"]:
        tk = np.load(f"{D}/traces_slim/{short}__promoe.npz")["topk"]; PRED = dict(np.load(f"{D}/predictions_slim/{short}__promoe.npz"))
        dec = PRED.pop("phase") == 1; leads = [int(h) for h in PRED.pop("horizons")]; PRED.pop("seq_id")
        print(f"\n{short}: {int(dec.sum())} generated tokens, {tk.shape[1]} layers, k={tk.shape[2]}    accuracy: all layers / T<d / T>=d")
        for nm, P in PRED.items():
            print(f"  {nm:14s}" + "".join("   d=%d: %.3f / %.3f / %.3f" % ((d,) + score(P[:, :, hi], tk, dec, d)) for hi, d in enumerate(leads)))
