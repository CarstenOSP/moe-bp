"""Inline predictor = offline dump (plan.md WP-D "done when"), and the predictor's cost inside a run (E8).

Runs the prompts of a set in order through the real runtime with the bounded tables + gate computed inline
(runtime/rt_predictors.py TablesInline -> predictors/fastpred.c), cold start, and compares every decode-token
prediction with the offline cold-start dump written by `predictors/fast.py --score <set> --dump`.

  python eval/inline_check.py --model olmoe --set dev-gsm8k
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("runtime", "eval", "analysis", "predictors"): sys.path.insert(0, os.path.join(ROOT, d_))
import models, offload, protocol  # noqa: E402
from rt_predictors import TablesInline  # noqa: E402
from run import trace_rows  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe"); ap.add_argument("--set", default="dev-gsm8k")
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (a prefix, so the predictor state matches the dump)")
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    spec = protocol.MODELS[args.model]; short = spec["id"].split("/")[-1]
    z = np.load(os.path.join(ROOT, "traces", f"{short}__{args.set}.npz")); meta = json.loads(str(z["meta"])); seqs = meta["seqs"]
    D = np.load(os.path.join(ROOT, "traces", "predictions", f"{short}__{args.set}__cold.npz")); dh = D["horizons"].tolist(); P = D["tables"]
    rows = trace_rows(z)
    model, tok, info = models.load(spec["id"])
    rt = offload.Runtime(model, tok, info)
    hs = [d for d in args.horizons if d < rt.L]
    pred = TablesInline(rt, hs, record=True)
    rt.configure(caps="max", nchunks=3, predictor=pred)
    gc = model.generation_config.eos_token_id; eos = (set(gc if isinstance(gc, (list, tuple)) else [gc]) | {tok.eos_token_id}) - {None}
    mism = 0; nd = 0; t0 = time.time()
    for i, r in enumerate(seqs[:args.limit]):
        g = rt.generate(torch.tensor([protocol.build(tok, r, spec["chat"])[0]]), r["n_decode"] + 1, eos=eos if r["eos"] else (), seq_index=i, expect=r["generated"])
        mism += g["mismatches"]; nd += g["n_decode"]
    same = tot = 0; bad = []
    for seq, step, Tt, d, ranked in pred.record:
        a, T0 = rows[seq]; n = a + T0 + step
        if n >= rows[("n", seq)]: continue                      # prediction for a token after the last one
        ref = P[n, Tt, dh.index(d)].tolist(); tot += 1
        if ref == ranked[:len(ref)]: same += 1
        elif len(bad) < 5: bad.append(dict(seq=seq, step=step, layer=Tt, d=d, inline=ranked[:8], offline=ref[:8]))
    out = dict(model=spec["id"], set=args.set, prompts=len(seqs[:args.limit]), decode_tokens=nd, horizons=hs, predictions_compared=tot, identical=same, share_identical=same / max(tot, 1),
               token_mismatch_vs_trace=mism, first_differences=bad, calls=pred.calls, gate_us_per_layer=pred.t_gate / max(pred.calls, 1) * 1e6,
               tables_us_per_layer=pred.t_tables / max(pred.calls, 1) * 1e6, seconds=time.time() - t0)
    print(f"{short} / {args.set}: {tot} inline predictions (d = {hs}) over {nd} decode tokens; identical to the offline dump: {same} ({out['share_identical']:.4%}); trace mismatches {mism}")
    print(f"  cost per MoE layer inside the run, all lookaheads: gate products + GPU->host copy {out['gate_us_per_layer']:.0f} us, tables (predict + update, {len(hs)} lookaheads) {out['tables_us_per_layer']:.0f} us")
    json.dump(out, open(os.path.join(args.out, f"inline_check_{short}__{args.set}.json"), "w"), indent=1)
    pred.close(); rt.close()


if __name__ == "__main__":
    main()
