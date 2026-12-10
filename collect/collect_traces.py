"""Collect MoE routing traces through the offloading runtime (plan.md WP-B).

The model runs in runtime/offload.py (experts in pinned host RAM, on-demand loading into GPU slots), so models
larger than the GPU can be traced on one 24 GB card; its output is bit-identical to the unmodified model.
Prompts come from eval/protocol.py: `--set NAME` selects a fixed prompt list (chat template, dataset rows,
input-length rule, output cap).

For every token and every MoE layer the trace holds:
  logits         full router logits (float16)                                              [N, L, E]
  topk           the experts the model actually used, ascending ids (uint8)               [N, L, k]
  topk_ranked    the same experts ordered by the router's weight, best first               [N, L, k]
  xlayer         cross-layer gate (Fate / HOBBIT): the router input of layer l pushed through the routers of
                 layers l+1..l+H; top-2k ids (int16) and logits (float16)                  [N, L, H, 2k]
  xlayer_full    the same for all experts, for the first --full-horizon lookaheads         [N, L, Hf, E]
  token_id, seq_id, pos, phase (0 = prefill, 1 = decode)
and, with --save-hidden, every layer's router input (float16) in traces/hidden/<name>.f16  [N, L, h]
(what ProMoE's MLP is trained on). meta records the prompt list, the model revision and the self-check.

Self-check: the stored `topk` comes from the router's own output; the script also counts how often the top-k of
the stored float16 logits differs from it (ties / rounding) and reports the share.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "runtime")); sys.path.insert(0, os.path.join(ROOT, "eval"))
import models, offload, protocol  # noqa: E402


class Recorder:
    def __init__(self, blocks, E, k, H, Hf, save_hidden):
        self.gates = [b.gate for _, _, b in blocks]
        self.L, self.E, self.k, self.H, self.Hf, self.save_hidden = len(blocks), E, k, H, Hf, save_hidden
        self.W = torch.stack([g.weight.detach().float() for g in self.gates])      # [L, E, h]
        self.handles = [g.register_forward_hook(self.hook(i)) for i, g in enumerate(self.gates)]
        self.cur = [None] * self.L
        self.mismatch = 0; self.total = 0

    def hook(self, li):
        def fn(mod, inp, out):
            x = inp[0]; x2 = x.reshape(-1, x.shape[-1])
            logits, w, idx = out
            logits = logits.reshape(-1, self.E).float(); idx = idx.reshape(-1, idx.shape[-1])
            ranked = offload.rank_experts(idx, w.reshape(idx.shape))
            hi = min(self.H, self.L - 1 - li)
            xl = offload.cross_logits(x2, self.W[li + 1:li + 1 + hi]) if hi > 0 else None
            self.cur[li] = (logits, idx.sort(-1).values, xl, x2 if self.save_hidden else None, ranked)
        return fn

    def pop(self):
        L, E, k, H, Hf = self.L, self.E, self.k, self.H, self.Hf
        n = self.cur[0][0].shape[0]; dev = self.cur[0][0].device
        lg = torch.stack([c[0] for c in self.cur], 1)                              # [n, L, E]
        tk = torch.stack([c[1] for c in self.cur], 1)                              # [n, L, k]
        rk = torch.stack([c[4] for c in self.cur], 1)
        mine = lg.half().float().topk(k, -1).indices.sort(-1).values
        self.mismatch += int((mine != tk).any(-1).sum()); self.total += n * L
        xi = torch.full((n, L, H, 2 * k), -1, dtype=torch.int16, device=dev)
        xv = torch.full((n, L, H, 2 * k), float("-inf"), dtype=torch.float16, device=dev)
        xf = torch.full((n, L, Hf, E), float("-inf"), dtype=torch.float16, device=dev)
        for li, c in enumerate(self.cur):
            if c[2] is None: continue
            hi = c[2].shape[1]
            top = c[2].topk(min(2 * k, E), -1)
            xi[:, li, :hi, :top.indices.shape[-1]] = top.indices.to(torch.int16); xv[:, li, :hi, :top.indices.shape[-1]] = top.values.to(torch.float16)
            f = min(hi, Hf); xf[:, li, :f] = c[2][:, :f].to(torch.float16)
        hid = torch.stack([c[3] for c in self.cur], 1).to(torch.float16).cpu().numpy() if self.save_hidden else None
        self.cur = [None] * L
        return lg.to(torch.float16).cpu().numpy(), tk.to(torch.uint8).cpu().numpy(), xi.cpu().numpy(), xv.cpu().numpy(), xf.cpu().numpy(), hid, rk.to(torch.uint8).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe", help="a name from eval/protocol.py MODELS, or a Hugging Face id")
    ap.add_argument("--set", default="dev-wikitext", help="prompt set from eval/protocol.py")
    ap.add_argument("--horizon", type=int, default=16, help="cross-layer lookaheads stored as top-2k")
    ap.add_argument("--full-horizon", type=int, default=8, help="cross-layer lookaheads stored for all experts")
    ap.add_argument("--save-hidden", action="store_true", help="also store every layer's router input (training split)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N prompts (smoke test)")
    ap.add_argument("--prefetch", type=int, default=0, help="prefetch with the cross-layer gate through the next P routers while collecting "
                    "(faster on models that do not fit; the trace is the same, the runtime's output does not depend on the cache or the prefetcher)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    spec = protocol.spec(args.model) if args.model in {**protocol.MODELS, **protocol.EXTRA_MODELS} else protocol.BY_ID[args.model]
    name = args.model if args.model in {**protocol.MODELS, **protocol.EXTRA_MODELS} else spec["name"]
    if not protocol.records(args.set, name):
        print(f"set {args.set} is not collected for {name} (eval/protocol.py SCALE)"); return
    model, tok, info = models.load(spec["id"], args.device)
    rt = offload.Runtime(model, tok, info, args.device)
    pred = None
    if args.prefetch:
        from rt_predictors import GateInline
        pred = GateInline(rt, p=args.prefetch)
    rt.configure(caps="max", nchunks=3 if pred else 1, predictor=pred)
    E, k, L = info["E"], info["k"], len(info["blocks"])
    rec = Recorder(info["blocks"], E, k, args.horizon, args.full_horizon, args.save_hidden)
    recs = protocol.records(args.set, name)[:args.limit]
    gc = model.generation_config.eos_token_id
    eos_ids = set(gc if isinstance(gc, (list, tuple)) else [gc]) | {tok.eos_token_id}
    eos_ids.discard(None)
    short = spec["id"].split("/")[-1]
    out_path = args.out or os.path.join(ROOT, "traces", f"{short}__{args.set}.npz")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    hid_path = os.path.join(ROOT, "traces", "hidden", f"{short}__{args.set}.f16")
    if args.save_hidden:
        os.makedirs(os.path.dirname(hid_path), exist_ok=True); hf = open(hid_path, "wb")
    print(f"model={spec['id']} experts={E} topk={k} moe_layers={L} expert={info['expert_bytes'] / 1e6:.1f} MB slots={rt.max_slots} ({rt.max_slots / (L * E):.0%} of experts) "
          f"non-expert={rt.non_expert_gb:.2f} GB set={args.set} prompts={len(recs)}", flush=True)

    A = dict(logits=[], topk=[], topk_ranked=[], xlayer=[], xlayer_logits=[], xlayer_full=[], token_id=[], seq_id=[], pos=[], phase=[])
    seqs = []
    t0 = time.time(); ntok = 0
    with torch.no_grad():
        for si, r in enumerate(recs):
            ids, n_content = protocol.build(tok, r, spec["chat"])
            x = torch.tensor([ids], device=args.device)
            with rt.cv: rt.eng.new_sequence()
            rt.dec_i = -1
            steps = []                                   # (token ids fed, phase)
            out = model(input_ids=x, use_cache=True)
            steps.append((ids, 0)); parts = [rec.pop()]
            past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1); gen = [nxt.item()]
            while len(gen) < r["out"] and not (r["eos"] and gen[-1] in eos_ids):
                out = model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
                steps.append(([gen[-1]], 1)); parts.append(rec.pop())
                past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1); gen.append(nxt.item())
            T = len(ids); nd = len(steps) - 1
            for key, j in (("logits", 0), ("topk", 1), ("topk_ranked", 6), ("xlayer", 2), ("xlayer_logits", 3), ("xlayer_full", 4)):
                A[key].append(np.concatenate([p[j] for p in parts]))
            if args.save_hidden:
                for p in parts: hf.write(p[5].tobytes())
            A["token_id"].append(np.array(ids + gen[:nd], dtype=np.int32)); A["seq_id"].append(np.full(T + nd, si, dtype=np.int32))
            A["pos"].append(np.arange(T + nd, dtype=np.int32)); A["phase"].append(np.array([0] * T + [1] * nd, dtype=np.int8))
            seqs.append(dict(r, n_prompt=T, n_content=n_content, n_decode=nd, generated=gen))
            ntok += T + nd
            if si % 10 == 0 or si == len(recs) - 1:
                el = time.time() - t0
                print(f"  seq {si + 1}/{len(recs)} tokens={ntok} elapsed={el:.0f}s ({ntok / el:.1f} tok/s) hit={rt.eng.stats()['hit_rate']:.2f}", flush=True)
    if args.save_hidden: hf.close()
    arrays = {key: np.concatenate(v) for key, v in A.items()}
    from huggingface_hub import model_info
    try: rev = model_info(spec["id"]).sha
    except Exception: rev = None
    meta = dict(model=spec["id"], revision=rev, workload=args.set, set=args.set, num_experts=int(E), topk=int(k), num_moe_layers=L, horizon=args.horizon,
                full_horizon=args.full_horizon, n_prompts=len(recs), n_tokens=int(ntok), full_xlayer=True, hidden=args.save_hidden, hidden_size=info["h"],
                router_names=[b[1] + ".gate" for b in info["blocks"]], expert_bytes=info["expert_bytes"], chat=spec["chat"],
                logit_topk_mismatch=rec.mismatch / max(rec.total, 1), seqs=seqs, torch=torch.__version__, collect_s=time.time() - t0)
    np.savez_compressed(out_path, meta=json.dumps(meta), **arrays)
    print(f"saved {out_path} tokens={ntok} (decode {int(arrays['phase'].sum())}) in {time.time() - t0:.0f}s; "
          f"self-check: float16-logit top-k differs from the router's choice on {rec.mismatch}/{rec.total} lookups ({meta['logit_topk_mismatch']:.2e})")
    rt.close()


if __name__ == "__main__":
    main()
