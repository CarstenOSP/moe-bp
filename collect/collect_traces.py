"""Record the routing of a model on a prompt set.

The model runs in runtime/offload.py with every expert in a GPU slot; its output is bit-identical to the unmodified
model. Prompts come from eval/protocol.py: `--set` selects the prompt set. Decoding is greedy.

  python collect/collect_traces.py --model olmoe-instruct --set train
  python collect/collect_traces.py --model olmoe-instruct --set promoe
writes traces/<model>__<set>.npz and traces/hidden/<model>__<set>.f16.

For every token and every MoE layer the trace holds:
  topk           the experts the layer used, ascending ids (uint8)                         [N, L, k]
  topk_ranked    the same experts ordered by the router's weight, best first               [N, L, k]
  xlayer_full    the cross-layer heuristic (Fate, HOBBIT): the router input of layer l put through the routers of
                 layers l+1 .. l+8; logits of all experts (float16)                        [N, L, 8, E]
  token_id, seq_id, phase (0 = prefill, 1 = decode)
and traces/hidden/<name>.f16 holds every layer's router input (float16), which ProMoE's MLP is trained on and
predicts from                                                                              [N, L, h]
meta lists the prompts with their generated tokens and names the model revision.
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "runtime")); sys.path.insert(0, os.path.join(ROOT, "eval"))
import models, offload, protocol  # noqa: E402

MAX_LEAD = 8                       # the heuristic is recorded for leads 1 .. 8, the longest lead of the paper


class Recorder:
    """Hooks on the routers: keeps what each layer's router saw and chose during one forward pass."""
    def __init__(self, blocks, E):
        self.gates = [b.gate for _, _, b in blocks]
        self.L, self.E = len(blocks), E
        self.W = torch.stack([g.weight.detach().float() for g in self.gates])      # [L, E, h]
        self.handles = [g.register_forward_hook(self.hook(i)) for i, g in enumerate(self.gates)]
        self.cur = [None] * self.L

    def hook(self, li):
        def fn(mod, inp, out):
            x = inp[0]; x2 = x.reshape(-1, x.shape[-1])
            _, w, idx = out
            idx = idx.reshape(-1, idx.shape[-1])
            ranked = offload.rank_experts(idx, w.reshape(idx.shape))
            hi = min(MAX_LEAD, self.L - 1 - li)
            xl = offload.cross_logits(x2, self.W[li + 1:li + 1 + hi]) if hi > 0 else None
            self.cur[li] = (idx.sort(-1).values, ranked, xl, x2)
        return fn

    def pop(self):
        """The arrays of the forward pass that just ran: topk, topk_ranked, xlayer_full, router inputs."""
        L, E = self.L, self.E
        n = self.cur[0][0].shape[0]; dev = self.cur[0][0].device
        tk = torch.stack([c[0] for c in self.cur], 1)                              # [n, L, k]
        rk = torch.stack([c[1] for c in self.cur], 1)
        xf = torch.full((n, L, MAX_LEAD, E), float("-inf"), dtype=torch.float16, device=dev)
        for li, c in enumerate(self.cur):
            if c[2] is not None: xf[:, li, :c[2].shape[1]] = c[2].to(torch.float16)
        hid = torch.stack([c[3] for c in self.cur], 1).to(torch.float16)
        self.cur = [None] * L
        return tk.to(torch.uint8).cpu().numpy(), rk.to(torch.uint8).cpu().numpy(), xf.cpu().numpy(), hid.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="a name from eval/protocol.py MODELS")
    ap.add_argument("--set", required=True, help="prompt set from eval/protocol.py: train or promoe")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    model_id = protocol.MODELS[args.model]
    model, tok, info = models.load(model_id, args.device)
    rt = offload.Runtime(model, tok, info, args.device)
    rt.configure(caps="max", nchunks=1)
    E, k, L = info["E"], info["k"], len(info["blocks"])
    rec = Recorder(info["blocks"], E)
    recs = protocol.records(args.set)
    gc = model.generation_config.eos_token_id
    eos_ids = set(gc if isinstance(gc, (list, tuple)) else [gc]) | {tok.eos_token_id}
    eos_ids.discard(None)
    name = f"{protocol.short(args.model)}__{args.set}"
    out_path = os.path.join(ROOT, "traces", name + ".npz")
    hid_path = os.path.join(ROOT, "traces", "hidden", name + ".f16")
    os.makedirs(os.path.dirname(hid_path), exist_ok=True); hf = open(hid_path, "wb")
    print(f"model={model_id} experts={E} topk={k} moe_layers={L} expert={info['expert_bytes'] / 1e6:.1f} MB set={args.set} prompts={len(recs)}", flush=True)

    A = dict(topk=[], topk_ranked=[], xlayer_full=[], token_id=[], seq_id=[], phase=[])
    seqs = []
    t0 = time.time(); ntok = 0
    with torch.no_grad():
        for si, r in enumerate(recs):
            ids = protocol.build(tok, r)
            x = torch.tensor([ids], device=args.device)
            out = model(input_ids=x, use_cache=True)
            parts = [rec.pop()]                          # the prefill pass, then one pass per decode token
            past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1); gen = [nxt.item()]
            while len(gen) < r["out"] and gen[-1] not in eos_ids:
                out = model(input_ids=nxt[:, None], past_key_values=past, use_cache=True)
                parts.append(rec.pop())
                past = out.past_key_values; nxt = out.logits[:, -1].argmax(-1); gen.append(nxt.item())
            T = len(ids); nd = len(parts) - 1
            for j, key in enumerate(("topk", "topk_ranked", "xlayer_full")):
                A[key].append(np.concatenate([p[j] for p in parts]))
            for p in parts: hf.write(p[3].tobytes())
            A["token_id"].append(np.array(ids + gen[:nd], dtype=np.int32)); A["seq_id"].append(np.full(T + nd, si, dtype=np.int32))
            A["phase"].append(np.array([0] * T + [1] * nd, dtype=np.int8))
            seqs.append(dict(r, n_prompt=T, n_decode=nd, generated=gen))
            ntok += T + nd
            if si % 10 == 0 or si == len(recs) - 1:
                el = time.time() - t0
                print(f"  seq {si + 1}/{len(recs)} tokens={ntok} elapsed={el:.0f}s ({ntok / el:.1f} tok/s)", flush=True)
    hf.close()
    arrays = {key: np.concatenate(v) for key, v in A.items()}
    from huggingface_hub import model_info
    try: rev = model_info(model_id).sha
    except Exception: rev = None
    meta = dict(model=model_id, revision=rev, set=args.set, num_experts=int(E), topk=int(k), num_moe_layers=L, hidden_size=info["h"],
                router_names=[b[1] + ".gate" for b in info["blocks"]], seqs=seqs)
    np.savez_compressed(out_path, meta=json.dumps(meta), **arrays)
    print(f"saved {out_path} tokens={ntok} (decode {int(arrays['phase'].sum())}) in {time.time() - t0:.0f}s")
    rt.close()


if __name__ == "__main__":
    main()
