"""MoE-Infinity as shipped (plan.md WP-G): the one baseline that is somebody else's code.

Runs in its own environment (conda env `moeinf`: MoE-Infinity 0.2.2 and moe-store 0.2.2 release wheels,
torch 2.11 cu128, the transformers version the wheel pulls in). Prompts are read from our traces (the prompt
token ids of the same prompt set), batch 1, greedy. For each prompt: TTFT = time of generate(max_new_tokens=1);
decode speed = (N - 1) / (time of generate(max_new_tokens=N) - TTFT), cold-start prompt excluded.

  conda run -n moeinf python eval/run_moe_infinity.py --model olmoe --set dev-gsm8k
"""
import argparse, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol  # noqa: E402
IDS = {"olmoe": "allenai/OLMoE-1B-7B-0924", "dsv2-lite-chat": "deepseek-ai/DeepSeek-V2-Lite-Chat", "mixtral": "mistralai/Mixtral-8x7B-Instruct-v0.1",
       "dsv2-lite": "deepseek-ai/DeepSeek-V2-Lite", "qwen1.5-moe": "Qwen/Qwen1.5-MoE-A2.7B-Chat", "ds-moe-16b": "deepseek-ai/deepseek-moe-16b-chat"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--set", default="dev-gsm8k")
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tag", default="")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--device-memory-ratio", type=float, default=0.75)
    ap.add_argument("--offload-path", default=os.path.join(ROOT, "traces", "moe-infinity"))
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    import moe_infinity, transformers
    from moe_infinity import MoE
    mid = IDS[args.model]; short = mid.split("/")[-1]
    z = np.load(os.path.join(ROOT, "traces", f"{short}__{args.set}.npz"))
    seq, phase, tok = z["seq_id"], z["phase"], z["token_id"]
    n_seq = int(seq.max()) + 1
    order = list(range(n_seq))[::args.stride][:args.limit]
    prompts = {s: tok[(seq == s) & (phase == 0)].tolist() for s in order + [n_seq - 1]}
    cfg = {"offload_path": os.path.join(args.offload_path, short), "device_memory_ratio": args.device_memory_ratio}
    out = dict(model=mid, set=args.set, config=cfg, moe_infinity=moe_infinity.__version__, torch=torch.__version__, transformers=transformers.__version__, tokens=args.tokens)
    path = os.path.join(args.out, f"moe_infinity_{short}__{args.set}{('_' + args.tag) if args.tag else ''}.json")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime")); import linkcheck; out["link_gb_s"] = linkcheck.check(where="run_moe_infinity")
        t0 = time.time(); model = MoE(mid, cfg); out["load_s"] = time.time() - t0

        def gen(ids, n):
            x = torch.tensor([ids], device="cuda:0"); torch.cuda.synchronize(); t = time.perf_counter()
            y = model.generate(x, max_new_tokens=n, min_new_tokens=n, do_sample=False); torch.cuda.synchronize()
            return time.perf_counter() - t, y[0, len(ids):].tolist()
        reps = []
        for rep in range(args.repeats):
            gen(prompts[n_seq - 1], 8)                                   # warm-up prompt
            rows = []
            for s in order:
                t1, _ = gen(prompts[s], 1); tn, toks = gen(prompts[s], args.tokens)
                rows.append(dict(seq=s, n_prompt=len(prompts[s]), ttft=t1, total=tn, decode_s=tn - t1, n_decode=args.tokens - 1, tokens=toks))
            reps.append(rows)
            nd = sum(r["n_decode"] for r in rows); ds = sum(r["decode_s"] for r in rows)
            print(f"rep {rep}: {nd / ds:.2f} tok/s, TPOT {ds / nd * 1e3:.1f} ms, TTFT {np.mean([r['ttft'] for r in rows]) * 1e3:.0f} ms", flush=True)
        out["repeats"] = reps
        out["pcie_after"] = linkcheck.pcie()
        try: out["link_gb_s_after"] = linkcheck.measure(gb=0.25)
        except Exception: out["link_gb_s_after"] = None                  # no GPU memory left for the test copy
        if out["link_gb_s_after"] is not None: linkcheck.check(out["link_gb_s_after"], "run_moe_infinity, after the run")
        ref = json.loads(str(z["meta"]))["seqs"]
        out["tokens_equal_our_trace"] = float(np.mean([r["tokens"][:8] == ref[r["seq"]]["generated"][:8] for r in reps[0]]))
    except Exception as e:
        import traceback
        out["error"] = traceback.format_exc()[-3000:]
        print("FAILED:", repr(e)[:500])
    os.makedirs(args.out, exist_ok=True)
    json.dump(out, open(path, "w"), indent=1, default=float)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
