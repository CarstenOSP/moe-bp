"""Output check against the unmodified model (plan.md E9, WP-F acceptance "logits are identical").

Phase 1 (reference, its own process): the checkpoint loaded by transformers as released, expert loop "eager",
run on the GPU. Models that do not fit on the card run under accelerate's cpu_offload: every module's weights
are moved to the GPU for its forward pass and back, so the arithmetic is the unmodified model's on the same
GPU kernels. deepseek-moe-16b-chat has no transformers 5 class; its reference is the checkpoint's own remote
code (trust_remote_code), if that still imports.
Phase 2: the offloading runtime in several configurations (cache size, pools, policy, chunking, reordering,
prefetching with perfect predictions). Compared per prompt: generated tokens and the logits of every step.

  python runtime/selfcheck.py --model qwen1.5-moe        -> <results>/selfcheck_<model>.json
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("runtime", "eval"): sys.path.insert(0, os.path.join(ROOT, d_))
import protocol  # noqa: E402

PROMPTS = [dict(dataset="gsm8k", index=500, mode="max", length=48, out=12, eos=False), dict(dataset="alpaca", index=500, mode="exact", length=16, out=12, eos=False),
           dict(dataset="humaneval", index=100, mode="max", length=96, out=12, eos=False)]


def greedy(model, ids, n, dev):
    x = torch.tensor([ids], device=dev); toks = []; lgs = []
    with torch.no_grad():
        out = model(input_ids=x, use_cache=True); past = out.past_key_values
        for _ in range(n):
            lg = out.logits[0, -1]; nxt = lg.argmax(-1); toks.append(int(nxt)); lgs.append(lg.float().cpu().numpy())
            out = model(input_ids=nxt.view(1, 1), past_key_values=past, use_cache=True); past = out.past_key_values
    return toks, np.stack(lgs)


def reference(args, spec, tmp):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec["id"], trust_remote_code=False)
    remote = spec["id"].endswith("deepseek-moe-16b-chat")
    kw = dict(trust_remote_code=True) if remote else dict(experts_implementation="eager")
    model = AutoModelForCausalLM.from_pretrained(spec["id"], dtype=torch.bfloat16, **kw).eval()
    nbytes = sum(p.numel() * p.element_size() for p in model.parameters())
    free = torch.cuda.mem_get_info(args.device)[0]
    if nbytes < free - 2e9:
        model.to(args.device); how = "resident on the GPU"
    else:
        from accelerate import cpu_offload
        cpu_offload(model, execution_device=torch.device(args.device)); how = "accelerate cpu_offload (weights moved to the GPU per module)"
    out = {}
    t0 = time.time()
    for i, r in enumerate(PROMPTS[:args.prompts]):
        ids, _ = protocol.build(tok, r, spec["chat"])
        toks, lg = greedy(model, ids, args.tokens, args.device)
        out[f"tok{i}"] = np.array(toks); out[f"lg{i}"] = lg
    np.savez(tmp, how=how, seconds=time.time() - t0, **out)
    print(f"reference ({how}): {args.prompts} prompts x {args.tokens} tokens in {time.time() - t0:.0f}s", flush=True)


def runtime_side(args, spec, tmp):
    import models, offload
    from rt_predictors import DumpPredictor
    ref = np.load(tmp) if os.path.exists(tmp) else None
    model, tok, info = models.load(spec["id"], args.device)
    rt = offload.Runtime(model, tok, info, args.device)
    L, E, k = rt.L, rt.E, rt.k
    cfgs = [("lru, every slot", dict(caps="max")), ("lru 12.5%, 3 chunks", dict(caps=max(k, L * E // 8), nchunks=3)), ("per-layer pools of k", dict(caps=[k] * L)),
            ("per-layer pools of 1", dict(caps=[1] * L)), ("arc per layer", dict(caps=[max(k, E // 4)] * L, policy="arc")), ("hobbit policy", dict(caps=max(k, L * E // 6), policy="hobbit")),
            ("no reorder, no early drop", dict(caps=max(k, L * E // 6), reorder=False, clear_stale=False)), ("gate prefetch p=3, 3 chunks", "gate")]
    from rt_predictors import GateInline
    rows = []; first = {}
    for name, kw in cfgs:
        need = sum(kw["caps"]) if isinstance(kw, dict) and isinstance(kw.get("caps"), list) else (kw["caps"] if isinstance(kw, dict) and isinstance(kw.get("caps"), int) else 0)
        if need > rt.max_slots:                             # e.g. Mixtral: 53 slots on this GPU, per-layer pools of k need 64
            print(f"  {name:28s} skipped: needs {need} slots, {rt.max_slots} fit", flush=True); continue
        if kw == "gate": rt.configure(caps=max(4 * k, min(rt.max_slots, L * E // 4)), nchunks=3, predictor=GateInline(rt, p=min(3, L - 1)))
        else: rt.configure(**kw)
        same_ref = True; same_cfg = True; maxdiff = 0.0; tok_ok = True
        for i, r in enumerate(PROMPTS[:args.prompts]):
            ids, _ = protocol.build(tok, r, spec["chat"])
            toks, lg = greedy(model, ids, args.tokens, args.device)
            if i in first: same_cfg &= (toks == first[i][0]) and np.array_equal(lg, first[i][1])
            else: first[i] = (toks, lg)
            if ref is not None:
                tok_ok &= toks == ref[f"tok{i}"].tolist()
                same_ref &= np.array_equal(lg, ref[f"lg{i}"]); maxdiff = max(maxdiff, float(np.abs(lg - ref[f"lg{i}"]).max()))
        rows.append(dict(config=name, identical_to_first_config=bool(same_cfg), tokens_equal_reference=bool(tok_ok) if ref is not None else None,
                         logits_bit_identical_to_reference=bool(same_ref) if ref is not None else None, max_abs_logit_diff=maxdiff if ref is not None else None))
        print(f"  {name:28s} identical across configurations: {same_cfg}   vs reference: tokens {tok_ok if ref is not None else '-'}, logits bit-identical {same_ref if ref is not None else '-'}, max |diff| {maxdiff:.3g}", flush=True)
    rt.close()
    return rows, (str(ref["how"]) if ref is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="olmoe")
    ap.add_argument("--tokens", type=int, default=12)
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--phase", default="both", choices=["both", "reference"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=protocol.RESULTS)
    args = ap.parse_args()
    spec = protocol.MODELS[args.model]; short = spec["id"].split("/")[-1]
    tmp = os.path.join(ROOT, "traces", f"selfcheck_ref_{short}.npz")
    if args.phase == "reference":
        reference(args, spec, tmp); return
    if os.path.exists(tmp): os.remove(tmp)
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--model", args.model, "--tokens", str(args.tokens), "--prompts", str(args.prompts), "--phase", "reference", "--device", args.device],
                       capture_output=True, text=True, input="y\n")
    err = None
    if p.returncode != 0 or not os.path.exists(tmp):
        err = (p.stderr or "")[-1500:]
        print(f"reference failed for {short}:\n{err}")
    else:
        print(p.stdout.strip().splitlines()[-1])
    rows, how = runtime_side(args, spec, tmp)
    json.dump(dict(model=spec["id"], reference=how, reference_error=err, tokens=args.tokens, prompts=args.prompts, rows=rows),
              open(os.path.join(args.out, f"selfcheck_{short}.json"), "w"), indent=1)
    print(f"saved {args.out}/selfcheck_{short}.json")


if __name__ == "__main__":
    main()
