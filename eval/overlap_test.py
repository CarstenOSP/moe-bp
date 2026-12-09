"""Does copying on a second CUDA stream overlap with compute? (plan.md risk "Overlap in PyTorch")

OLMoE with a small cache and perfect prefetching keeps the link busy while the model computes. For each way the
copy thread can wait for a chunk (blocking stream.synchronize, or polling a CUDA event) and each Python thread
switch interval, the script reports compute time per token (stalls excluded), the link rate and the decode time.
  python eval/overlap_test.py -> <results>/overlap_test.json
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
for d_ in ("runtime", "eval", "analysis", "predictors"): sys.path.insert(0, os.path.join(ROOT, d_))
import models, offload, protocol  # noqa: E402
from rt_predictors import DumpPredictor  # noqa: E402
from run import trace_rows  # noqa: E402
from profile_compute import layer_times  # noqa: E402

m = sys.argv[1] if len(sys.argv) > 1 else "olmoe"
spec = protocol.MODELS[m]; short = spec["id"].split("/")[-1]
set_name = "dev-gsm8k" if spec["role"] == "dev" else "hobbit"
z = np.load(os.path.join(ROOT, "traces", f"{short}__{set_name}.npz")); meta = json.loads(str(z["meta"])); seqs = meta["seqs"]
model, tok, info = models.load(spec["id"])
rt = offload.Runtime(model, tok, info)
L, E, k = rt.L, rt.E, rt.k
rows = trace_rows(z); tk = z["topk"].astype(np.int64)
pick = list(range(len(seqs)))[-5:]
ids = {i: torch.tensor([protocol.build(tok, seqs[i], spec["chat"])[0]]) for i in pick}
out = []


def run(label, caps, pred, wait, poll, switch):
    sys.setswitchinterval(switch); rt.copy_wait = wait; rt.copy_poll_s = poll
    rt.configure(caps=caps, predictor=pred, nchunks=3)
    rt.generate(ids[pick[0]], 8, seq_index=pick[0])
    rt.prof = []
    res = [rt.generate(ids[i], min(48, seqs[i]["n_decode"] + 1), seq_index=i) for i in pick]
    lt = [t for t in layer_times(rt.prof, L) if t["N"] == 1 and not np.isnan(t["pre"][0])]; rt.prof = None
    nd = sum(r["n_decode"] for r in res)
    row = dict(label=label, wait=wait, poll_us=poll * 1e6, switch_ms=switch * 1e3, tpot_ms=sum(r["decode_s"] for r in res) / nd * 1e3, stall_ms=sum(r["stall_decode"] for r in res) / nd * 1e3,
               pre_ms=float(np.mean(np.stack([t["pre"] for t in lt]), 0).sum()), ex_ms=float(np.mean(np.stack([t["ex"] for t in lt]), 0).sum()),
               link_gb_s=rt.copy_bytes / max(rt.copy_s, 1e-9) / 1e9, transfers_per_token=rt.eng.stats()["transfers"] / nd)
    out.append(row)
    print(f"{label:34s} wait={wait:5s} poll={poll * 1e6:4.0f}us switch={switch * 1e3:4.1f}ms: TPOT {row['tpot_ms']:7.2f}  stall {row['stall_ms']:6.2f}  attention+router {row['pre_ms']:6.2f}  experts {row['ex_ms']:6.2f}  "
          f"link {row['link_gb_s']:5.2f} GB/s  transfers/token {row['transfers_per_token']:.1f}", flush=True)


perfect = lambda: DumpPredictor(None, None, [1, min(4, L - 1)], k, rows, L, E, k, tk=tk)
small = max(4 * k, L * E // 8)
run("idle link (every slot, no prefetch)", "max", None, "sync", 2e-5, 0.005)
for wait, poll in (("sync", 2e-5), ("poll", 2e-5), ("poll", 1e-4)):
    for switch in (0.005, 0.0002):
        run("busy link (1/8 cache, perfect)", small, perfect(), wait, poll, switch)
        run("on demand (1/8 cache, no prefetch)", small, None, wait, poll, switch)
json.dump(dict(model=spec["id"], rows=out), open(os.path.join(protocol.RESULTS, f"overlap_test_{short}.json"), "w"), indent=1)
rt.close()
