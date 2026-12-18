"""Model loading for the runtime.

A model is loaded as a transformers model whose non-expert weights sit on the GPU, and per MoE layer a pair of
pinned host tensors holding the experts,
    gate_up [E, 2I, h]  (gate_proj rows first, then up_proj)      down [E, h, I].
The MoE block's `experts` module is replaced by runtime.offload.OffloadedExperts, which runs the same
arithmetic as transformers' "eager" expert loop but reads the weights from GPU slots.

The models of the paper (OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite) store their experts packed this way in transformers 5.
"""
import torch
import torch.nn as nn


def find_blocks(model):
    """[(layer index, MoE block)] in layer order: modules with a `gate` and an `experts` attribute."""
    out = []
    for name, m in model.named_modules():
        if hasattr(m, "gate") and hasattr(m, "experts") and isinstance(getattr(m, "gate"), nn.Module):
            out.append((int(next(p for p in name.split(".") if p.isdigit())), name, m))
    return sorted(out, key=lambda t: t[0])


def load(model_id, device="cuda:0"):
    """Returns (model, tokenizer, info). info: blocks [(layer idx, name, block)], host [(gate_up, down) pinned],
    E, k, I, h, act, expert_bytes."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, experts_implementation="eager").eval()
    blocks = find_blocks(model)
    host = []
    act = blocks[0][2].experts.act_fn
    for li, name, b in blocks:
        ex = b.experts
        gu = torch.empty(ex.gate_up_proj.shape, dtype=torch.bfloat16, pin_memory=True); gu.copy_(ex.gate_up_proj.data)
        dn = torch.empty(ex.down_proj.shape, dtype=torch.bfloat16, pin_memory=True); dn.copy_(ex.down_proj.data)
        host.append((gu, dn))
        b.experts = None; del ex
    gu, dn = host[0]
    E, I2, h = gu.shape
    model.to(device)
    info = dict(blocks=blocks, host=host, E=E, k=int(blocks[0][2].gate.top_k), I=I2 // 2, h=h, act=act,
                expert_bytes=(gu[0].numel() + dn[0].numel()) * 2)
    return model, tok, info
