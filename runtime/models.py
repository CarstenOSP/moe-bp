"""Model loading for the offloading runtime.

Every supported model ends up in the same shape: a transformers model whose non-expert weights sit on the
GPU, and per MoE layer a pair of pinned host tensors holding the routed experts,
    gate_up [E, 2I, h]  (gate_proj rows first, then up_proj)      down [E, h, I].
The MoE block's `experts` module is replaced by runtime.offload.OffloadedExperts, which runs the same
arithmetic as transformers' "eager" expert loop but reads the weights from GPU slots.

Native transformers 5.x models (OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite, Mixtral) already store experts packed
this way. deepseek-moe-16b-chat only ships remote code written for transformers 4.36; it is rebuilt here as a
Llama decoder (same attention, norms and rotary embedding) with the released MoE arithmetic (router logits and
softmax in bfloat16, unsorted top-k, no renormalisation, shared experts added), and its weights are read
straight from the safetensors files.
"""
import json, os, glob, time
import torch
import torch.nn as nn
import torch.nn.functional as F

SHORT = lambda model_id: model_id.split("/")[-1]


class Moe16Router(nn.Module):
    def __init__(self, E, h, k):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(E, h)); self.top_k = k; self.h = h

    def forward(self, x):
        x = x.view(-1, self.h)
        logits = F.linear(x, self.weight)
        w, idx = torch.topk(logits.softmax(dim=-1), k=self.top_k, dim=-1, sorted=False)
        return logits, w, idx


class Moe16MLP(nn.Module):
    def __init__(self, h, inter):
        super().__init__()
        self.gate_proj = nn.Linear(h, inter, bias=False); self.up_proj = nn.Linear(h, inter, bias=False); self.down_proj = nn.Linear(inter, h, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Moe16Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = Moe16Router(cfg["n_routed_experts"], cfg["hidden_size"], cfg["num_experts_per_tok"])
        self.experts = None                          # set by the runtime (OffloadedExperts)
        self.shared_experts = Moe16MLP(cfg["hidden_size"], cfg["moe_intermediate_size"] * cfg["n_shared_experts"])

    def forward(self, x):
        shape = x.shape
        _, w, idx = self.gate(x)
        y = self.experts(x.view(-1, shape[-1]), idx, w).view(*shape)
        return y + self.shared_experts(x)


def _snapshot(model_id):
    from huggingface_hub import snapshot_download
    return snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model", "*.txt"])


def _load_moe16(model_id):
    """deepseek-moe-16b-chat -> (model on CPU without routed experts, host store)."""
    from transformers import LlamaConfig, LlamaForCausalLM
    from safetensors import safe_open
    snap = _snapshot(model_id)
    cfg = json.load(open(os.path.join(snap, "config.json")))
    h, I, E, nl = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["n_routed_experts"], cfg["num_hidden_layers"]
    lc = LlamaConfig(vocab_size=cfg["vocab_size"], hidden_size=h, intermediate_size=cfg["intermediate_size"], num_hidden_layers=nl,
                     num_attention_heads=cfg["num_attention_heads"], num_key_value_heads=cfg["num_key_value_heads"], hidden_act="silu",
                     max_position_embeddings=cfg["max_position_embeddings"], rms_norm_eps=cfg["rms_norm_eps"], rope_theta=cfg["rope_theta"],
                     attention_bias=False, bos_token_id=cfg["bos_token_id"], eos_token_id=cfg["eos_token_id"], tie_word_embeddings=False,
                     num_experts=E, num_experts_per_tok=cfg["num_experts_per_tok"])
    lc.num_hidden_layers = 1
    model = LlamaForCausalLM(lc).to(torch.bfloat16)                     # one dense layer (layer 0 is dense in the release too)
    layer_cls = type(model.model.layers[0])
    first = cfg["first_k_dense_replace"]
    for i in range(1, nl):
        layer = layer_cls(lc, i).to(torch.bfloat16)
        if i >= first: layer.mlp = Moe16Block(cfg).to(torch.bfloat16)
        model.model.layers.append(layer)
    model.config.num_hidden_layers = nl
    wm = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
    host = {i: (torch.empty(E, 2 * I, h, dtype=torch.bfloat16, pin_memory=True), torch.empty(E, h, I, dtype=torch.bfloat16, pin_memory=True)) for i in range(first, nl)}
    sd = {}
    by_file = {}
    for key, fn in wm.items(): by_file.setdefault(fn, []).append(key)
    for fn, keys in by_file.items():
        with safe_open(os.path.join(snap, fn), framework="pt") as f:
            for key in keys:
                t = f.get_tensor(key)
                if ".mlp.experts." in key:
                    p = key.split("."); li, e, which = int(p[2]), int(p[5]), p[6]
                    gu, dn = host[li]
                    if which == "gate_proj": gu[e, :I].copy_(t)
                    elif which == "up_proj": gu[e, I:].copy_(t)
                    else: dn[e].copy_(t)
                else:
                    sd[key] = t
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected and not missing, (missing[:5], unexpected[:5])
    return model.eval(), host


def find_blocks(model):
    """[(layer index, MoE block)] in layer order: modules with a `gate` and an `experts` attribute."""
    out = []
    for name, m in model.named_modules():
        if hasattr(m, "gate") and hasattr(m, "experts") and isinstance(getattr(m, "gate"), nn.Module):
            out.append((int(next(p for p in name.split(".") if p.isdigit())), name, m))
    return sorted(out, key=lambda t: t[0])


def load(model_id, device="cuda:0", resident=False):
    """Returns (model, tokenizer, info). info: blocks [(layer idx, name, block)], host [(gate_up, down) pinned],
    E, k, I, h, expert_bytes. With resident=True (reference runs; the model has to fit on the GPU) the experts
    stay inside the model as loaded and no host store is built (not available for deepseek-moe-16b-chat)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    t0 = time.time()
    if SHORT(model_id).startswith("deepseek-moe-16b"):
        assert not resident
        model, hostd = _load_moe16(model_id)
        blocks = find_blocks(model)
        host = [hostd[li] for li, _, _ in blocks]
        act = F.silu
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, experts_implementation="eager").eval()
        blocks = find_blocks(model)
        if resident:
            model.to(device)
            ex = blocks[0][2].experts
            return model, tok, dict(blocks=blocks, host=None, E=ex.gate_up_proj.shape[0], k=blocks[0][2].gate.top_k, load_s=time.time() - t0)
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
                expert_bytes=(gu[0].numel() + dn[0].numel()) * 2, load_s=time.time() - t0)
    return model, tok, info
