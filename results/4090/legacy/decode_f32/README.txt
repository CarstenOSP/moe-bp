Runs, traces (traces/legacy_decode_f32/) and derived results for DeepSeek-V2-Lite, DeepSeek-V2-Lite-Chat and
Mixtral-8x7B collected 1-2 December 2026 with the runtime's old decode arithmetic: the routing weight was a 0-dim
float32 tensor, so PyTorch rounded it to bfloat16 before multiplying, where transformers multiplies in float32.
Decode logits differed from the unmodified model at rounding level (selfcheck logs here). Fixed in
runtime/offload.py on 3 December; everything for these three models was recollected. Not used in the document
except to quantify the effect of the bug.
