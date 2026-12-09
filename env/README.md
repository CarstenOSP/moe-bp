# Environment

Python 3.12, PyTorch 2.14 or newer with CUDA, transformers 5.22. `requirements.txt` pins the versions the
reported results were produced with (torch 2.14.1 from the CUDA 13.0 wheel index). Any environment manager
works; with conda:

```bash
conda create -n moe-bp python=3.12
conda activate moe-bp
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130   # pick the CUDA tag your driver supports
pip install -r env/requirements.txt
```

`gcc` is needed once: `predictors/fast.py` compiles `predictors/fastpred.c` into `predictors/libfastpred.so`
on first use (`-march=native`, so the library is not copied between machines).

Optional but recommended:
```bash
export HF_HOME=/path/with/space      # Hugging Face model + dataset cache (13 GB for OLMoE, 90 GB for Mixtral)
hf auth login                        # only needed for gated models such as Mixtral
```

## MoE-Infinity (optional baseline)

`eval/run_moe_infinity.py` runs MoE-Infinity as shipped and needs its own environment, because its release
wheels pin older torch / transformers versions (here: MoE-Infinity 0.2.2 and moe-store 0.2.2, torch 2.11).
Create that environment as the MoE-Infinity README describes and point the job generator at its interpreter:

```bash
export MOE_INFINITY_PYTHON=/path/to/that/env/bin/python
python eval/make_jobs.py olmoe moe-infinity >> traces/jobs.txt
```

It converts each model into its own on-disk format under `traces/moe-infinity/` (87 GB for Mixtral).

## Notes
- transformers 5.x routers are custom modules returning (logits, weights, indices); 4.x used a plain
  `nn.Linear` gate. The runtime (`runtime/models.py`) targets 5.x.
- Python 3.14 is not supported: the `datasets` library fails there, and the transformers / huggingface_hub
  version pins conflict.
