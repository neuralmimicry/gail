# Trainer base models

The Gail trainer fine-tunes a LoRA adapter on a base model and serves the
adapter on llama.cpp (or Ollama). The base is chosen with
`trainer.ollama_base_model`. The production default is `qwen3.5:4b`, and it
stays that way until someone changes that key.

## Family table

`src/trainer_base_models.rs` maps each serving tag to its Hugging Face (HF)
repository, its GGUF repository, how the trainer loads it, and whether the
adapter must be converted. The Python PEFT runner (`scripts/trainer/qlora_sft.py`)
reads the checkpoint's `model_type` and applies the same rules there, because
Slurm passes it a local snapshot directory rather than a tag. A Rust unit test
checks that the Qwen4 LoRA target expression is the same in both files.

| Family | Tags | HF repository | LoRA targets | Tokenizer | GGUF adapter | Heavy |
|---|---|---|---|---|---|---|
| qwen2.5 / qwen2.5-coder | `qwen2.5[-coder]:0.5b…7b` | `Qwen/Qwen2.5[-Coder]-*` | leaf names q/k/v/o/gate/up/down | repository root | no | no |
| qwen3.5 | `qwen3.5:0.8b`, `2b`, `4b` | `Qwen/Qwen3.5-*` | leaf names q/k/v/o/gate/up/down | repository root | **yes** | no |
| qwen4-moe | `qwen4:35b-a3b` | `Qwen/Qwen4-35B-A3B` (GGUF: `ggml-org/Qwen4-35B-A3B-GGUF`) | see below | `tokenizer-compat/`, no repository code | **yes** | **yes** |

Sizes that are not in the table still resolve to their family by name. For
example, `qwen4:9b` would be treated as Qwen4: it needs GGUF conversion and
counts as heavy until it is measured.

### Qwen4 LoRA targets

The target expression is
`(?:model\.)?(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.out_proj|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))`.
It covers:

- the q, k, v and o projections of the 10 full-attention layers;
- `out_proj` of the 30 gated-delta-net (linear-attention) layers;
- the shared expert of all 40 layers.

These modules are excluded, each for a stated reason:

| Excluded | Why |
|---|---|
| `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` | llama.cpp b13141 merges these into `attn_qkv_gate` and `ssm_beta_alpha` in the base GGUF, which is how `ggml-org/Qwen4-35B-A3B-GGUF` is built. An adapter tensor for them has no base tensor, so llama.cpp refuses to load it with "LoRA tensor 'blk.0.attn_qkv.weight' does not exist in base model" (reproduced, see Evidence). The same merge applies to Qwen3.5, whose leaf targets never included these projections. |
| routed experts (`mlp.experts.gate_up_proj`, `down_proj`) | In Transformers 5.27.0 these are fused 3-D `nn.Parameter`s, not `nn.Linear`. Neither bitsandbytes nor PEFT `target_modules` reaches them, and the pinned llama.cpp LoRA converter cannot export PEFT parameter adapters. llama.cpp can apply expert LoRAs at runtime (`build_lora_mm_id`), so this could be revisited if the exporter gains support. |
| router, shared-expert gate, hyper-connections, PLE n-gram table, QSA indexer, embeddings, `lm_head`, vision tower, MTP head | These are not projections that a LoRA should adapt. The PLE table holds 20.5 B parameters, and llama.cpp reads it lazily from disk. The MTP head lives in a separate GGUF. |

With rank 32, the Qwen4 adapter is about 22.6 M parameters, roughly 45 MB in
f16.

### Tokenizer and chat template

At the repository root, the Qwen4 tokenizer is a tiktoken class
(`tokenization_qwen4.py`). Loading it needs `trust_remote_code=True` and the
`tiktoken` package. `tokenizer-compat/` holds the same BPE vocabulary as a
standard `tokenizer.json`, together with `chat_template.jinja`. That is the
template llama.cpp embeds and serves with, so the trainer uses
`subfolder="tokenizer-compat"` with `trust_remote_code=False`.

The template does two things to training text:

- it adds a "Reasoning effort is set to high." system turn;
- it renders assistant turns with an empty `<think></think>` block.

Training and serving therefore format conversations the same way.

The tokenizer IDs are:

- `eos` = `<|im_end|>` (248046)
- `pad` = `<|endoftext|>` (248044)
- there is no `bos`.

## Switching the trainer to Qwen4

Several safeguards stop an accidental switch:

- **Heavy-base opt-in.** Training refuses a heavy base unless the opt-in is set:
  - in Gail, `trainer.allow_heavy_base_models: true`;
  - in the Python runner, `--allow-heavy-base-model` or
    `GAIL_TRAIN_ALLOW_HEAVY_BASE_MODELS=1` (set it in the Slurm job template).
- **Weights must fit.** The runner reads the checkpoint size from
  `model.safetensors.index.json`. If the weights alone exceed the memory
  available (the cgroup limit, physical RAM, and GPU memory on CUDA), it fails
  before loading anything.
- **Transformers version.** The runner refuses Transformers older than 5.26.0
  for Qwen4.
- **Same family everywhere.** Gail refuses a `GAIL_TRAIN_HF_BASE_MODEL`
  override from a different family. The GGUF wrapper refuses a
  `GAIL_GGUF_BASE_MODEL_ID`, or an adapter's recorded base, from a different
  family than the serving tag. This prevents the deployment default
  `Qwen/Qwen3.5-4B` from converting a Qwen4 adapter against the wrong
  architecture.
- **Default unchanged.** `trainer.ollama_base_model` stays at `qwen3.5:4b`.

**Warning:** in swarmhpc, `continuum_tenant_gail_trainer_ollama_base_model`
defaults to `continuum_shared_ollama_qwen_model`. If the model rotation moves
that shared variable to Qwen4, the trainer base moves with it, and every
training run then fails at the opt-in gate. Pin the trainer base explicitly to
`qwen3.5:4b` before rotating the shared model.

## Requirements by component

| Component | Qwen4 requirement | Status in this change |
|---|---|---|
| Transformers | 5.26.0 or newer: `qwen4_moe` landed in #51678 (2026-12-03) and was first released in v5.26.0 (2026-12-04). | Image pinned to `transformers==5.27.0`. The previous pin was a 2026-09-10 git commit that cannot read the config. |
| huggingface-hub | 2.4 or newer, required by Transformers 5.26 and later. | Pinned `>=2.4,<3`. |
| datasets | 5.1 or newer. datasets 4.x caps huggingface-hub below 2.0 and drags Transformers back to 5.24.1, which cannot read Qwen4. | Pinned `>=5.1,<6`. |
| PEFT | 0.22.0. It handles `nn.Linear` targets given as a regex; there is no model-specific table entry. | Unchanged (`>=0.13,<1` resolves to 0.22.0). |
| bitsandbytes | 0.50.2. In Transformers 5.27.0 it quantises only `nn.Linear`. | Unchanged. |
| llama.cpp converter | Release b13141 (`759d43c1`) has `conversion/qwen4exp.py`. | Converter pin moved from `df03399b` (2026-09-10) to b13141. The `dim()` patch now applies only when it is missing; b13141 already has it. |
| llama.cpp runtime | Release b13141 (swarmhpc #359). | Base plus adapter loads and changes output (see Evidence). |

The Slurm nodes install their own Python requirements. In swarmhpc,
`gail_slurm_python_requirements` pins `huggingface-hub>=0.25,<1`, and that
pin rules out every Transformers release that reads Qwen4. Raise it, together
with `transformers>=5.26` and `datasets>=5.1`, before any Qwen4 run.

## Memory: why a 35B-A3B LoRA is heavy

"A3B" means about 3 B parameters are active per token. That makes inference
and compute cheap. Training, however, has to hold every parameter in memory.
The sizes below come from the safetensors headers of `Qwen/Qwen4-35B-A3B` at
revision `c93e56b8`.

| Part | Parameters | bf16 size |
|---|---|---|
| Routed experts (256 × 40 layers) | 32.21 B | 60.00 GiB |
| PLE n-gram table and PLE layer | 20.50 B | 38.19 GiB |
| Linear-attention projections, convolutions and other | 0.76 B | 1.42 GiB |
| Embeddings and `lm_head` | 1.02 B | 1.90 GiB |
| Hyper-connections | 0.34 B | 0.64 GiB |
| LoRA-targeted modules (attention, `out_proj`, shared expert) | 0.65 B | 1.21 GiB |
| Vision tower and MTP head (not loaded for text training) | 1.31 B | 2.43 GiB |
| Router, QSA indexer and norms | 0.03 B | 0.06 GiB |
| **Total checkpoint** | **56.82 B** | **105.84 GiB** |

The weights the text model has to hold, before activations, are:

| Setup | Weights resident | Fits the estate? |
|---|---|---|
| bf16 LoRA | about 103 GiB | No. The largest GPU is the RTX 2000 Ada (16 GB) on n1sdp, and the sm00/sm01 RTX 3060s have 12 GB each. |
| 4-bit QLoRA (bitsandbytes, Transformers 5.27) | about 101 GiB, because only about 1.8 B `nn.Linear` parameters are quantised; the experts and the PLE table stay in bf16 | No. QLoRA saves only about 2 GiB on this model. |
| 4-bit experts with the PLE table kept on the CPU (needs a MoE-aware quantiser that the trainer does not have) | about 20 GiB GPU plus about 40 GiB host RAM | No. That exceeds 16 GB, and each host has a single GPU. |
| CPU float32 (current Slurm path; qc0x CPUs lack BF16) | about 207 GiB per rank | No. Ranks are capped at 40 GB, and data-parallel ranks each hold a full copy. |

For comparison, the 4B base trains in about 24 GiB per float32 CPU rank
today.

Qwen published no smaller Qwen4 model. On 2026-12-10 the Qwen organisation on
Hugging Face lists only `Qwen4-35B-A3B` and `Qwen4-35B-A3B-FP8`. Transformers
has a dense `qwen4` model type, but no Qwen checkpoint uses it.

## Evidence (2026-12-10)

All of the following ran on a laptop CPU with:

- llama.cpp b13141 built from `759d43c1`;
- Transformers 5.27.0, PEFT 0.22.0, PyTorch 2.11.0 (CPU);
- the real `Qwen/Qwen4-35B-A3B` config and tokenizer, at revision `c93e56b8`.

No full weights were downloaded.

1. **Config and tokenizer.**
   - The real config loads as `qwen4_moe` / `qwen4_moe_text`: 40 layers, 256
     experts with 8 active, hidden size 2048.
   - `tokenizer-compat` loads without repository code. The runner's tokenizer
     probe round-trips, the chat template renders, and the runner's dataset
     loader renders JSONL rows.
   - The heavy-base gate and the weights-fit check refuse the real checkpoint
     on 40 GiB of CPU and on 80 GiB of CUDA plus host memory.
2. **Tiny Qwen4 end to end.**
   - Built a 4-layer random `Qwen4MoeForCausalLM` from the real config with
     reduced dimensions. Its saved checkpoint uses the published layout: PLE
     shards and per-expert weights.
   - PEFT with the runner's target selection adapted exactly 19 modules: q, k,
     v and o in layer 3, `out_proj` in layers 0–2, and the shared expert in
     all 4 layers. Forward and backward passes ran.
   - `convert_hf_to_gguf.py --no-mtp` produced a base GGUF with merged
     `attn_qkv_gate` and `ssm_beta_alpha` tensors, the same layout as the
     ggml-org GGUF.
   - The Gail wrapper with the b13141 converter produced 38 adapter tensors.
   - `llama-completion` loaded the base with `--lora`, and greedy output
     changed. With `--lora-scaled …:0.0` the output was identical to the base,
     so the adapter is being applied.
3. **Negative control.** An adapter on `linear_attn.in_proj_qkv` converted
   without error, but llama.cpp refused it: "LoRA tensor
   'blk.0.attn_qkv.weight' does not exist in base model".
4. **Real-shaped adapter.**
   - A rank-4 adapter with real Qwen4 shapes, converted through the wrapper
     from the tag `qwen4:35b-a3b`, resolved `Qwen/Qwen4-35B-A3B` and used
     architecture `Qwen4MoeForConditionalGeneration`.
   - Every tensor's dimensions match the base tensors in the published
     `ggml-org/Qwen4-35B-A3B-GGUF` conversion log: `attn_q` {2048, 8192},
     `attn_k` and `attn_v` {2048, 512}, `attn_output` {4096, 2048},
     `ssm_out` {4096, 2048}, `ffn_{gate,up}_shexp` {2048, 512},
     `ffn_down_shexp` {512, 2048}.
   - Setting `GAIL_GGUF_BASE_MODEL_ID=Qwen/Qwen3.5-4B` with the Qwen4 tag was
     refused.
5. **Qwen3.5 regression.** A tiny Qwen3.5 model and adapter, using the
   default leaf targets (16 modules), converted with the b13141 converter
   under Transformers 5.27.0. llama.cpp loaded the adapter and it changed the
   output.
