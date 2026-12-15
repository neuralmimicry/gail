#!/usr/bin/env python3
"""
QLoRA supervised fine-tuning runner for Gail trainer snapshots.

Input dataset format:
  JSONL where each row includes a `messages` array with ChatML-like
  `{"role": "...", "content": "..."}` entries.

Outputs:
  - <output>/adapter/         (LoRA adapter weights/tokenizer)
  - <output>/Modelfile        (Ollama model definition that attaches the adapter)
  - <output>/training_report.json
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Sequence


def _missing_dependency_error(name: str, install_hint: str) -> RuntimeError:
    return RuntimeError(
        f"Missing Python dependency '{name}'. Install with: {install_hint}"
    )


try:
    import torch
except Exception as exc:  # pragma: no cover
    raise _missing_dependency_error("torch", "pip install torch") from exc

try:
    from datasets import Dataset
except Exception as exc:  # pragma: no cover
    raise _missing_dependency_error("datasets", "pip install datasets") from exc

try:
    from peft import LoraConfig, PeftModel
except Exception as exc:  # pragma: no cover
    raise _missing_dependency_error("peft", "pip install peft") from exc

try:
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
        TrainingArguments,
    )
except Exception as exc:  # pragma: no cover
    raise _missing_dependency_error(
        "transformers", "pip install transformers bitsandbytes accelerate"
    ) from exc

try:
    from trl import SFTTrainer
    try:
        from trl import SFTConfig
    except ImportError:  # Older TRL releases use TrainingArguments directly.
        SFTConfig = None
except Exception as exc:  # pragma: no cover
    raise _missing_dependency_error("trl", "pip install trl") from exc


SUPPORTED_ALGORITHMS = {"qlora_sft", "lora_sft"}

# LoRA targets for Qwen4 MoE checkpoints: full-attention projections, the
# gated-delta-net output projection and the shared expert. This must equal
# QWEN4_MOE_LORA_TARGET_REGEX in src/trainer_base_models.rs (a Rust test
# checks it). Excluded: linear_attn.in_proj_* (llama.cpp merges them in the
# base GGUF, so their adapter tensors cannot load), the fused routed experts
# (nn.Parameter, not nn.Linear), router, hyper-connections, PLE table, QSA
# indexer, embeddings, lm_head, vision tower and MTP head.
QWEN4_MOE_LORA_TARGET_REGEX = r"(?:model\.)?(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.out_proj|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))"


@dataclass(frozen=True)
class BaseModelFamily:
    """How to load and adapt one checkpoint family (see docs/trainer-base-models.md)."""

    key: str
    model_types: tuple
    # None keeps leaf-name inference (infer_lora_targets) for dense models.
    lora_target_regex: str | None
    tokenizer_subfolder: str
    trust_remote_code: bool
    min_transformers: str
    # Heavy bases need --allow-heavy-base-model (or the environment switch).
    heavy: bool


DEFAULT_BASE_MODEL_FAMILY = BaseModelFamily(
    key="default",
    model_types=(),
    lora_target_regex=None,
    tokenizer_subfolder="",
    trust_remote_code=True,
    min_transformers="",
    heavy=False,
)

QWEN4_MOE_FAMILY = BaseModelFamily(
    key="qwen4-moe",
    model_types=("qwen4_moe", "qwen4_moe_text"),
    lora_target_regex=QWEN4_MOE_LORA_TARGET_REGEX,
    # The root tokenizer is a tiktoken class that runs repository code; the
    # tokenizer-compat/ folder has the same vocabulary as a standard
    # tokenizer.json and the Jinja chat template that llama.cpp serves with.
    tokenizer_subfolder="tokenizer-compat",
    trust_remote_code=False,
    min_transformers="5.26.0",
    heavy=True,
)

BASE_MODEL_FAMILIES = (QWEN4_MOE_FAMILY,)


def read_base_model_config(base_model: str, filename: str = "config.json") -> dict:
    """Read a JSON file of a local snapshot or Hugging Face repository.

    Only the small JSON file is fetched; no model code is imported, so this
    works before Transformers is known to support the checkpoint.
    """
    path = Path(base_model).expanduser()
    if path.is_dir():
        candidate = path / filename
    else:
        try:
            from huggingface_hub import hf_hub_download

            candidate = Path(hf_hub_download(base_model, filename))
        except Exception:
            return {}
    try:
        value = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def resolve_base_model_family(model_type: str, ollama_base_model: str = "") -> BaseModelFamily:
    """Select the family from the checkpoint type, else from the serving tag."""
    for family in BASE_MODEL_FAMILIES:
        if model_type in family.model_types:
            return family
    tag = ollama_base_model.strip().lower()
    if not model_type and tag.startswith("qwen4") and not tag[5:6].isdigit():
        return QWEN4_MOE_FAMILY
    return DEFAULT_BASE_MODEL_FAMILY


def version_tuple(version: str) -> tuple:
    numbers = []
    for part in version.split("."):
        match = re.match(r"\d+", part)
        if match is None:
            break
        numbers.append(int(match.group()))
    return tuple(numbers)


def check_family_runtime(family: BaseModelFamily, transformers_version: str, allow_heavy: bool) -> None:
    """Fail before any download or model load when the family cannot run here."""
    if family.heavy and not allow_heavy:
        raise RuntimeError(
            f"{family.key} is a heavy base model; LoRA training it needs far more "
            "memory than the 4B default. Pass --allow-heavy-base-model (or set "
            "GAIL_TRAIN_ALLOW_HEAVY_BASE_MODELS=1) only on hardware sized for it"
        )
    if family.min_transformers and version_tuple(transformers_version) < version_tuple(
        family.min_transformers
    ):
        raise RuntimeError(
            f"{family.key} needs transformers>={family.min_transformers}; "
            f"installed {transformers_version}"
        )


def tokenizer_load_kwargs(family: BaseModelFamily) -> dict:
    kwargs = {"trust_remote_code": family.trust_remote_code}
    if family.tokenizer_subfolder:
        kwargs["subfolder"] = family.tokenizer_subfolder
    return kwargs


def checkpoint_size_bytes(base_model: str) -> int:
    """Stored checkpoint size from the Safetensors index, 0 when unknown."""
    index = read_base_model_config(base_model, "model.safetensors.index.json")
    metadata = index.get("metadata") if isinstance(index, dict) else None
    try:
        return int((metadata or {}).get("total_size") or 0)
    except (TypeError, ValueError):
        return 0


def host_memory_limit_bytes() -> int:
    """The tighter of the cgroup limit (Slurm, Kubernetes) and physical RAM."""
    limits = []
    for path in (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")):
        try:
            raw = path.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if raw.isdigit():
            limits.append(int(raw))
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError, IndexError):
        pass
    return min(limits) if limits else 0


def check_weights_fit(family: BaseModelFamily, checkpoint_bytes: int, device: str, memory_bytes: int) -> None:
    """Refuse a heavy base whose weights alone exceed the memory available.

    CPU ranks load in float32 (twice the bf16 checkpoint). On CUDA,
    bitsandbytes quantises only nn.Linear modules, so fused MoE experts and
    embedding tables stay in bf16; the checkpoint size is a lower bound.
    """
    if not family.heavy or checkpoint_bytes <= 0 or memory_bytes <= 0:
        return
    required = checkpoint_bytes * (2 if device == "cpu" else 1)
    if required > memory_bytes:
        raise RuntimeError(
            f"{family.key} weights need at least {required / 2**30:.1f} GiB on {device} "
            f"but only {memory_bytes / 2**30:.1f} GiB is available"
        )


def lora_target_modules(model, family: BaseModelFamily):
    """LoRA targets for PEFT: a leaf-name list, or a family regex."""
    if family.lora_target_regex is None:
        return infer_lora_targets(model)
    pattern = re.compile(family.lora_target_regex)
    matched = [name for name, _ in model.named_modules() if pattern.fullmatch(name)]
    if not matched:
        raise RuntimeError(
            f"{family.key} LoRA target expression matched no modules; the checkpoint layout changed"
        )
    return family.lora_target_regex


@dataclass
class TrainingConfig:
    dataset: str
    output: str
    base_model: str
    algorithm: str
    epochs: float
    batch_size: int
    gradient_accumulation_steps: int
    learning_rate: float
    warmup_ratio: float
    max_seq_len: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    system_prompt: str
    report_to: str
    ollama_base_model: str
    save_steps: int
    save_total_limit: int
    resume_adapter: str
    allow_heavy_base_model: bool = False


def slurm_context() -> tuple[int, int, str]:
    """Return the rank context when launched by the Gail Slurm dispatcher."""
    rank = int(os.getenv("SLURM_PROCID", "0"))
    world_size = int(os.getenv("SLURM_NTASKS", "1"))
    job_id = os.getenv("SLURM_JOB_ID", "local")
    if rank < 0 or world_size < 1 or rank >= world_size:
        raise RuntimeError(
            f"invalid Slurm rank context: rank={rank}, world_size={world_size}"
        )
    return rank, world_size, job_id


def distributed_rank_output(output_root: Path, rank: int, world_size: int) -> Path:
    """Use snapshot-stable paths so a new Slurm allocation can resume."""
    if world_size == 1:
        return output_root
    return output_root / ".distributed" / f"rank-{rank:05d}"


def latest_valid_checkpoint(checkpoint_root: Path) -> Path | None:
    candidates = []
    for path in checkpoint_root.glob("checkpoint-*"):
        if not path.is_dir() or not (path / "trainer_state.json").is_file():
            continue
        if not (path / "optimizer.pt").is_file() or not (path / "scheduler.pt").is_file():
            continue
        if not (
            (path / "adapter_model.safetensors").is_file()
            or (path / "adapter_model.bin").is_file()
        ):
            continue
        try:
            step = int(path.name.removeprefix("checkpoint-"))
        except ValueError:
            continue
        candidates.append((step, path))
    return max(candidates, default=(0, None), key=lambda item: item[0])[1]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def base_model_source_provenance() -> dict[str, str] | None:
    """Return immutable upstream model identity supplied by the Slurm wrapper."""
    model_id = os.getenv("GAIL_TRAIN_BASE_MODEL_ID", "").strip()
    revision = os.getenv("GAIL_TRAIN_BASE_MODEL_REVISION", "").strip()
    if not model_id and not revision:
        return None
    if not model_id or not revision:
        raise RuntimeError("base-model provenance requires both an ID and revision")
    return {"provider": "huggingface", "model_id": model_id, "revision": revision}


TOKENIZER_PROBE_TEXT = "Gail tokenizer probe: BTC/USDT 123."


def resolve_tokenizer_metadata(tokenizer) -> dict:
    """Resolve and verify tokenizer IDs before model loading/training."""
    ids = {}
    for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
        value = getattr(tokenizer, name, None)
        ids[name] = int(value) if value is not None else None
    encoded = tokenizer(TOKENIZER_PROBE_TEXT, add_special_tokens=True)
    input_ids = encoded.get("input_ids") if hasattr(encoded, "get") else None
    if not input_ids:
        raise RuntimeError("tokenizer startup probe produced no input IDs")
    decoded = tokenizer.decode(input_ids, skip_special_tokens=False)
    if not str(decoded).strip() or TOKENIZER_PROBE_TEXT.split()[0] not in str(decoded):
        raise RuntimeError(
            "tokenizer startup probe failed round-trip: "
            f"decoded={decoded!r}"
        )
    return {
        "pad_token_id": ids["pad_token_id"],
        "bos_token_id": ids["bos_token_id"],
        "eos_token_id": ids["eos_token_id"],
        "probe": {
            "text": TOKENIZER_PROBE_TEXT,
            "token_count": len(input_ids),
            "decoded": str(decoded),
            "round_trip_ok": True,
        },
    }


def align_model_special_tokens(model, metadata: dict) -> None:
    """Make model and generation configs use the persisted tokenizer IDs."""
    for config in (getattr(model, "config", None), getattr(model, "generation_config", None)):
        if config is None:
            continue
        for name in ("pad_token_id", "bos_token_id", "eos_token_id"):
            value = metadata.get(name)
            if value is not None:
                setattr(config, name, int(value))


class TrainingProgressCallback(TrainerCallback):
    """Publish a scrape-friendly progress snapshot while a task is running."""

    def __init__(self, path: Path, snapshot_id: str, started_ts: float, rank: int, world_size: int, job_id: str):
        self.path = path
        self.snapshot_id = snapshot_id
        self.started_ts = started_ts
        self.rank = rank
        self.world_size = world_size
        self.job_id = job_id

    def _write(self, state, status: str = "running") -> None:
        now = time.time()
        completed = max(0, int(getattr(state, "global_step", 0)))
        total = max(completed, int(getattr(state, "max_steps", 0)))
        elapsed = max(0.0, now - self.started_ts)
        ratio = min(1.0, completed / total) if total else 0.0
        eta = (elapsed / completed * (total - completed)) if completed and total else 0.0
        payload = {
            "snapshot_id": self.snapshot_id,
            "status": status,
            "backend": "slurm" if self.world_size > 1 else "local",
            "slurm_job_id": self.job_id,
            "rank": self.rank,
            "world_size": self.world_size,
            "completed_steps": completed,
            "total_steps": total,
            "progress_ratio": ratio,
            "progress_per_hour": completed / elapsed * 3600.0 if elapsed else 0.0,
            "eta_seconds": max(0.0, eta),
            "elapsed_seconds": elapsed,
            "started_ts": self.started_ts,
            "updated_ts": now,
        }
        temporary = self.path.with_suffix(f".tmp-{os.getpid()}")
        write_json(temporary, payload)
        temporary.replace(self.path)

    def on_train_begin(self, args, state, control, **kwargs):
        self._write(state)

    def on_log(self, args, state, control, **kwargs):
        self._write(state)

    def on_train_end(self, args, state, control, **kwargs):
        self._write(state, "completed")


def aggregate_distributed_snapshot(
    cfg: TrainingConfig,
    output_root: Path,
    rank_root: Path,
    rank: int,
    world_size: int,
    job_id: str,
    sample_counts: list[int],
) -> None:
    """Federated-average PEFT adapters after every Slurm rank completes.

    Each rank trains only its deterministic slice of the snapshot.  Rank zero
    then combines the genuine PEFT tensors by sample count, preserving the
    adapter names required by the llama.cpp converter.
    """
    timeout = max(60, int(os.getenv("GAIL_TRAIN_DISTRIBUTED_TIMEOUT_SECONDS", "82800")))
    deadline = time.monotonic() + timeout
    rank_roots = [
        output_root / ".distributed" / f"rank-{index:05d}"
        for index in range(world_size)
    ]
    while True:
        missing = [root for root in rank_roots if not (root / "_SUCCESS").is_file()]
        if not missing:
            break
        if time.monotonic() >= deadline:
            raise TimeoutError(
                "timed out waiting for distributed PEFT ranks: "
                + ", ".join(str(root) for root in missing)
            )
        time.sleep(2)

    from safetensors.torch import load_file, save_file

    total_samples = sum(sample_counts)
    if total_samples <= 0:
        raise RuntimeError("distributed PEFT snapshot has no training samples")
    averaged = {}
    expected_names = None
    for index, root in enumerate(rank_roots):
        tensors = load_file(str(root / "adapter" / "adapter_model.safetensors"), device="cpu")
        names = set(tensors)
        if expected_names is None:
            expected_names = names
        elif names != expected_names:
            raise RuntimeError(f"rank {index} exported a different PEFT tensor set")
        weight = sample_counts[index] / total_samples
        for name, tensor in tensors.items():
            value = tensor.float() * weight
            averaged[name] = value if name not in averaged else averaged[name] + value

    adapter_dir = output_root / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(averaged, str(adapter_dir / "adapter_model.safetensors"))
    for filename in (
        "adapter_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer_metadata.json",
        "training_manifest.json",
    ):
        source = rank_roots[0] / "adapter" / filename
        if source.is_file():
            shutil.copy2(source, adapter_dir / filename)

    shutil.copy2(rank_roots[0] / "Modelfile", output_root / "Modelfile")
    reports = []
    for root in rank_roots:
        report_path = root / "training_report.json"
        reports.append(json.loads(report_path.read_text(encoding="utf-8")))
    evaluation_records = [report["evaluation"] for report in reports]
    baseline_records = [report["baseline"] for report in reports]
    evaluation_tokens = sum(int(record["tokens"]) for record in evaluation_records)
    baseline_tokens = sum(int(record["tokens"]) for record in baseline_records)
    if evaluation_tokens <= 0 or baseline_tokens <= 0:
        raise RuntimeError("distributed evaluation produced no scored tokens")
    candidate_loss = sum(
        float(record["loss"]) * int(record["tokens"])
        for record in evaluation_records
    ) / evaluation_tokens
    baseline_loss = sum(
        float(record["loss"]) * int(record["tokens"])
        for record in baseline_records
    ) / baseline_tokens
    rank_metrics = [report.get("metrics", {}) for report in reports]
    training_runtime_seconds = max(
        (float(metrics.get("runtime_seconds", 0.0)) for metrics in rank_metrics),
        default=0.0,
    )
    total_training_tokens = sum(
        int(metrics.get("total_tokens", 0)) for metrics in rank_metrics
    )
    total_non_padding_tokens = sum(
        int(metrics.get("non_padding_tokens", 0)) for metrics in rank_metrics
    )
    total_optimizer_steps = max(
        (int(metrics.get("total_optimizer_steps", 0)) for metrics in rank_metrics),
        default=0,
    )
    slurm_nodelist = os.getenv("SLURM_JOB_NODELIST")
    report = {
        "algorithm": cfg.algorithm,
        "base_model": cfg.base_model,
        "base_model_source": base_model_source_provenance(),
        "ollama_base_model": cfg.ollama_base_model,
        "backend": "slurm_distributed_peft",
        "distributed": {
            "world_size": world_size,
            "slurm_job_id": job_id,
            "strategy": "deterministic_sharded_federated_average",
            "sample_weights": sample_counts,
            "total_samples": total_samples,
            "total_tokens": total_training_tokens,
            "non_padding_tokens": total_non_padding_tokens,
            "slurm_nodelist": slurm_nodelist,
        },
        "metrics": {
            "samples": total_samples,
            "total_tokens": total_training_tokens,
            "non_padding_tokens": total_non_padding_tokens,
            "total_optimizer_steps": total_optimizer_steps,
            "runtime_seconds": training_runtime_seconds,
            "aggregate_tokens_per_second": (
                total_training_tokens / training_runtime_seconds
                if training_runtime_seconds > 0
                else 0.0
            ),
            "non_padding_tokens_per_second": (
                total_non_padding_tokens / training_runtime_seconds
                if training_runtime_seconds > 0
                else 0.0
            ),
        },
        "training_runtime_seconds": training_runtime_seconds,
        "slurm_nodelist": slurm_nodelist,
        "rank_reports": reports,
        "adapter_dir": str(adapter_dir.resolve()),
        "evaluation": {
            "metric": "loss",
            "loss": candidate_loss,
            "perplexity": math.exp(min(candidate_loss, 20.0)),
            "samples": sum(int(record["samples"]) for record in evaluation_records),
            "tokens": evaluation_tokens,
            "method": "held_out_causal_lm_nll",
        },
        "baseline": {
            "metric": "loss",
            "loss": baseline_loss,
            "perplexity": math.exp(min(baseline_loss, 20.0)),
            "samples": sum(int(record["samples"]) for record in baseline_records),
            "tokens": baseline_tokens,
            "method": "base_model_on_same_held_out_split",
        },
    }
    write_json(output_root / "training_report.json", report)
    (output_root / "_SUCCESS").write_text("complete\n", encoding="utf-8")


def parse_args(argv: Sequence[str]) -> TrainingConfig:
    parser = argparse.ArgumentParser(description="Train a Gail QLoRA adapter snapshot")
    parser.add_argument("--dataset", required=True, help="Input JSONL dataset path")
    parser.add_argument("--output", required=True, help="Snapshot output directory")
    parser.add_argument(
        "--base-model",
        default=os.getenv("GAIL_TRAIN_BASE_MODEL", "qwen2.5-coder:1.5b"),
        help="Base HF model ID used for training",
    )
    parser.add_argument(
        "--algorithm",
        default=os.getenv("GAIL_TRAIN_ALGORITHM", "qlora_sft"),
        choices=sorted(SUPPORTED_ALGORITHMS),
        help="Training algorithm",
    )
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--system-prompt",
        default=(
            "You are the Gail in-house continuously trained model. "
            "Use prior interaction learning when useful."
        ),
    )
    parser.add_argument("--report-to", default="none")
    parser.add_argument(
        "--ollama-base-model",
        default=os.getenv("GAIL_TRAIN_OLLAMA_BASE_MODEL", ""),
        help="Ollama model tag used in the generated Modelfile (the training base may be a HF ID)",
    )
    parser.add_argument(
        "--save-steps", type=int,
        default=int(os.getenv("GAIL_TRAIN_SAVE_STEPS", "100")),
        help="Periodic durable checkpoint interval in optimizer steps",
    )
    parser.add_argument(
        "--save-total-limit", type=int,
        default=int(os.getenv("GAIL_TRAIN_SAVE_TOTAL_LIMIT", "3")),
        help="Number of periodic checkpoints to retain per rank",
    )
    parser.add_argument(
        "--resume-adapter",
        default=os.getenv("GAIL_TRAIN_RESUME_ADAPTER", ""),
        help="Previously promoted PEFT adapter directory to continue training",
    )
    parser.add_argument(
        "--allow-heavy-base-model",
        action="store_true",
        default=os.getenv("GAIL_TRAIN_ALLOW_HEAVY_BASE_MODELS", "").strip().lower()
        in {"1", "true", "yes"},
        help="Permit heavy bases such as Qwen4-35B-A3B (see docs/trainer-base-models.md)",
    )
    args = parser.parse_args(argv)
    return TrainingConfig(
        dataset=args.dataset,
        output=args.output,
        base_model=args.base_model,
        algorithm=args.algorithm,
        epochs=args.epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        max_seq_len=args.max_seq_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        system_prompt=args.system_prompt,
        report_to=args.report_to,
        ollama_base_model=args.ollama_base_model,
        save_steps=max(1, args.save_steps),
        save_total_limit=max(1, args.save_total_limit),
        resume_adapter=args.resume_adapter.strip(),
        allow_heavy_base_model=args.allow_heavy_base_model,
    )


def _manual_chat_template(messages: Iterable[dict]) -> str:
    lines: List[str] = []
    for message in messages:
        role = str(message.get("role", "user")).strip().lower() or "user"
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"<|{role}|>\n{content}")
    return "\n".join(lines).strip()


def load_training_texts(dataset_path: Path, tokenizer) -> List[str]:
    texts: List[str] = []
    with dataset_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            messages = row.get("messages") or []
            if not isinstance(messages, list) or not messages:
                continue
            if hasattr(tokenizer, "apply_chat_template"):
                try:
                    rendered = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                except Exception:
                    rendered = _manual_chat_template(messages)
            else:
                rendered = _manual_chat_template(messages)
            rendered = str(rendered).strip()
            if rendered:
                texts.append(rendered)
    return texts


def evaluate_causal_lm_loss(model, tokenizer, texts: Sequence[str], max_seq_len: int) -> tuple[float, int]:
    """Measure token NLL on a deterministic held-out set.

    This deliberately evaluates the adapter and the same model with its
    adapter disabled.  Training loss is not a promotion-quality signal (and
    can be zero for a short/partially logged run), so promotion needs an
    independent, reproducible comparison on examples excluded from training.
    """
    if not texts:
        raise RuntimeError("held-out evaluation set is empty")
    parameter = next(model.parameters(), None)
    if parameter is None:
        raise RuntimeError("cannot evaluate a model without parameters")
    device = parameter.device
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    try:
        with torch.no_grad():
            for text in texts:
                encoded = tokenizer(
                    text,
                    truncation=True,
                    max_length=max_seq_len,
                    padding=True,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                labels = input_ids.clone()
                if attention_mask is not None:
                    labels = labels.masked_fill(attention_mask == 0, -100)
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                valid_tokens = int((labels != -100).sum().item())
                if valid_tokens <= 1 or output.loss is None:
                    continue
                # Transformers shifts causal labels internally. Exclude the
                # final unpaired label from the denominator for consistency.
                scored_tokens = valid_tokens - 1
                total_nll += float(output.loss.detach().cpu()) * scored_tokens
                total_tokens += scored_tokens
    finally:
        model.train(was_training)
    if total_tokens <= 0:
        raise RuntimeError("held-out evaluation produced no scored tokens")
    return total_nll / total_tokens, total_tokens


def held_out_split(texts: Sequence[str]) -> tuple[List[str], List[str]]:
    """Return stable train/evaluation partitions without using random state."""
    evaluation = [text for index, text in enumerate(texts) if index % 5 == 0]
    training = [text for index, text in enumerate(texts) if index % 5 != 0]
    if not evaluation or not training:
        raise RuntimeError("dataset is too small for a held-out evaluation split")
    return training, evaluation


def infer_lora_targets(model) -> List[str]:
    preferred = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    discovered = set()
    for name, _ in model.named_modules():
        leaf = name.split(".")[-1]
        if leaf in preferred:
            discovered.add(leaf)
    if discovered:
        return sorted(discovered)
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def train(cfg: TrainingConfig) -> None:
    rank, world_size, job_id = slurm_context()
    dataset_path = Path(cfg.dataset)
    output_root = Path(cfg.output)
    rank_root = distributed_rank_output(output_root, rank, world_size)
    rank_root.mkdir(parents=True, exist_ok=True)
    # A Slurm retry reuses the snapshot directory so valid checkpoints can be
    # resumed.  Completion markers and reports are attempt-scoped, however:
    # retaining them lets rank zero mistake an earlier attempt for a rank
    # which has completed the current attempt and aggregate mixed adapters.
    for stale_path in (
        rank_root / "_SUCCESS",
        rank_root / "training_report.json",
        rank_root / "progress.json",
    ):
        stale_path.unlink(missing_ok=True)
    if rank == 0:
        (output_root / "_SUCCESS").unlink(missing_ok=True)
        (output_root / "training_report.json").unlink(missing_ok=True)
    started_ts = time.time()
    progress_path = (output_root if rank == 0 else rank_root) / "progress.json"
    adapter_dir = output_root / "adapter"
    adapter_dir = rank_root / "adapter"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        # The qc0x arm64 hosts do not expose CPU BF16 instructions. Qwen
        # checkpoints default to BF16, which makes Torch repeatedly enter a
        # slow unsupported-BF16 fallback in every linear layer. Use the
        # native float32 BLAS path and honour the Slurm core allocation.
        torch.set_num_threads(max(1, int(os.getenv("GAIL_TRAIN_CPU_INTRAOP_THREADS", "1"))))
        torch.set_num_interop_threads(max(1, int(os.getenv("GAIL_TRAIN_CPU_INTEROP_THREADS", "1"))))
    quant_config = None
    if cfg.algorithm == "qlora_sft" and device == "cuda":
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16,
        )

    base_config = read_base_model_config(cfg.base_model)
    family = resolve_base_model_family(
        str(base_config.get("model_type") or ""), cfg.ollama_base_model
    )
    import transformers

    check_family_runtime(family, transformers.__version__, cfg.allow_heavy_base_model)
    check_weights_fit(
        family,
        checkpoint_size_bytes(cfg.base_model),
        device,
        host_memory_limit_bytes()
        + sum(
            torch.cuda.get_device_properties(index).total_memory
            for index in range(torch.cuda.device_count())
        )
        if device == "cuda"
        else host_memory_limit_bytes(),
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, **tokenizer_load_kwargs(family))
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer_metadata = resolve_tokenizer_metadata(tokenizer)

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        trust_remote_code=family.trust_remote_code,
        quantization_config=quant_config,
        device_map="auto" if device == "cuda" else None,
        dtype=torch.float32 if device == "cpu" else None,
    )
    align_model_special_tokens(model, tokenizer_metadata)
    if device != "cuda":
        model = model.to(device)

    resume_adapter = Path(cfg.resume_adapter) if cfg.resume_adapter else None
    if resume_adapter is not None:
        if not resume_adapter.is_dir():
            raise RuntimeError(f"promoted resume adapter does not exist: {resume_adapter}")
        model = PeftModel.from_pretrained(
            model,
            str(resume_adapter),
            is_trainable=True,
        )
    # CPU Slurm ranks train the full 4B base weights in float32. Keep the
    # model KV cache disabled and checkpoint activations so backward does not
    # exceed the 40 GiB per-node allocation. This trades compute for a bounded
    # memory footprint; serving keeps its normal generation cache.
    if device == "cpu":
        if getattr(model, "config", None) is not None:
            model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    all_texts = load_training_texts(dataset_path, tokenizer)
    texts, evaluation_texts = held_out_split(all_texts)
    if world_size > 1:
        texts = texts[rank::world_size]
        evaluation_texts = evaluation_texts[rank::world_size]
    if not texts:
        raise RuntimeError(f"rank {rank} has no training samples after deterministic sharding")
    if not evaluation_texts:
        raise RuntimeError(f"rank {rank} has no held-out evaluation samples")
    train_dataset = Dataset.from_dict({"text": texts})

    target_modules = lora_target_modules(model, family)
    peft_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    training_kwargs = dict(
        output_dir=str(rank_root / "checkpoints"),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        logging_steps=10,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to=cfg.report_to,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        dataloader_pin_memory=device == "cuda",
    )
    training_parameters = inspect.signature(TrainingArguments).parameters
    if "gradient_checkpointing" in training_parameters:
        training_kwargs["gradient_checkpointing"] = device == "cpu"
    if "warmup_ratio" in training_parameters:
        training_kwargs["warmup_ratio"] = cfg.warmup_ratio
    else:
        # Transformers 5 removed warmup_ratio. The tiny CPU smoke runs used
        # by Gail should not invent a step count, so retain the safe zero-step
        # default when only warmup_steps is available.
        training_kwargs["warmup_steps"] = 0

    trainer_parameters = inspect.signature(SFTTrainer).parameters
    if SFTConfig is not None and "max_length" in inspect.signature(SFTConfig).parameters:
        training_kwargs["dataset_text_field"] = "text"
        training_kwargs["max_length"] = cfg.max_seq_len
        training_args = SFTConfig(**training_kwargs)
    else:
        training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs = dict(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
    )
    if resume_adapter is None:
        trainer_kwargs["peft_config"] = peft_config
    if "processing_class" in trainer_parameters:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_parameters:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_parameters:
        trainer_kwargs["max_seq_length"] = cfg.max_seq_len
    trainer = SFTTrainer(**trainer_kwargs)
    trainer.add_callback(
        TrainingProgressCallback(progress_path, output_root.name, started_ts, rank, world_size, job_id)
    )
    checkpoint = latest_valid_checkpoint(rank_root / "checkpoints")
    training_started = time.monotonic()
    train_result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    training_runtime_seconds = float(
        train_result.metrics.get("train_runtime", time.monotonic() - training_started)
    )
    # Keep a deterministic token count in the report. The SFT trainer may
    # pack examples internally, so this is the truncated, non-padded token
    # workload represented by the rank's input shard.
    encoded_training_texts = tokenizer(
        texts,
        truncation=True,
        max_length=cfg.max_seq_len,
        padding=False,
        add_special_tokens=True,
    )
    training_tokens = sum(len(ids) for ids in encoded_training_texts["input_ids"])
    optimizer_steps = int(getattr(trainer.state, "global_step", 0))

    candidate_loss, candidate_tokens = evaluate_causal_lm_loss(
        trainer.model, tokenizer, evaluation_texts, cfg.max_seq_len
    )
    if isinstance(trainer.model, PeftModel):
        with trainer.model.disable_adapter():
            baseline_loss, baseline_tokens = evaluate_causal_lm_loss(
                trainer.model, tokenizer, evaluation_texts, cfg.max_seq_len
            )
    else:
        raise RuntimeError("cannot evaluate a non-PEFT model against its base model")

    trained_model = trainer.model
    if isinstance(trained_model, PeftModel):
        trained_model.save_pretrained(str(adapter_dir))
    else:
        # Keep behaviour explicit even if TRL internals change.
        raise RuntimeError("Expected a PEFT LoRA model but received a non-PEFT model")
    tokenizer.save_pretrained(str(adapter_dir))
    # Some tokenizer implementations omit auxiliary files when they are
    # loaded from a minimal local artifact. Keep the snapshot contract
    # explicit so promotion validation is deterministic.
    if not (adapter_dir / "tokenizer_config.json").is_file():
        write_json(adapter_dir / "tokenizer_config.json", tokenizer.init_kwargs)
    if not (adapter_dir / "special_tokens_map.json").is_file():
        write_json(
            adapter_dir / "special_tokens_map.json",
            {
                "pad_token": tokenizer.pad_token,
                "bos_token": tokenizer.bos_token,
                "eos_token": tokenizer.eos_token,
            },
        )
    write_json(
        adapter_dir / "tokenizer_metadata.json",
        tokenizer_metadata,
    )

    effective_backend = "cuda_qlora" if device == "cuda" and cfg.algorithm == "qlora_sft" else (
        "cuda_lora" if device == "cuda" else "cpu_lora"
    )
    cpu_fallback = device != "cuda" and cfg.algorithm == "qlora_sft"
    print(
        "GAIL_TRAINING_BACKEND "
        f"requested_algorithm={cfg.algorithm} effective_backend={effective_backend} "
        f"device={device} quantisation={'4bit_nf4' if quant_config is not None else 'none'} "
        f"pin_memory={device == 'cuda'} cpu_fallback={cpu_fallback}",
        file=sys.stderr,
    )

    modelfile = rank_root / "Modelfile"
    ollama_base_model = cfg.ollama_base_model.strip() or cfg.base_model
    # Modelfile paths are interpreted by Gail's promotion worker and must be
    # relative to the snapshot.  An absolute path is both unsafe and rejected
    # by the adapter manifest builder.
    modelfile.write_text(
        (
            f"FROM {ollama_base_model}\n"
            "ADAPTER ./adapter\n"
            "PARAMETER temperature 0.2\n"
            f"SYSTEM {cfg.system_prompt}\n"
        ),
        encoding="utf-8",
    )

    report = {
        "algorithm": cfg.algorithm,
        "base_model": cfg.base_model,
        "base_model_source": base_model_source_provenance(),
        "ollama_base_model": ollama_base_model,
        "device": device,
        "backend": effective_backend,
        "effective_algorithm": "qlora_sft" if effective_backend == "cuda_qlora" else "lora_sft",
        "quantisation_backend": "4bit_nf4" if quant_config is not None else "none",
        "pin_memory": device == "cuda",
        "cpu_fallback": cpu_fallback,
        "tokenizer_metadata": tokenizer_metadata,
        "samples": len(texts),
        "metrics": {
            "samples": len(texts),
            "total_tokens": training_tokens,
            "non_padding_tokens": training_tokens,
            "total_optimizer_steps": optimizer_steps,
            "runtime_seconds": training_runtime_seconds,
            "tokens_per_second": (
                training_tokens / training_runtime_seconds
                if training_runtime_seconds > 0
                else 0.0
            ),
            "non_padding_tokens_per_second": (
                training_tokens / training_runtime_seconds
                if training_runtime_seconds > 0
                else 0.0
            ),
        },
        "training_runtime_seconds": training_runtime_seconds,
        "target_modules": target_modules,
        "base_model_family": family.key,
        "training_loss": float(train_result.training_loss)
        if train_result.training_loss is not None
        else None,
        "evaluation": {
            "metric": "loss",
            "loss": candidate_loss,
            "perplexity": math.exp(min(candidate_loss, 20.0)),
            "samples": len(evaluation_texts),
            "tokens": candidate_tokens,
            "method": "held_out_causal_lm_nll",
        },
        "baseline": {
            "metric": "loss",
            "loss": baseline_loss,
            "perplexity": math.exp(min(baseline_loss, 20.0)),
            "samples": len(evaluation_texts),
            "tokens": baseline_tokens,
            "method": "base_model_on_same_held_out_split",
        },
        "adapter_dir": str(adapter_dir.resolve()),
        "modelfile": str(modelfile.resolve()),
        "resume_adapter": str(resume_adapter.resolve()) if resume_adapter else None,
        "cumulative_training": resume_adapter is not None,
    }
    write_json(
        adapter_dir / "training_manifest.json",
        {
            "format": "gail-lora-training-manifest",
            "algorithm_requested": cfg.algorithm,
            "algorithm_executed": report["effective_algorithm"],
            "backend": effective_backend,
            "device": device,
            "cpu_fallback": cpu_fallback,
            "quantisation_backend": report["quantisation_backend"],
            "pin_memory": report["pin_memory"],
            "base_model": cfg.base_model,
            "base_model_source": base_model_source_provenance(),
            "tokenizer": "tokenizer.json",
            "tokenizer_metadata": tokenizer_metadata,
            "tokenizer_files": [
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
            "adapter_model": "adapter_model.safetensors",
            "adapter_config": "adapter_config.json",
            "cumulative_training": resume_adapter is not None,
        },
    )
    report["slurm"] = {"rank": rank, "world_size": world_size, "job_id": job_id}
    write_json(rank_root / "training_report.json", report)
    if world_size == 1:
        (rank_root / "_SUCCESS").write_text("complete\n", encoding="utf-8")
        return
    (rank_root / "_SUCCESS").write_text("complete\n", encoding="utf-8")
    if rank == 0:
        sample_counts = []
        for index in range(world_size):
            peer_report = rank_root.parent / f"rank-{index:05d}" / "training_report.json"
            deadline = time.monotonic() + max(60, int(os.getenv("GAIL_TRAIN_DISTRIBUTED_TIMEOUT_SECONDS", "82800")))
            while not peer_report.is_file():
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"timed out waiting for rank report: {peer_report}")
                time.sleep(2)
            sample_counts.append(int(json.loads(peer_report.read_text(encoding="utf-8"))["samples"]))
        aggregate_distributed_snapshot(
            cfg, output_root, rank_root, rank, world_size, job_id, sample_counts
        )
    print(json.dumps(report))


def main(argv: Sequence[str]) -> int:
    cfg = parse_args(argv)
    if not Path(cfg.dataset).exists():
        print(f"Dataset not found: {cfg.dataset}", file=sys.stderr)
        return 2
    try:
        train(cfg)
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
