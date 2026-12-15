"""Base-model family handling in the PEFT runner and the GGUF conversion wrapper.

The runner imports torch, datasets, peft, transformers and trl at module load;
these tests replace them with empty stand-ins so the family table, target
selection and conversion arguments can be checked without the ML stack.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch


TRAINER_DIR = Path(__file__).resolve().parents[1] / "trainer"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub_ml_stack() -> dict:
    class _Placeholder:
        def __init__(self, *args, **kwargs):
            pass

    stubs = {
        "torch": types.ModuleType("torch"),
        "datasets": types.ModuleType("datasets"),
        "peft": types.ModuleType("peft"),
        "transformers": types.ModuleType("transformers"),
        "trl": types.ModuleType("trl"),
    }
    stubs["datasets"].Dataset = _Placeholder
    stubs["peft"].LoraConfig = _Placeholder
    stubs["peft"].PeftModel = _Placeholder
    for name in (
        "AutoModelForCausalLM",
        "AutoTokenizer",
        "BitsAndBytesConfig",
        "TrainerCallback",
        "TrainingArguments",
    ):
        setattr(stubs["transformers"], name, _Placeholder)
    stubs["trl"].SFTTrainer = _Placeholder
    stubs["trl"].SFTConfig = _Placeholder
    return stubs


with patch.dict(sys.modules, _stub_ml_stack()):
    runner = _load("gail_qlora_sft_under_test", TRAINER_DIR / "qlora_sft.py")
converter = _load("gail_convert_lora_under_test", TRAINER_DIR / "convert_lora_to_gguf.py")


class _FakeModel:
    def __init__(self, names):
        self._names = names

    def named_modules(self):
        return [(name, object()) for name in self._names]


QWEN4_INCLUDED = (
    "model.layers.3.self_attn.q_proj",
    "model.layers.3.self_attn.k_proj",
    "model.layers.3.self_attn.v_proj",
    "model.layers.3.self_attn.o_proj",
    "model.layers.0.linear_attn.out_proj",
    "model.layers.39.mlp.shared_expert.gate_proj",
    "model.layers.39.mlp.shared_expert.up_proj",
    "model.layers.39.mlp.shared_expert.down_proj",
    "model.language_model.layers.7.self_attn.q_proj",
)

QWEN4_EXCLUDED = (
    # Merged into attn_qkv_gate / ssm_beta_alpha in the base GGUF.
    "model.layers.0.linear_attn.in_proj_qkv",
    "model.layers.0.linear_attn.in_proj_z",
    "model.layers.0.linear_attn.in_proj_a",
    "model.layers.0.linear_attn.in_proj_b",
    # Routed experts, router and shared-expert gate.
    "model.layers.0.mlp.experts",
    "model.layers.0.mlp.gate",
    "model.layers.0.mlp.shared_expert_gate",
    # Hyper-connections, PLE, QSA indexer.
    "model.layers.0.attn_hyper_connection.input_mix_weight_down",
    "model.layers.1.ple.key_proj",
    "model.layers.1.ple.value_proj",
    "model.layers.3.self_attn.indexer.index_qk_proj",
    # Heads, vision tower, MTP block.
    "lm_head",
    "model.embed_tokens",
    "model.visual.blocks.0.attn.qkv",
    "mtp.layers.0.self_attn.q_proj",
)


class RunnerFamilyTests(unittest.TestCase):
    def test_qwen4_checkpoint_types_select_the_qwen4_family(self) -> None:
        for model_type in ("qwen4_moe", "qwen4_moe_text"):
            with self.subTest(model_type=model_type):
                family = runner.resolve_base_model_family(model_type, "")
                self.assertEqual(family.key, "qwen4-moe")
                self.assertTrue(family.heavy)
                self.assertEqual(family.tokenizer_subfolder, "tokenizer-compat")
                self.assertFalse(family.trust_remote_code)
                self.assertEqual(family.min_transformers, "5.26.0")

    def test_other_checkpoints_keep_the_default_behaviour(self) -> None:
        for model_type, tag in (
            ("qwen3_5", "qwen3.5:4b"),
            ("qwen3_5_text", "qwen3.5:4b"),
            ("qwen2", "qwen2.5-coder:1.5b"),
            ("", "qwen40:1b"),
            ("", ""),
        ):
            with self.subTest(model_type=model_type, tag=tag):
                family = runner.resolve_base_model_family(model_type, tag)
                self.assertIs(family, runner.DEFAULT_BASE_MODEL_FAMILY)
                self.assertTrue(family.trust_remote_code)
                self.assertIsNone(family.lora_target_regex)

    def test_serving_tag_selects_qwen4_when_the_config_is_unreadable(self) -> None:
        family = runner.resolve_base_model_family("", "qwen4:35b-a3b")
        self.assertEqual(family.key, "qwen4-moe")

    def test_qwen4_target_expression_selects_only_convertible_modules(self) -> None:
        pattern = re.compile(runner.QWEN4_MOE_LORA_TARGET_REGEX)
        for name in QWEN4_INCLUDED:
            with self.subTest(included=name):
                self.assertIsNotNone(pattern.fullmatch(name))
        for name in QWEN4_EXCLUDED:
            with self.subTest(excluded=name):
                self.assertIsNone(pattern.fullmatch(name))

    def test_lora_targets_use_the_family_expression(self) -> None:
        model = _FakeModel(QWEN4_INCLUDED + QWEN4_EXCLUDED)
        targets = runner.lora_target_modules(model, runner.QWEN4_MOE_FAMILY)
        self.assertEqual(targets, runner.QWEN4_MOE_LORA_TARGET_REGEX)

    def test_lora_targets_fail_when_the_layout_changed(self) -> None:
        model = _FakeModel(QWEN4_EXCLUDED)
        with self.assertRaisesRegex(RuntimeError, "matched no modules"):
            runner.lora_target_modules(model, runner.QWEN4_MOE_FAMILY)

    def test_default_targets_still_use_leaf_names(self) -> None:
        model = _FakeModel(
            ("model.layers.0.self_attn.q_proj", "model.layers.0.mlp.gate_proj", "lm_head")
        )
        targets = runner.lora_target_modules(model, runner.DEFAULT_BASE_MODEL_FAMILY)
        self.assertEqual(targets, ["gate_proj", "q_proj"])

    def test_heavy_family_needs_opt_in_and_a_new_transformers(self) -> None:
        family = runner.QWEN4_MOE_FAMILY
        with self.assertRaisesRegex(RuntimeError, "allow-heavy-base-model"):
            runner.check_family_runtime(family, "5.27.0", allow_heavy=False)
        with self.assertRaisesRegex(RuntimeError, r"transformers>=5\.26\.0"):
            runner.check_family_runtime(family, "5.25.1", allow_heavy=True)
        runner.check_family_runtime(family, "5.26.0", allow_heavy=True)
        runner.check_family_runtime(family, "5.26.0.dev0", allow_heavy=True)
        runner.check_family_runtime(runner.DEFAULT_BASE_MODEL_FAMILY, "4.46.0", allow_heavy=False)

    def test_tokenizer_loads_from_the_compat_folder_without_repository_code(self) -> None:
        self.assertEqual(
            runner.tokenizer_load_kwargs(runner.QWEN4_MOE_FAMILY),
            {"trust_remote_code": False, "subfolder": "tokenizer-compat"},
        )
        self.assertEqual(
            runner.tokenizer_load_kwargs(runner.DEFAULT_BASE_MODEL_FAMILY),
            {"trust_remote_code": True},
        )

    def test_weights_that_cannot_fit_are_refused_before_loading(self) -> None:
        family = runner.QWEN4_MOE_FAMILY
        checkpoint = 113_646_523_896  # Qwen/Qwen4-35B-A3B safetensors total_size
        with self.assertRaisesRegex(RuntimeError, "211.7 GiB on cpu"):
            runner.check_weights_fit(family, checkpoint, "cpu", 40 * 2**30)
        with self.assertRaisesRegex(RuntimeError, "105.8 GiB on cuda"):
            runner.check_weights_fit(family, checkpoint, "cuda", (16 + 64) * 2**30)
        runner.check_weights_fit(family, checkpoint, "cuda", 256 * 2**30)
        runner.check_weights_fit(family, 0, "cpu", 1)
        runner.check_weights_fit(runner.DEFAULT_BASE_MODEL_FAMILY, checkpoint, "cpu", 1)

    def test_local_snapshot_metadata_is_read_without_model_code(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": 1234}, "weight_map": {}})
            )
            self.assertEqual(runner.read_base_model_config(directory)["model_type"], "qwen4_moe")
            self.assertEqual(runner.checkpoint_size_bytes(directory), 1234)
            self.assertEqual(runner.read_base_model_config(directory, "missing.json"), {})

    def test_heavy_opt_in_flag_and_environment(self) -> None:
        base = ["--dataset", "d.jsonl", "--output", "out"]
        self.assertFalse(runner.parse_args(base).allow_heavy_base_model)
        self.assertTrue(runner.parse_args(base + ["--allow-heavy-base-model"]).allow_heavy_base_model)
        with patch.dict("os.environ", {"GAIL_TRAIN_ALLOW_HEAVY_BASE_MODELS": "true"}):
            self.assertTrue(runner.parse_args(base).allow_heavy_base_model)


class ConverterFamilyTests(unittest.TestCase):
    def test_model_family_reads_tags_repositories_and_snapshot_paths(self) -> None:
        for name, family in (
            ("qwen4:35b-a3b", "qwen4-moe"),
            ("Qwen/Qwen4-35B-A3B", "qwen4-moe"),
            ("/srv/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b8", "qwen4-moe"),
            ("qwen3.5:4b", "qwen3.5"),
            ("Qwen/Qwen3.5-4B", "qwen3.5"),
            ("qwen2.5-coder:1.5b", "qwen2.5-coder"),
            ("qwen40:1b", ""),
            ("llama3.2:3b", ""),
        ):
            with self.subTest(name=name):
                self.assertEqual(converter.model_family(name), family)

    def test_known_tag_resolves_its_hugging_face_base(self) -> None:
        self.assertEqual(
            converter.resolve_base_model_id("qwen4:35b-a3b", "", ""), "Qwen/Qwen4-35B-A3B"
        )
        self.assertEqual(
            converter.resolve_base_model_id("qwen3.5:4b", "", ""), "Qwen/Qwen3.5-4B"
        )

    def test_explicit_base_of_the_same_family_wins(self) -> None:
        self.assertEqual(
            converter.resolve_base_model_id("qwen4:35b-a3b", "Qwen/Qwen4-35B-A3B-FP8", ""),
            "Qwen/Qwen4-35B-A3B-FP8",
        )

    def test_stale_deployment_default_is_refused(self) -> None:
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            converter.resolve_base_model_id("qwen4:35b-a3b", "Qwen/Qwen3.5-4B", "")

    def test_adapter_trained_on_another_family_is_refused(self) -> None:
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            converter.resolve_base_model_id(
                "qwen4:35b-a3b", "", "/srv/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e8"
            )

    def test_unknown_tag_falls_back_to_the_adapter_base(self) -> None:
        self.assertEqual(
            converter.resolve_base_model_id("custom:1b", "", "org/custom-1b"), "org/custom-1b"
        )
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            converter.resolve_base_model_id("custom:1b", "", "custom:1b")

    def _run_main(self, base_model: str, environment: dict) -> list:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(
                json.dumps({"peft_type": "LORA", "base_model_name_or_path": ""})
            )
            fake_converter = root / "convert_lora_to_gguf.py"
            fake_converter.write_text("")
            output = root / "adapter.gguf"
            captured = []

            def fake_run(command, check, env):
                captured.append(command)
                output.write_bytes(b"GGUF")
                return types.SimpleNamespace(returncode=0)

            argv = [
                "convert",
                "--adapter",
                str(adapter),
                "--output",
                str(output),
                "--base-model",
                base_model,
            ]
            with (
                patch.object(converter, "CONVERTER", fake_converter),
                patch.object(converter, "validate_adapter", lambda path: None),
                patch.object(converter.subprocess, "run", fake_run),
                patch.dict("os.environ", environment, clear=False),
                patch.object(sys, "argv", argv),
                patch("sys.stdout"),
            ):
                self.assertEqual(converter.main(), 0)
            return captured[0]

    def test_conversion_arguments_for_a_qwen4_serving_tag(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("GAIL_GGUF_BASE_MODEL_ID", None)
            command = self._run_main("qwen4:35b-a3b", {})
        self.assertIn("--base-model-id", command)
        self.assertEqual(command[command.index("--base-model-id") + 1], "Qwen/Qwen4-35B-A3B")
        self.assertNotIn("--base", command)

    def test_conversion_arguments_for_a_local_base_directory(self) -> None:
        with tempfile.TemporaryDirectory() as base:
            command = self._run_main(base, {})
        self.assertEqual(command[command.index("--base") + 1], str(Path(base).resolve()))
        self.assertNotIn("--base-model-id", command)


if __name__ == "__main__":
    unittest.main()
