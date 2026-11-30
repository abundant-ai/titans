"""Full-size FP32 post-training gradient check, importable outside a Modal function."""

from pathlib import Path


def verify_posttraining(include_compiled: bool = False) -> dict[str, object]:
    """Compare native, Liger and compiled forward/backward on 4096 real tokens.

    Expects the Qwen tokenizer at /tokenizer and int token IDs at /input.npy.

    Args:
        include_compiled: Include the opt-in compiled path, whose long-unroll parity
            has not passed. Default validation covers native PyTorch and Liger.

    Returns:
        Losses, raw/clipped gradient parity, timings, peak VRAM and source provenance.
        All shared parameters stay fixed; no optimizer is constructed or stepped.
    """
    import hashlib
    import importlib.metadata
    import json
    import math
    import time
    import traceback
    from dataclasses import replace

    import numpy as np
    import torch
    from torch import Tensor
    from transformers import AutoTokenizer, LlamaForCausalLM

    from titans import Observe, TitansConfig, TitansModel, prepare_answer
    from titans.runtime.backbones import scratch_config
    from titans.training.posttraining import answer_loss, forward_tokens
    from titans.training.precision import clip_gradients
    from titans.training.pretraining import fp32_execution

    def compare(reference: dict[str, Tensor], actual: dict[str, Tensor]) -> dict[str, float]:
        """Calculate FP64 diagnostics on CPU without changing execution precision.

        Args:
            reference: Detached reference gradients on CPU.
            actual: Detached candidate gradients on CPU.

        Returns:
            Global relative L2 error and cosine similarity.
        """
        rr = aa = dd = dot = 0.0
        if reference.keys() != actual.keys():
            raise AssertionError("Gradient participation differs")
        for name, value in reference.items():
            # Bound diagnostic allocations for the two large vocabulary matrices.
            left, right = value.flatten(), actual[name].flatten()
            for start in range(0, left.numel(), 1_000_000):
                x, y = left[start:start + 1_000_000].double(), right[start:start + 1_000_000].double()
                rr += x.square().sum().item()
                aa += y.square().sum().item()
                dd += (x - y).square().sum().item()
                dot += (x * y).sum().item()
        return {"relative_l2": math.sqrt(dd / max(rr, 1e-300)),
                "cosine": dot / max(math.sqrt(rr * aa), 1e-300)}

    report: dict[str, object] = {
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "liger": importlib.metadata.version("liger-kernel"), "optimizer_steps": 0,
        "dtype": "float32", "tf32": False, "forwarded_tokens": 4096,
        "source_sha256": {str(p.relative_to('/workspace')): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(Path('/workspace/titans').rglob('*.py'))},
    }
    try:
        torch.manual_seed(17)
        tokenizer = AutoTokenizer.from_pretrained("/tokenizer", local_files_only=True)
        with torch.device("cuda"):
            model = TitansModel(LlamaForCausalLM(scratch_config()).float(), tokenizer,
                                TitansConfig(compile_kernels=False, use_liger=False))
        report["parameter_counts"] = model.parameter_counts()
        assert report["parameter_counts"]["total"] == 1225139784
        model.requires_grad_(True)
        model.train()
        model._checkpoint_backbone = True
        qa = prepare_answer(tokenizer, "Summarize the preceding documents in one sentence.",
                            "The documents contain information written in English.")
        input_ids = np.load('/input.npy', allow_pickle=False)[:4096 - qa.input_ids.numel()]
        doc = Observe(torch.tensor(input_ids.astype(np.int64), device="cuda").unsqueeze(0))
        assert doc.token_ids.numel() + qa.input_ids.numel() == 4096
        report["supervised_tokens"] = int((qa.next_token_labels != -100).sum())
        report["input_sha256"] = hashlib.sha256(input_ids.astype('<u4').tobytes()).hexdigest()
        reference: dict[str, Tensor] = {}
        reference_clipped: dict[str, Tensor] = {}
        runs = []
        report["runs"] = runs
        variants = [("native", False, False), ("liger", True, False)]
        if include_compiled:
            variants.append(("compiled_liger", True, True))
        for name, liger, compiled in variants:
            model.config = replace(model.config, use_liger=liger, compile_kernels=compiled)
            for memory in model.memories.values():
                memory.config = replace(memory.config, compile_kernels=compiled)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            with fp32_execution(torch.device("cuda")):
                state = model._new_state(prefix_hidden_only=True)
                forward_tokens(model, doc.token_ids, state, last_only=True)
                value = answer_loss(model, qa, state._copy(), train_backbone=True)
                normalized = value.value / value.weight
                torch.cuda.synchronize()
                forward_seconds = time.perf_counter() - started
                normalized.backward()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                peak = torch.cuda.max_memory_allocated()
                gradients = {n: p.grad.detach().cpu() for n, p in model.named_parameters() if p.grad is not None}
                finite = all(bool(torch.isfinite(g).all()) for g in gradients.values())
                # Memory is trained only by the inner write rule.
                if any("initial_weights" in n for n in gradients):
                    raise AssertionError("Starting memory weights received an outer gradient")
                if not finite:
                    raise FloatingPointError(f"Nonfinite gradients in {name}")
                norm = clip_gradients(model.parameters(), 1.0)
                clipped = {n: p.grad.detach().cpu() for n, p in model.named_parameters() if p.grad is not None}
            run = {"mode": name, "loss": normalized.item(), "gradient_norm": norm,
                   "forward_seconds": forward_seconds, "forward_backward_seconds": elapsed,
                   "tokens_per_second": 4096 / elapsed, "peak_vram_bytes": peak,
                   "timing_includes_compile": compiled, "raw_parity": {}, "clipped_parity": {}}
            if name == "native":
                reference, reference_clipped = gradients, clipped
            else:
                run["raw_parity"] = compare(reference, gradients)
                run["clipped_parity"] = compare(reference_clipped, clipped)
                run["passed"] = (run["clipped_parity"]["relative_l2"] < 0.002
                                 and abs(run["loss"] - runs[0]["loss"]) < 1e-4)
            runs.append(run)
            print(json.dumps(run), flush=True)
            del state, value, normalized
        report["passed"] = all(run.get("passed", True) for run in runs)
    except Exception:
        report["passed"] = False
        report["error"] = traceback.format_exc()
    return report
