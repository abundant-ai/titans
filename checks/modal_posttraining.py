"""Ad hoc full-size FP32 post-training gradient check; never runs an optimizer."""

import json
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("TITANS_DATA_DIR", str(
    ROOT.parent / "swe-marathon-2/tasks/swe-m2-ai-research/titans-training/experiment/data-qwen")))
app = modal.App("titans-posttraining-fp32-check")
image = (modal.Image.debian_slim(python_version="3.12").apt_install("g++")
         .pip_install("torch==2.9.1", "transformers==4.57.1", "liger-kernel==0.6.4",
                      "safetensors>=0.4.5", "numpy")
         .env({"PYTHONPATH": "/workspace", "TOKENIZERS_PARALLELISM": "false"})
         .add_local_dir(ROOT / "titans", "/workspace/titans")
         .add_local_dir(ROOT / "checks", "/workspace/checks")
         .add_local_dir(DATA / "tokenizer", "/tokenizer")
         .add_local_file(DATA / "public/pg19/00.npy", "/input.npy"))


@app.function(image=image, gpu="H100!", cpu=8, memory=65536, timeout=1800,
              startup_timeout=300, max_containers=1)
def verify(include_compiled: bool = False) -> dict[str, object]:
    """Compare native, Liger and compiled forward/backward on 4096 real tokens.

    Args:
        include_compiled: Include the opt-in compiled path, whose long-unroll parity
            has not passed. Default validation covers native PyTorch and Liger.

    Returns:
        Losses, raw/clipped gradient parity, timings, peak VRAM and source provenance.
        All shared parameters stay fixed; no optimizer is constructed or stepped.
    """
    from checks.posttraining_check import verify_posttraining

    return verify_posttraining(include_compiled)


@app.local_entrypoint()
def main(output: str = "/tmp/titans-posttraining-h100.json", include_compiled: bool = False) -> None:
    """Run one bounded ad hoc GPU check and persist failures as well as successes.

    Args:
        output: Local JSON evidence destination.
        include_compiled: Add a diagnostic comparison of the experimental compiled path.
    """
    import time

    call = verify.spawn(include_compiled)
    started = time.monotonic()
    while True:
        try:
            result = call.get(timeout=5)
            break
        except TimeoutError:
            graph = call.get_call_graph()
            allocated = any(item.task_id for item in graph)
            if (time.monotonic() - started > 300 and not allocated) or time.monotonic() - started > 1900:
                call.cancel(terminate_containers=True)
                result = {"passed": False, "status": "pending" if not allocated else "timeout",
                          "optimizer_steps": 0}
                break
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != 'source_sha256'}, indent=2))
