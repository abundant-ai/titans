"""Continue learning phi for a saved frozen-Qwen MAC placement on one H100."""

import json

import modal

from checks.modal_frozen_mac import ROOT, image, volume

image = image.add_local_file(ROOT/'validation/frozen_mac/person-training/train-qa1-person-groups.pt',
                             '/data/train-qa1-person-groups.pt')
app = modal.App('titans-frozen-mac-continue')


@app.function(image=image, gpu='H100!', cpu=8, memory=65536, timeout=10800,
              max_containers=1, scaledown_window=2, retries=0, volumes={'/runs': volume})
def continue_phi(name: str, source: str, steps: int, learning_rate: float,
                 seed: int, paired_questions: bool) -> dict[str, object]:
    """Run the shared continuation implementation with explicit volume commits.

    Original frozen Qwen and saved phi are restored, then the fixed additional
    budget trains only phi. Intermediate reports and optimizer state are committed
    every 200 updates. The final checkpoint receives empty-memory, person-selection
    and matrix-only retention controls before its result is returned.

    Args:
        name: New volume directory for this stage.
        source: Existing /runs-relative condition directory.
        steps: Prespecified additional updates.
        learning_rate: AdamW rate for phi.
        seed: Independent record-sampling seed.
        paired_questions: Use two same-source questions with different correct rooms.

    Returns:
        Shared training report, including full decoder hashes and causal controls.
    """
    from checks.frozen_mac.continuation import run_continuation

    return run_continuation(name, source, steps, learning_rate, seed, paired_questions,
                            checkpoint_callback=volume.commit)


@app.local_entrypoint()
def main(name: str, source: str, steps: int = 1400, learning_rate: float = 1e-4,
         seed: int = 29112026, paired_questions: bool = False) -> None:
    """Launch a fixed additional training budget after the previous GPU job ends.

    Args:
        name: New local and volume output directory.
        source: Condition directory holding the adapter to continue.
        steps: Additional steps; the final step is evaluated irrespective of development.
        learning_rate: Phi-only AdamW rate.
        seed: Deterministic new sampling order.
        paired_questions: Train on same-document questions with different answers.
    """
    destination = ROOT/'validation/frozen_mac'/name
    destination.mkdir(parents=True)
    call = continue_phi.spawn(name, source, steps, learning_rate, seed, paired_questions)
    handle = {'app_id': app.app_id, 'call_id': call.object_id, 'name': name, 'source': source,
              'steps': steps, 'learning_rate': learning_rate, 'seed': seed,
              'paired_questions': paired_questions}
    (destination/'handle.json').write_text(json.dumps(handle, indent=2)+'\n')
    print(handle, flush=True)
    result = call.get()
    (destination/'result.json').write_text(json.dumps(result, indent=2)+'\n')
