"""A steered request gives the same greedy tokens alone and inside a large mixed batch, as
often as plain vLLM does: the noise floor of batch-dependent kernels."""

import pytest
import torch
from vllm import LLM, SamplingParams

from vllm_lens import SteeringVector

from .conftest import LONG_PROMPT, NUM_LAYERS, PROMPTS, lens_engine

EVERY = list(range(NUM_LAYERS))
TARGETS = [f"{prompt} ({index})" for index, prompt in enumerate(PROMPTS * 2)][:16]
# Other steering, unsteered requests and long prompts that prefill in several chunks.
FILLERS = [
    f"{index}: {LONG_PROMPT if index % 3 == 0 else PROMPTS[index % len(PROMPTS)]}"
    for index in range(240)
]


def _engine(lens: dict | None):
    """A graph engine with 256-token prefill chunks, steering every layer or plain vLLM."""
    yield from lens_engine(
        lens,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        max_num_seqs=256,
        gpu_memory_utilization=0.3,
    )


@pytest.fixture(scope="module")
def steered_llm():
    """Every layer armed for steering, add-only."""
    yield from _engine(
        {"capture_layers": [], "steer_layers": EVERY, "steer_norm_match": False}
    )


@pytest.fixture(scope="module")
def plain_llm():
    """Plain vLLM, for the noise floor."""
    yield from _engine(None)


def _vectors(engine: LLM, seed: int) -> list[SteeringVector]:
    """A unit vector at every layer, as the serving comparison steers."""
    hidden = engine.llm_engine.vllm_config.model_config.get_hidden_size()
    values = torch.randn(1, hidden, generator=torch.Generator().manual_seed(seed))
    rows = (values / values.norm()).repeat(len(EVERY), 1)
    return [SteeringVector(activations=rows, layer_indices=EVERY)]


def _tokens(engine: LLM, prompts: list[str], extras: list[dict]) -> list[list[int]]:
    """The greedy tokens of each prompt with its own extra_args."""
    params = [
        SamplingParams(
            temperature=0.0, max_tokens=64, ignore_eos=True, extra_args=extra
        )
        for extra in extras
    ]
    return [list(out.outputs[0].token_ids) for out in engine.generate(prompts, params)]


def _agreement(engine: LLM, steer: bool) -> tuple[int, int]:
    """How many targets give the same tokens alone and in the mixed batch, and alone twice."""
    target = {"apply_steering_vectors": _vectors(engine, 0)} if steer else {}
    others = [
        {"apply_steering_vectors": _vectors(engine, 1 + index % 4)}
        if steer and index % 2
        else {}
        for index in range(len(FILLERS))
    ]
    alone = [_tokens(engine, [prompt], [target])[0] for prompt in TARGETS]
    again = [_tokens(engine, [prompt], [target])[0] for prompt in TARGETS]
    batch = _tokens(engine, FILLERS + TARGETS, others + [target] * len(TARGETS))
    mixed = batch[len(FILLERS) :]
    same = sum(a == b for a, b in zip(alone, mixed, strict=True))
    repeated = sum(a == b for a, b in zip(alone, again, strict=True))
    return same, repeated


def test_steering_is_as_batch_invariant_as_plain_vllm(steered_llm, plain_llm):
    """A steered request alone twice gives the same tokens, and alone against a batch of 256
    it agrees as often as an unsteered request does on plain vLLM, within two prompts."""
    steered, repeated = _agreement(steered_llm, steer=True)
    plain, _ = _agreement(plain_llm, steer=False)
    print(f"alone == mixed batch: steered {steered}/16, plain {plain}/16")
    assert repeated == len(TARGETS)
    assert steered >= plain - 2, (steered, plain)
