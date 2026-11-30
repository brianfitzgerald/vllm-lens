"""Capture and steering on Gemma 2, whose GemmaRMSNorm is not vLLM's RMSNorm, so the layers
use the traced hooks, not the fused norm."""

import gc

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from vllm_lens import SteeringVector

from .conftest import LONG_PROMPT, lens_engine, relative_errors

MODEL = "google/gemma-2-2b-it"
LAYER = 10
LENS = {
    "steer_layers": [LAYER],
    "capture_layers": [LAYER, LAYER + 1],
    "steer_norm_match": False,
}


def _engine(**kwargs):
    """A Gemma 2 engine with one steered layer and two captured layers."""
    yield from lens_engine(
        LENS,
        **kwargs,
        model=MODEL,
        max_model_len=2048,
        gpu_memory_utilization=0.2,
        enable_prefix_caching=False,
    )


@pytest.fixture(scope="module")
def eager():
    """The engine with eager kernels."""
    yield from _engine(enforce_eager=True)


@pytest.fixture(scope="module")
def graph():
    """The engine with CUDA graphs."""
    yield from _engine()


def _rows(engine: LLM, scale: float, capture: int) -> torch.Tensor:
    """The captured prompt rows of ``capture``, steered at ``LAYER`` by a fixed unit vector."""
    hidden = engine.llm_engine.vllm_config.model_config.get_hidden_size()
    extra: dict = {"output_residual_stream": [capture]}
    if scale:
        values = torch.randn(1, hidden, generator=torch.Generator().manual_seed(0))
        extra["apply_steering_vectors"] = [
            SteeringVector(
                activations=values / values.norm(), layer_indices=[LAYER], scale=scale
            )
        ]
    params = SamplingParams(temperature=0.0, max_tokens=2, extra_args=extra)
    output = engine.generate([LONG_PROMPT], params)[0]
    acts = output.activations["residual_stream"]  # type: ignore[reportAttributeAccessIssue]
    return acts[0, : len(output.prompt_token_ids)].float()


def test_gemma_capture_matches_transformers(graph):
    """The captured stream after a layer equals the float32 Hugging Face hidden state after it,
    within bfloat16 rounding."""
    rows = _rows(graph, 0.0, LAYER)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(  # type: ignore[reportCallIssue]
        MODEL, dtype=torch.float32, device_map="cuda"
    ).eval()
    inputs = tokenizer(LONG_PROMPT, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    expected = out.hidden_states[LAYER + 1][0].float().cpu()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    error = relative_errors(rows, expected).median().item()
    assert error < 3e-2, f"median row error {error:.4f}"


@pytest.mark.parametrize(
    ("scale", "capture"),
    [(0.0, LAYER), (40.0, LAYER), (40.0, LAYER + 1)],
    ids=["unsteered", "steered-layer", "next-layer"],
)
def test_gemma_graph_matches_eager(eager, graph, scale, capture):
    """Graph steering and capture equal eager within 3% per row at the median, and steering
    changes the captured rows."""
    graph_rows = _rows(graph, scale, capture)
    error = relative_errors(graph_rows, _rows(eager, scale, capture)).median().item()
    assert error < 3e-2, f"median row error {error:.4f}"
    if scale:
        assert relative_errors(graph_rows, _rows(graph, 0.0, capture)).median() > 0.1
