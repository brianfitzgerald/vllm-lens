"""Tests for activation steering via ``apply_steering_vectors``."""

import gc
import uuid

import pytest
import torch
from vllm import AsyncEngineArgs, AsyncLLMEngine, RequestOutput, SamplingParams

from vllm_lens import SteeringVector

from .conftest import ARMED, LAYER_IDX, MODEL_NAME, PROMPT


@pytest.fixture(scope="module")
async def vllm_model():
    engine_args = AsyncEngineArgs(
        model=MODEL_NAME,
        additional_config=ARMED,
        dtype="auto",
        gpu_memory_utilization=0.3,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    yield engine
    engine.shutdown()
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
async def vllm_model_tp2():
    """Tensor-parallel (TP=2) engine for cross-rank steering coverage."""
    engine_args = AsyncEngineArgs(
        model=MODEL_NAME,
        additional_config=ARMED,
        dtype="auto",
        gpu_memory_utilization=0.3,
        tensor_parallel_size=2,
    )
    engine = AsyncLLMEngine.from_engine_args(engine_args)
    yield engine
    engine.shutdown()
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


async def _generate(
    engine,
    prompt: str | dict,
    request_id: str,
    max_tokens: int = 10,
    extra_args: dict | None = None,
) -> RequestOutput:
    """Run a single generation and return the final RequestOutput."""
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        extra_args=extra_args or {},
    )
    final = None
    async for output in engine.generate(prompt, sp, request_id=request_id):
        final = output
    assert final is not None
    return final


def _make_steering_vector(
    hidden_dim: int,
    layer_indices: list[int],
    scale: float = 1.0,
    norm_match: bool = False,
    position_indices: list[int] | None = None,
) -> list[SteeringVector]:
    """An ``apply_steering_vectors`` list with one ``(n_layers, hidden_dim)`` vector."""
    activations = torch.randn(len(layer_indices), hidden_dim)
    return [
        SteeringVector(
            activations=activations,
            layer_indices=layer_indices,
            scale=scale,
            norm_match=norm_match,
            position_indices=position_indices,
        )
    ]


async def _assert_norm_match_residual(
    engine,
    request_prefix: str,
    scale: float = 4.0,
    rel_tol: float = 0.05,
) -> None:
    """Assert the ``norm_match`` self-consistency property on ``engine``.

    Captures the residual ``R`` at ``LAYER_IDX`` before steering and ``R'``
    after steering the last position with ``norm_match=True``, and checks
    ``‖R' − R‖ / ‖R‖ == scale``.  Shared by the TP=1 / TP=2 / PP=2 variants so
    the fused-residual fix is exercised under each parallelism layout.
    """
    baseline = await _generate(
        engine,
        PROMPT,
        f"{request_prefix}-baseline",
        max_tokens=1,
        extra_args={"output_residual_stream": [LAYER_IDX]},
    )
    base_acts = baseline.activations["residual_stream"][0].float()  # type: ignore[reportAttributeAccessIssue]
    seq_len, hidden_dim = base_acts.shape
    pos = seq_len - 1

    vectors = _make_steering_vector(
        hidden_dim,
        [LAYER_IDX],
        scale=scale,
        norm_match=True,
        position_indices=[pos],
    )
    steered = await _generate(
        engine,
        PROMPT,
        f"{request_prefix}-steered",
        max_tokens=1,
        extra_args={
            "output_residual_stream": [LAYER_IDX],
            "apply_steering_vectors": vectors,
        },
    )
    steered_acts = steered.activations["residual_stream"][0].float()  # type: ignore[reportAttributeAccessIssue]

    ratio = (steered_acts[pos] - base_acts[pos]).norm().item() / base_acts[
        pos
    ].norm().item()
    assert abs(ratio - scale) <= rel_tol * scale, (
        f"norm_match should scale the steering vector to the full residual norm: "
        f"expected ‖R'-R‖/‖R‖ == scale = {scale}, got {ratio:.4f}"
    )


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


class TestSteering:
    async def test_steering_changes_output(self, vllm_model):
        """Applying a steering vector should change the generated text."""
        baseline = await _generate(vllm_model, PROMPT, "steer-baseline", max_tokens=20)
        baseline_text = baseline.outputs[0].text

        # Get hidden_dim from the model via a capture run
        capture = await _generate(
            vllm_model,
            PROMPT,
            "steer-dim-probe",
            max_tokens=1,
            extra_args={"output_residual_stream": [LAYER_IDX]},
        )
        hidden_dim = capture.activations["residual_stream"].shape[-1]  # type: ignore[reportAttributeAccessIssue]

        vectors = _make_steering_vector(hidden_dim, [LAYER_IDX], scale=10.0)
        steered = await _generate(
            vllm_model,
            PROMPT,
            "steer-changed",
            max_tokens=20,
            extra_args={"apply_steering_vectors": vectors},
        )
        steered_text = steered.outputs[0].text

        assert steered_text != baseline_text, (
            "Steering with scale=10.0 should change the output text"
        )

    async def test_coefficient_zero_matches_baseline(self, vllm_model):
        """scale=0 should produce the same output as no steering."""
        baseline = await _generate(vllm_model, PROMPT, "zero-baseline", max_tokens=20)
        baseline_text = baseline.outputs[0].text

        # Probe hidden_dim so the steering vector shape matches the model.
        capture = await _generate(
            vllm_model,
            PROMPT,
            "zero-dim-probe",
            max_tokens=1,
            extra_args={"output_residual_stream": [LAYER_IDX]},
        )
        hidden_dim = capture.activations["residual_stream"].shape[-1]  # type: ignore[reportAttributeAccessIssue]

        vectors = _make_steering_vector(hidden_dim, [LAYER_IDX], scale=0.0)
        steered = await _generate(
            vllm_model,
            PROMPT,
            "zero-steered",
            max_tokens=20,
            extra_args={"apply_steering_vectors": vectors},
        )
        assert steered.outputs[0].text == baseline_text

    async def test_steering_reads_only_its_own_namespace(self, vllm_model):
        """A steered request reads the KV of the same steering and no other; ordinary
        requests do not read steered KV."""
        prompt = uuid.uuid4().hex + " The quick brown fox jumps over the lazy dog." * 20
        hidden_dim = vllm_model.model_config.get_hidden_size()
        vectors = [
            _make_steering_vector(hidden_dim, [LAYER_IDX], scale=10.0) for _ in range(2)
        ]
        first, repeat, other = [
            await _generate(
                vllm_model,
                prompt,
                f"steered-{index}",
                max_tokens=20,
                extra_args={"apply_steering_vectors": vectors[k]},
            )
            for index, k in enumerate((0, 0, 1))
        ]
        assert first.num_cached_tokens == 0 and other.num_cached_tokens == 0
        assert repeat.num_cached_tokens > 0
        plain = await _generate(vllm_model, prompt, "ordinary-first", max_tokens=20)
        assert plain.num_cached_tokens == 0
        # A cache hit is not bitwise equal to a prefill, so the tokens agree only at first.
        assert first.outputs[0].token_ids[0] == repeat.outputs[0].token_ids[0]
        assert repeat.outputs[0].token_ids != plain.outputs[0].token_ids
        again = await _generate(vllm_model, prompt, "ordinary-repeat", max_tokens=20)
        assert again.num_cached_tokens > 0
        fresh = await _generate(
            vllm_model,
            prompt,
            "ordinary-fresh",
            max_tokens=20,
            extra_args={"skip_reading_prefix_cache": True},
        )
        assert fresh.num_cached_tokens == 0
        assert (
            plain.outputs[0].token_ids
            == again.outputs[0].token_ids
            == fresh.outputs[0].token_ids
        )

    @pytest.mark.parametrize("follower", ["unsteered", "steered"])
    async def test_generation_only_steering_shares_only_the_prompt_kv(
        self, vllm_model, follower
    ):
        """A generation-only steered request reads the prompt blocks an unsteered request
        wrote, and its output matches an uncached run; a later request whose prompt holds
        the steered reply reads none of the steered blocks."""
        prompt = uuid.uuid4().hex + " The quick brown fox jumps over the lazy dog." * 20
        block = vllm_model.vllm_config.cache_config.block_size
        hidden_dim = vllm_model.model_config.get_hidden_size()
        steer = {
            "apply_steering_vectors": _make_steering_vector(
                hidden_dim, [LAYER_IDX], scale=10.0
            ),
            "steering_start": "generation",
        }
        plain = await _generate(vllm_model, prompt, f"plain-{follower}", max_tokens=20)
        cached = await _generate(
            vllm_model, prompt, f"gen-{follower}", max_tokens=20, extra_args=steer
        )
        fresh = await _generate(
            vllm_model,
            prompt,
            f"gen-fresh-{follower}",
            max_tokens=20,
            extra_args={**steer, "skip_reading_prefix_cache": True},
        )
        prompt_len = len(plain.prompt_token_ids)
        # Every full block before the one that holds the first generated position.
        assert cached.num_cached_tokens == (prompt_len - 1) // block * block
        assert fresh.num_cached_tokens == 0
        assert cached.outputs[0].token_ids == fresh.outputs[0].token_ids
        # The first token comes from the last prompt position, which is not steered.
        assert cached.outputs[0].token_ids[0] == plain.outputs[0].token_ids[0]
        assert cached.outputs[0].token_ids != plain.outputs[0].token_ids
        turn = {
            "prompt_token_ids": list(plain.prompt_token_ids)
            + list(cached.outputs[0].token_ids)
        }
        later = await _generate(
            vllm_model,
            turn,
            f"later-{follower}",
            max_tokens=1,
            extra_args=steer if follower == "steered" else None,
        )
        # The steered reply was a prompt for this request, so its blocks must not be read.
        assert later.num_cached_tokens <= prompt_len // block * block + block

    async def test_generation_only_steering_leaves_the_prompt_unsteered(
        self, vllm_model
    ):
        """The last prompt row of a generation-only steered request equals the unsteered
        row; steering every position changes it."""
        hidden_dim = vllm_model.model_config.get_hidden_size()
        vectors = _make_steering_vector(hidden_dim, [LAYER_IDX], scale=10.0)
        capture = {
            "output_residual_stream": [LAYER_IDX + 1],
            "output_residual_stream_positions": "last_prompt_token",
            "skip_reading_prefix_cache": True,
        }
        rows = {}
        for name, extra in (
            ("plain", {}),
            (
                "generation",
                {"apply_steering_vectors": vectors, "steering_start": "generation"},
            ),
            ("every", {"apply_steering_vectors": vectors}),
        ):
            result = await _generate(
                vllm_model,
                PROMPT,
                f"row-{name}",
                max_tokens=1,
                extra_args={**capture, **extra},
            )
            rows[name] = result.activations["residual_stream"][..., -1, :].float()  # type: ignore[reportAttributeAccessIssue]

        def error(name: str) -> float:
            return ((rows[name] - rows["plain"]).norm() / rows["plain"].norm()).item()

        assert error("generation") < 2e-2
        assert error("every") > 0.1

    @pytest.mark.parametrize(
        "selector", ["last_prompt_token", None], ids=["last-token", "every-position"]
    )
    async def test_a_capture_reads_the_cache_only_for_the_last_token(
        self, vllm_model, selector
    ):
        """A last-token capture reads the cache and gets the row of a capture that does
        not; a capture of every position reads nothing."""
        prompt = uuid.uuid4().hex + " The quick brown fox jumps over the lazy dog." * 20
        await _generate(vllm_model, prompt, f"warm-{selector}", max_tokens=1)
        extra = {"output_residual_stream": [LAYER_IDX]}
        if selector is not None:
            extra["output_residual_stream_positions"] = selector
        cached = await _generate(
            vllm_model, prompt, f"cached-{selector}", max_tokens=1, extra_args=extra
        )
        fresh = await _generate(
            vllm_model,
            prompt,
            f"fresh-{selector}",
            max_tokens=1,
            extra_args={**extra, "skip_reading_prefix_cache": True},
        )
        assert fresh.num_cached_tokens == 0
        assert (cached.num_cached_tokens > 0) == (selector is not None)
        rows = [
            result.activations["residual_stream"][..., -1, :].float()  # type: ignore[reportAttributeAccessIssue]
            for result in (cached, fresh)
        ]
        error = ((rows[0] - rows[1]).norm() / rows[1].norm()).item()
        assert error < 2e-2, error

    async def test_steering_with_capture(self, vllm_model):
        """Steering + capture: captured activations should reflect the
        steered hidden states (not the original)."""
        # First capture without steering
        unsteered = await _generate(
            vllm_model,
            PROMPT,
            "cap-unsteer",
            max_tokens=1,
            extra_args={"output_residual_stream": [LAYER_IDX]},
        )
        unsteered_acts = unsteered.activations["residual_stream"]  # type: ignore[reportAttributeAccessIssue]
        hidden_dim = unsteered_acts.shape[-1]

        # Now steer AND capture
        vectors = _make_steering_vector(hidden_dim, [LAYER_IDX], scale=5.0)
        steered = await _generate(
            vllm_model,
            PROMPT,
            "cap-steered",
            max_tokens=1,
            extra_args={
                "output_residual_stream": [LAYER_IDX],
                "apply_steering_vectors": vectors,
            },
        )
        steered_acts = steered.activations["residual_stream"]  # type: ignore[reportAttributeAccessIssue]

        # The captured activations should differ because steering was applied.
        diff = (steered_acts.float() - unsteered_acts.float()).abs().max().item()
        assert diff > 0.1, (
            f"Expected captured activations to differ after steering, "
            f"but max diff = {diff:.6f}"
        )

    async def test_multiple_steering_vectors(self, vllm_model):
        """Multiple steering configs in a single request should all apply."""
        baseline = await _generate(vllm_model, PROMPT, "multi-baseline", max_tokens=20)
        baseline_text = baseline.outputs[0].text

        capture = await _generate(
            vllm_model,
            PROMPT,
            "multi-dim",
            max_tokens=1,
            extra_args={"output_residual_stream": [LAYER_IDX]},
        )
        hidden_dim = capture.activations["residual_stream"].shape[-1]  # type: ignore[reportAttributeAccessIssue]

        # Two steering vectors at different layers
        vectors = [
            SteeringVector(
                activations=torch.randn(1, hidden_dim),
                layer_indices=[LAYER_IDX],
                scale=5.0,
            ),
            SteeringVector(
                activations=torch.randn(1, hidden_dim),
                layer_indices=[0],
                scale=5.0,
            ),
        ]
        steered = await _generate(
            vllm_model,
            PROMPT,
            "multi-steered",
            max_tokens=20,
            extra_args={"apply_steering_vectors": vectors},
        )
        assert steered.outputs[0].text != baseline_text

    async def test_positional_steering(self, vllm_model):
        """A vector with position_indices steers only those positions."""
        # Capture baseline
        baseline = await _generate(
            vllm_model,
            PROMPT,
            "pos-baseline",
            max_tokens=1,
            extra_args={"output_residual_stream": [LAYER_IDX]},
        )
        hidden_dim = baseline.activations["residual_stream"].shape[-1]  # type: ignore[reportAttributeAccessIssue]

        # Steer only at position 0
        vectors = _make_steering_vector(
            hidden_dim,
            [LAYER_IDX],
            scale=10.0,
            position_indices=[0],
        )
        steered = await _generate(
            vllm_model,
            PROMPT,
            "pos-steered",
            max_tokens=1,
            extra_args={
                "output_residual_stream": [LAYER_IDX],
                "apply_steering_vectors": vectors,
            },
        )

        baseline_acts = baseline.activations["residual_stream"][0].float()  # type: ignore[reportAttributeAccessIssue]
        steered_acts = steered.activations["residual_stream"][0].float()  # type: ignore[reportAttributeAccessIssue]

        # Position 0 should be significantly different
        diff_pos0 = (steered_acts[0] - baseline_acts[0]).abs().max().item()
        assert diff_pos0 > 0.1, f"Position 0 should differ, but max diff = {diff_pos0}"

        # Later positions should be less affected (only indirect effects
        # through model computation, not direct steering).
        # We can't assert they're identical since the steering at pos 0
        # propagates through attention, but the direct delta should only
        # be at pos 0.

    async def test_position_steering_is_absolute_during_decode(self, vllm_model):
        """A vector at position 0 must not be applied to the decode steps.
        A steered row has cosine ~0.97 with the vector (``scale=4``); other rows ~0."""
        hidden_dim = vllm_model.model_config.get_hidden_size()
        vectors = _make_steering_vector(
            hidden_dim,
            [LAYER_IDX],
            scale=4.0,
            norm_match=True,
            position_indices=[0],
        )
        steered = await _generate(
            vllm_model,
            PROMPT,
            "pos-decode",
            max_tokens=8,
            extra_args={
                "output_residual_stream": [LAYER_IDX],
                "apply_steering_vectors": vectors,
            },
        )
        rows = steered.activations["residual_stream"][0].float()  # type: ignore[reportAttributeAccessIssue]
        direction = vectors[0].activations[0].float()
        cosines = torch.nn.functional.cosine_similarity(rows, direction.unsqueeze(0))
        moved = torch.nonzero(cosines > 0.5).flatten().tolist()
        assert moved == [0], f"Only row 0 should be steered, got rows {moved}"

    async def test_norm_match_scales_to_residual_stream(self, vllm_model):
        """``norm_match=True`` must scale the steering vector to the L2 norm of
        the *full residual stream*.

        With ``norm_match=True`` the added vector is ``v/||v|| * ||residual|| *
        scale``, so capturing the residual ``R`` before steering and ``R'``
        after steering (same request) must satisfy, at the steered position::

            ||R' - R|| / ||R||  ==  scale

        This is a self-consistency property of norm_match and a regression guard
        for fused-residual architectures (Qwen, Gemma, Llama, ...), whose decoder
        layers return ``(hidden_states, residual)``: steering must reference the
        full residual ``hidden_states + residual``, not just the ``hidden_states``
        (MLP-delta) half — otherwise the injected magnitude is
        ``scale * ||hidden_states|| / ||R||`` instead of ``scale``.
        """
        scale = 4.0
        rel_tol = 0.05

        baseline = await _generate(
            vllm_model,
            PROMPT,
            "normmatch-baseline",
            max_tokens=1,
            extra_args={"output_residual_stream": [LAYER_IDX]},
        )
        base_acts = baseline.activations["residual_stream"][0].float()  # type: ignore[reportAttributeAccessIssue]
        seq_len, hidden_dim = base_acts.shape
        pos = seq_len - 1

        vectors = _make_steering_vector(
            hidden_dim,
            [LAYER_IDX],
            scale=scale,
            norm_match=True,
            position_indices=[pos],
        )
        steered = await _generate(
            vllm_model,
            PROMPT,
            "normmatch-steered",
            max_tokens=1,
            extra_args={
                "output_residual_stream": [LAYER_IDX],
                "apply_steering_vectors": vectors,
            },
        )
        steered_acts = steered.activations["residual_stream"][0].float()  # type: ignore[reportAttributeAccessIssue]

        R = base_acts[pos]
        R_prime = steered_acts[pos]
        ratio = (R_prime - R).norm().item() / R.norm().item()

        assert abs(ratio - scale) <= rel_tol * scale, (
            f"norm_match should scale the steering vector to the full residual "
            f"norm: expected ||R'-R||/||R|| == scale = {scale}, got {ratio:.4f} "
            f"(ratio/scale = {ratio / scale:.3f}). On a fused-residual model this "
            f"means steering referenced output[0] (hidden_states) instead of the "
            f"full residual output[0]+output[1]."
        )


class TestSteeringParallel:
    """norm_match fix under tensor/pipeline parallelism.

    The fused-residual bug (steering referenced ``output[0]`` instead of the
    full ``output[0] + output[1]``) is layout-independent, but capture runs on
    TP rank 0 while steering runs on every rank, and under PP the steered layer
    lives on one stage — so verify the invariant holds in each layout.
    """

    @pytest.mark.skipif(
        torch.cuda.device_count() < 2, reason="TP=2 requires at least 2 GPUs"
    )
    async def test_norm_match_scales_to_residual_stream_tp2(self, vllm_model_tp2):
        await _assert_norm_match_residual(vllm_model_tp2, "normmatch-tp2")
