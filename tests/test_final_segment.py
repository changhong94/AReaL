from types import SimpleNamespace

import pytest
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.sampling_params import RequestOutputKind
from vllm.v1.engine import FinishReason
from vllm.v1.engine.output_processor import RequestState

from areal.engine.vllm_ext.final_segment import use_final_delivery


def test_respect_request_contract():
    base = {"token_ids": [1], "sampling_params": {"logprobs": 0}}

    def request(**kw):
        return GenerateRequest.model_validate(dict(base, **kw))

    assert use_final_delivery(request())
    assert not use_final_delivery(request(stream=True))
    assert not use_final_delivery(request(sampling_params={"output_kind": 0}))


def make_state(kind):
    state = RequestState.__new__(RequestState)
    for key, value in {
        "output_kind": kind,
        "stream_interval": 1,
        "external_req_id": "original",
        "request_id": "original-internal",
        "request_index": 0,
        "parent_req": None,
        "prompt_token_ids": [10],
        "prompt": None,
        "prompt_embeds": None,
        "routed_experts_chunks": [],
        "stats": None,
        "lora_request": None,
        "num_cached_tokens": 0,
        "num_cache_creation_tokens": 0,
        "detokenizer": SimpleNamespace(
            output_token_ids=[], get_next_output_text=lambda *a: ""
        ),
        "logprobs_processor": SimpleNamespace(
            logprobs=[], prompt_logprobs=None, cumulative_logprob=0.0
        ),
    }.items():
        setattr(state, key, value)
    return state


@pytest.mark.parametrize(
    "reason", [FinishReason.STOP, FinishReason.LENGTH, FinishReason.ABORT]
)
@pytest.mark.parametrize("tokens", [[], [31], list(range(7, 201))])
def test_native_completion_and_partial_abort(reason, tokens):
    expected = []
    for kind in [RequestOutputKind.CUMULATIVE, RequestOutputKind.FINAL_ONLY]:
        state = make_state(kind)
        for i, token in enumerate(tokens):
            state.detokenizer.output_token_ids.append(token)
            state.logprobs_processor.logprobs.append({token: -0.125 * i})
            state.logprobs_processor.cumulative_logprob -= 0.125 * i
            frame = state.make_request_output([token], None, None, None)
            assert (frame is None) == (kind == RequestOutputKind.FINAL_ONLY)
        final = state.make_request_output([], None, reason, None)
        out = final.outputs[0]
        expected.append(
            (
                final.request_id,
                out.token_ids,
                out.logprobs,
                out.cumulative_logprob,
                out.finish_reason,
                out.stop_reason,
                final.finished,
            )
        )
        assert out.token_ids == tokens and len(out.logprobs) == len(tokens)
    assert expected[0] == expected[1]
