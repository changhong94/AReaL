from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer
from vllm.entrypoints.scale_out.token_in_token_out.protocol import GenerateRequest
from vllm.v1.engine.detokenizer import IncrementalDetokenizer

from areal.engine.vllm_ext.internal_tokens import use_token_ids


def req(**params):
    return GenerateRequest.model_validate(
        dict(token_ids=[24, 25], sampling_params=dict(logprobs=0, **params))
    )


def test_text_and_explicit_fields_are_preserved():
    r = req()
    assert use_token_ids(r) and r.sampling_params.detokenize is False
    for r in [req(stop=["END"]), req(detokenize=True), req(detokenize=False), req(n=2)]:
        before = r.sampling_params.detokenize
        assert not use_token_ids(r) and r.sampling_params.detokenize == before
    r = req()
    r.stream = True
    assert not use_token_ids(r)


@pytest.mark.parametrize("terminate", [False, True])
def test_real_model_tokenizer_preserves_every_prefix_and_final_text(terminate):
    tok = AutoTokenizer.from_pretrained("/model", local_files_only=True)
    text = "Suppose x = 12. 求解 x + 9.\nTherefore, the answer is 21."
    ids = tok.encode(text, add_special_tokens=False)
    if terminate:
        ids.append(tok.eos_token_id)
    r = req()
    core = SimpleNamespace(
        sampling_params=r.sampling_params,
        prompt_token_ids=[24, 25],
        request_id="probe",
        prompt_embeds=None,
    )
    decoded = IncrementalDetokenizer.from_new_request(tok, core)
    plain = IncrementalDetokenizer.from_new_request(None, core)
    for i, token in enumerate(ids):
        final = terminate and i == len(ids) - 1
        assert decoded.update([token], final) is None
        assert plain.update([token], final) is None
        assert decoded.output_token_ids == plain.output_token_ids == ids[: i + 1]
    assert tok.decode(decoded.output_token_ids) == tok.decode(plain.output_token_ids)
