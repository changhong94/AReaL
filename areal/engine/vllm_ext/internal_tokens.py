# SPDX-License-Identifier: Apache-2.0

"""Avoid rendering transient text for internal token-ID-only RPC responses."""


def use_token_ids(request):
    p = request.sampling_params
    if (
        request.stream
        or request.is_sampling_param_provided("detokenize")
        or not p.detokenize
        or p.stop
        or getattr(p, "structured_outputs", None)
        or getattr(request, "content_parts", None)
        or not getattr(request, "token_ids", None)
        or p.n != 1
        or p.logprobs != 0
    ):
        return False
    # The AReaL token-in/token-out client consumes IDs and sampled logprobs.
    # Textual stop matching, explicit rendering and multimodal input stay native.
    p.detokenize = False
    return True
