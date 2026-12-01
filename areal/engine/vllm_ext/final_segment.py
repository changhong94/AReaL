# SPDX-License-Identifier: Apache-2.0

"""Select native final-only delivery for a routed, non-streaming answer."""

from vllm.sampling_params import RequestOutputKind


def use_final_delivery(request):
    if (
        request.stream
        or request.is_sampling_param_provided("output_kind")
        or request.sampling_params.output_kind != RequestOutputKind.CUMULATIVE
    ):
        return False
    request.sampling_params.output_kind = RequestOutputKind.FINAL_ONLY
    return True
