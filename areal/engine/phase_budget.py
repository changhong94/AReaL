# SPDX-License-Identifier: Apache-2.0
"""Select a shared FSDP memory profile before training. All sizes are bytes."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MemoryProtection:
    resident: bool = False
    projection: bool = False

    @property
    def enabled(self):
        return self.resident or self.projection


def select_protection(actors, limits, inference_tp):
    """Estimate a subsequent backward with Adam state already materialized."""
    resident = projection = False
    for actor in actors:
        model = actor["fsdp_model_bytes"]
        inference = (model + inference_tp - 1) // inference_tp
        pools = actor["bytes"]
        occupancy = (
            pools["actor_weights"]
            + pools["actor_optimizer"]
            + actor["future_optimizer_bytes"]
            + actor["gradient_bytes"]
            + inference
            + limits["workspace"]
            + limits["margin"]
        )
        capacity = actor["total_bytes"]
        if limits["cap"] is not None:
            capacity = min(capacity, limits["cap"])
        resident |= occupancy > capacity
        projection |= actor["fsdp_logits_bytes"] > limits["margin"]
    return MemoryProtection(resident, projection)


def stage_limit(stage, status, limits):
    """Only incremental allocations belong here. Existing pools reduce free HBM."""
    available = status["free_bytes"]
    cap = limits["cap"]
    if cap is not None:
        available = min(available, cap - (status["total_bytes"] - available))
    if stage == "entry":
        growth = (
            status["restore_bytes"] + limits["workspace"] + status["gradient_bytes"]
        )
    elif stage == "forward_backward":
        growth = limits["workspace"] + status["missing_gradient_bytes"]
    elif stage == "optimizer":
        growth = status["future_optimizer_bytes"]
    elif stage == "publication":
        growth = status["publication_workspace_bytes"]
    else:
        raise ValueError(stage)
    return growth + limits["margin"], max(0, available)
