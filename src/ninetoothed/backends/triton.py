"""Triton backend implementation.

The backend lowerer is intentionally SSA-first.  It does not classify kernels
by operator family before emitting code; it delegates to the unified SSA
emitter, whose dispatch unit is a single SSA operation.
"""

import os
from typing import TYPE_CHECKING, Any, Mapping

from ninetoothed.backends.core import (
    Artifact,
    Backend,
    Capability,
    Target,
)
from ninetoothed.backends.emitters.triton import emit
from ninetoothed.compiler.layout import LayoutTransfer
from ninetoothed.compiler.passes import (
    Context,
    OptimizeSchedule,
    ScheduleCandidate,
)
from ninetoothed.ir import Kernel

if TYPE_CHECKING:
    from ninetoothed.compiler.passes import Registry


class TritonBackend(Backend):
    name = Target.TRITON
    supported_options = frozenset({"triton_group_size_m"})
    capability = Capability(
        name=name,
        emits_source=True,
        can_execute=True,
        requires_external_compiler=True,
        notes=(
            "Unified SSA backend; Triton source is generated from SSA operations.",
            "No source passthrough or kernel-specialized fallback is used.",
        ),
    )

    def emit(self, kernel: Kernel) -> Artifact:
        return emit(kernel)


class TritonOptimizeSchedule(OptimizeSchedule):
    name = "ssa.triton.optimize_schedule"
    supported_backends = (Target.TRITON,)

    def run(self, program, context):
        program = super().run(program, context)

        return _with_parallel_block_reductions(program, context)

    def lower_row_group(self, program, schedule, context):
        from ninetoothed.backends.triton_reductions import analyze_block_reductions

        return analyze_block_reductions(program, context, allow_row_vector=True) | {
            "mapping": "block-vector"
        }

    def schedule_candidates(
        self,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
        context: Context,
    ) -> tuple[ScheduleCandidate, ...]:
        if schedule.get("granularity") == "layout-transfer":
            transfer = schedule.get("layout_transfer")

            if not isinstance(transfer, LayoutTransfer) or not transfer.requires_tiling:
                return ()
            return (
                ScheduleCandidate(
                    name="transpose-16x16",
                    schedule={
                        "tile": {"block_m": 16, "block_n": 16},
                        "num_warps": 4,
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "default"),
                ),
                ScheduleCandidate(
                    name="transpose-32x32",
                    schedule={
                        "tile": {"block_m": 32, "block_n": 32},
                        "num_warps": 8,
                        "num_stages": 1,
                    },
                    tags=("layout-transfer", "throughput"),
                ),
            )

        del analysis

        if schedule.get("granularity") != "blocked-linalg":
            return ()

        candidates = (
            ScheduleCandidate(
                name="balanced",
                schedule={
                    "tile": {"block_m": 32, "block_n": 32, "block_k": 32},
                    "num_warps": 4,
                    "num_stages": 3,
                },
                tags=("default", "tensor-core"),
            ),
            ScheduleCandidate(
                name="small",
                schedule={
                    "tile": {"block_m": 16, "block_n": 16, "block_k": 32},
                    "num_warps": 4,
                    "num_stages": 2,
                },
                constraints={"max_m": 128, "max_n": 128, "max_k": 128},
                tags=("small-problem",),
            ),
            ScheduleCandidate(
                name="wide",
                schedule={
                    "tile": {"block_m": 64, "block_n": 64, "block_k": 32},
                    "num_warps": 8,
                    "num_stages": 3,
                },
                tags=("throughput",),
            ),
        )
        preference = dict(
            getattr(context.resolved_target.platform, "metadata", {}).get(
                "triton_gemm_preferred", {}
            )
        )

        if not preference:
            return candidates

        tile = {name: preference[name] for name in ("block_m", "block_n", "block_k")}

        if any(
            type(value) is not int or value < 16 or value % 16
            for value in tile.values()
        ):
            raise ValueError(
                "Preferred Triton GEMM tile dimensions must be 16-aligned integers."
            )
        return (
            ScheduleCandidate(
                name="platform-preferred",
                schedule={
                    "tile": tile,
                    "num_warps": preference.get("num_warps", 4),
                    "num_stages": preference.get("num_stages", 3),
                },
                tags=("platform-preferred", "tensor-core"),
            ),
            *candidates,
        )

    def optimization_policy(
        self,
        backend: Target,
        analysis: Mapping[str, Any],
        schedule: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        del backend
        granularity = str(schedule.get("granularity", "elementwise-grid"))

        if granularity == "exp-reduction-dot-region":
            return {
                "schedule": {"num_warps": 4, "num_stages": 2},
            }

        if granularity == "layout-transfer":
            defaults = {}

            if "num_warps" not in schedule:
                defaults["num_warps"] = 4

            if "num_stages" not in schedule:
                defaults["num_stages"] = 1

            return {"preserve_linalg": True, "schedule": defaults}

        if granularity == "blocked-linalg":
            preserve_linalg = bool(
                analysis.get("dot_supports_low_precision_intrinsic", False)
            )

            return {
                "preserve_linalg": preserve_linalg,
            }

        if granularity == "parallel-reduction":
            reduction = schedule.get("reduction", {})

            if reduction.get("mode") == "row-vector":
                return {"schedule": {"num_warps": (4, 8, 1), "num_stages": 1}}
            return {"schedule": {"num_warps": 4}}
        return {"schedule": {"num_warps": 4}}


#: Set to ``0`` to keep one program per row for meta row blocks.
PARALLEL_BLOCK_VARIABLE = "NINETOOTHED_PARALLEL_BLOCK_REDUCTIONS"


def _with_parallel_block_reductions(program, context):
    """Reduce a meta block of rows per program instead of one row per program.

    A row-vector reduction over ``x.tile((BLOCK, -1))`` keeps the arranged
    ``BLOCK`` rows as separate programs.  When the shared block legality and
    budget checks accept the ``(BLOCK, padded width)`` domain, the schedule
    switches to the block program, which reduces all rows of a tile at once.
    """
    from dataclasses import replace

    from ninetoothed.backends.triton_reductions import (
        analyze_block_reductions,
        parallel_block_rows,
    )

    if os.environ.get(PARALLEL_BLOCK_VARIABLE, "1") == "0":
        return program

    schedule = dict(program.metadata.get("schedule", {}))

    if schedule.get("granularity") != "parallel-reduction" or schedule.get(
        "block_reductions", {}
    ).get("enabled"):
        return program

    from ninetoothed.backends.triton_reductions import is_static_parallel_block

    if parallel_block_rows(schedule, context) is None and not is_static_parallel_block(
        schedule, context
    ):
        return program

    analysis = analyze_block_reductions(program, context, allow_row_vector=True)

    if not analysis["enabled"]:
        return program

    schedule["block_reductions"] = analysis

    return replace(program, metadata=dict(program.metadata) | {"schedule": schedule})


def register_ssa_passes(registry: "Registry") -> None:
    from ninetoothed.backends.registry import register_pass_bundle
    from ninetoothed.backends.triton_reductions import TritonBlockReductions
    from ninetoothed.backends.triton_singleton_dot import TritonSingletonDot

    register_pass_bundle(
        registry,
        backend=Target.TRITON,
        optimize_schedule=TritonOptimizeSchedule,
    )
    registry.register(TritonSingletonDot, tags=("optimization", "triton", "linalg"))
    registry.register(
        TritonBlockReductions, tags=("optimization", "triton", "reduction")
    )
