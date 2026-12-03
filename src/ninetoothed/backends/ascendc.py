"""AscendC scalar SSA task execution with optional outer-tile partitioning."""

from ninetoothed.backends.core import Backend, Capability, Target
from ninetoothed.backends.emitters.ascendc import emit
from ninetoothed.backends.toolchain import normalize_ascendc_arch
from ninetoothed.compiler.passes import OptimizeSchedule


class AscendCBackend(Backend):
    name = Target.ASCENDC
    supported_options = frozenset({"arch", "max_blocks"})
    capability = Capability(
        name=name,
        emits_source=True,
        can_execute=True,
        requires_external_compiler=True,
        notes=(
            "Scalar SSA tasks compiled by local CCEC and launched on the current NPU stream; atomic updates are rejected.",
        ),
    )

    def normalize_options(self, options):
        result = dict(super().normalize_options(options))
        result["arch"] = normalize_ascendc_arch(result.get("arch", "native"))
        max_blocks = result.get("max_blocks", 1)

        if type(max_blocks) is not int or not 1 <= max_blocks <= 2**32 - 1:
            raise ValueError("AscendC `max_blocks` must be a positive uint32 integer.")

        result["max_blocks"] = max_blocks

        return result

    def emit(self, kernel):
        return emit(kernel)


class AscendCOptimizeSchedule(OptimizeSchedule):
    name = "ssa.ascendc.optimize_schedule"
    supported_backends = (Target.ASCENDC,)

    def optimization_policy(self, backend, analysis, schedule):
        return {}


def register_ssa_passes(registry):
    from ninetoothed.backends.registry import register_pass_bundle

    register_pass_bundle(
        registry, backend=Target.ASCENDC, optimize_schedule=AscendCOptimizeSchedule
    )
