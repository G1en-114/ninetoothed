from dataclasses import replace

import pytest

import ninetoothed as nt
import ninetoothed.language as ntl
from ninetoothed.backends.ascendc import AscendCOptimizeSchedule
from ninetoothed.backends.emitters.ascendc import AscendCTarget
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest, lower
from ninetoothed.compiler.cache import compilation_cache_key
from ninetoothed.targets import (
    PlatformProfile,
    PlatformRegistry,
    resolve_target_context,
)
from tests._native_backend_cases import (
    _arrangement,
    _entropy,
    _loop_arrangement,
    _loop_matmul,
    _row_arrangement,
)
from tests.test_ascendc_backend import _atomic, _increment


@pytest.fixture(autouse=True)
def clear_block_override(monkeypatch):
    monkeypatch.delenv("NINETOOTHED_ASCENDC_MAX_BLOCKS", raising=False)


def _lower(
    arrangement=_arrangement, application=_increment, shapes=((257,), (257,)), **options
):
    return lower(
        arrangement,
        application,
        tuple(
            nt.Tensor(shape=shape, dtype=nt.float32, name=f"param_{index}")
            for index, shape in enumerate(shapes)
        ),
        backend="ascendc",
        **options,
    )


@pytest.mark.parametrize(
    "platform", ("generic", "ascend-910b2c", "ascend-910b3", "ascend-910b4")
)
def test_profile_default_and_explicit_one(platform):
    default = _lower(platform=platform)
    serial = _lower(platform=platform, max_blocks=1)
    expected = 1 if platform == "generic" else 40
    assert default.metadata["ascendc_execution"]["max_blocks"] == expected

    if expected == 1:
        assert default.primary_source == serial.primary_source
    else:
        assert "#define NT_ASCENDC_MAX_BLOCKS 40" in default.primary_source
        assert "<<<(uint32_t)nt_blocks, nullptr," in default.primary_source

    assert "<<<1, nullptr," in serial.primary_source
    assert "GetBlockIdx()!=0 || GetSubBlockIdx()!=0" in serial.primary_source
    assert "NT_ASCENDC_MAX_BLOCKS" not in serial.primary_source
    assert serial.metadata["ascendc_execution"] == {
        "physical_blocks": 1,
        "max_blocks": 1,
        "partition": "none",
        "parallel_guard": "false",
        "parallel_rejection": None,
        "scalar_executor": "block-zero/subblock-zero",
        "parallel_scalar_stores": False,
    }


@pytest.mark.parametrize("platform", ("ascend-910b2c", "ascend-910b3", "ascend-910b4"))
def test_profile_default_can_be_overridden_by_environment(platform, monkeypatch):
    monkeypatch.setenv("NINETOOTHED_ASCENDC_MAX_BLOCKS", "1")
    assert _lower(platform=platform).metadata["ascendc_execution"]["max_blocks"] == 1
    assert (
        _lower(platform=platform, max_blocks=7).metadata["ascendc_execution"][
            "max_blocks"
        ]
        == 7
    )


def test_multicore_launch_and_fallback_share_contiguous_ranges():
    artifact = _lower(max_blocks=8)
    source = artifact.primary_source
    execution = artifact.metadata["ascendc_execution"]
    assert "#define NT_ASCENDC_MAX_BLOCKS 8" in source
    assert "GetBlockNum()" in source
    assert "GetBlockIdx()!=0 ||" not in source
    assert "GetSubBlockIdx()" not in source
    assert "if (!nt_parallel && nt_block != 0) return;" in source
    assert "if (nt_blocks > nt_outer_total) nt_blocks = nt_outer_total;" in source
    assert "<<<(uint32_t)nt_blocks, nullptr," in source
    assert "<<<1, nullptr," not in source
    assert "nt_begin * nt_inner_total" in source
    assert "nt_end * nt_inner_total" in source
    assert execution["physical_blocks"] == "min(max_blocks, outer_tiles)"
    assert execution["max_blocks"] == 8
    assert execution["partition"] == "contiguous-outer-tiles"
    assert execution["scalar_executor"] == "per-block-outer-tile-range"
    assert execution["parallel_scalar_stores"]
    assert execution["parallel_rejection"] is None
    assert execution["parallel_guard"] in source
    assert "(uintptr_t)x" in execution["parallel_guard"]
    assert "(uintptr_t)out" in execution["parallel_guard"]


@pytest.mark.parametrize(
    ("arrangement", "application", "shapes"),
    (
        (_loop_arrangement, _loop_matmul, ((16, 16),) * 4),
        (_row_arrangement, _entropy, ((8, 32), (8,))),
    ),
)
def test_scalar_tiles_and_reduction_fallback_keep_each_tile_on_one_block(
    arrangement, application, shapes
):
    serial = _lower(arrangement, application, shapes)
    artifact = _lower(arrangement, application, shapes, max_blocks=8)
    source = artifact.primary_source
    guard = serial.metadata["ascendc_scalar_tile_storage"]["nonoverlap_guard"]
    assert artifact.metadata["ascendc_execution"]["parallel_guard"] == guard
    assert f"if ({guard})" in source
    assert (
        "for (int64_t nt_scalar_task=nt_begin; nt_scalar_task<nt_end; ++nt_scalar_task)"
        in source
    )
    assert "nt_outer_index = (int64_t)((int64_t)nt_scalar_task)" in source
    assert "nt_begin * nt_inner_total" in source
    assert "nt_end * nt_inner_total" in source
    assert artifact.metadata["ascendc_execution"]["parallel_rejection"] is None


def _expand_output(x, out):
    return x.tile((1,)), out.tile((1,)).unsqueeze(0).expand((4, -1))


def _overlapping_output(x, out):
    return x.tile((4,)), out.tile((4,), strides=(2,))


def _scatter(x, out):
    out.source[x.to(ntl.int32)] = x


def _read_output_indirectly(x, out):
    out = out.source[x.to(ntl.int32)] + 1  # noqa: F841


def _tile_four(x, out):
    return x.tile((4,)), out.tile((4,))


def _read_input_pointer(x, out):
    out = x + ntl.load(x.source.data_ptr())  # noqa: F841


def test_input_pointer_load_uses_disjoint_runtime_guard():
    artifact = _lower(
        _tile_four, _read_input_pointer, shapes=((8,), (8,)), max_blocks=8
    )
    execution = artifact.metadata["ascendc_execution"]
    assert execution["parallel_rejection"] is None
    assert "(uintptr_t)x" in execution["parallel_guard"]
    assert "(uintptr_t)out" in execution["parallel_guard"]


def _reorder_outer_tiles(x, out):
    return tuple(tensor.tile((2, 4)).permute((1, 0)).flatten() for tensor in (x, out))


def test_one_to_one_outer_tile_transforms_are_eligible():
    artifact = _lower(_reorder_outer_tiles, shapes=((8, 16), (8, 16)), max_blocks=8)
    assert artifact.metadata["ascendc_execution"]["parallel_rejection"] is None
    assert "<<<(uint32_t)nt_blocks, nullptr," in artifact.primary_source


@pytest.mark.parametrize(
    ("arrangement", "application", "reason"),
    (
        (_expand_output, _increment, "output-tiles-may-overlap"),
        (_overlapping_output, _increment, "output-tiles-may-overlap"),
        (_arrangement, _scatter, "output-tiles-may-overlap"),
        (_arrangement, _read_output_indirectly, "output-read-indirectly"),
    ),
)
def test_unsafe_output_access_uses_serial_source(arrangement, application, reason):
    serial = _lower(arrangement, application)
    opted_in = _lower(arrangement, application, max_blocks=8)
    assert opted_in.primary_source == serial.primary_source
    assert "GetBlockIdx()!=0 || GetSubBlockIdx()!=0" in opted_in.primary_source
    assert opted_in.metadata["ascendc_execution"]["parallel_rejection"] == reason


def test_atomics_still_rejected_with_multicore():
    with pytest.raises(ValueError, match="atomic updates"):
        _lower(application=_atomic, max_blocks=8)


def _grouped_rows(x, out):
    return x.tile((4, 8)), out.tile((4,))


def _sum_rows(x, out):
    out = ntl.sum(x, axis=1)  # noqa: F841


def test_body_with_physical_block_id_is_not_repartitioned(monkeypatch):
    monkeypatch.setattr(
        AscendCOptimizeSchedule,
        "lower_row_group",
        lambda self, program, schedule, context: {"mapping": "scalar-tile"},
    )
    artifact = _lower(
        _grouped_rows,
        _sum_rows,
        ((16, 8), (16,)),
        max_blocks=8,
        pass_options={
            AscendCOptimizeSchedule.name: {
                "schedule": {
                    "row_group": {"enabled": True, "rows": 2, "groups_per_tile": 2}
                }
            }
        },
    )
    assert artifact.primary_source.count("GetBlockIdx()") > 1
    assert "<<<1, nullptr," in artifact.primary_source
    assert (
        artifact.metadata["ascendc_execution"]["parallel_rejection"]
        == "body-uses-block-index"
    )


def test_irregular_fallback_total_is_rejected(monkeypatch):
    schedule_context = AscendCTarget.schedule_context

    def mismatched_total(self, context):
        return replace(schedule_context(self, context), total="3")

    monkeypatch.setattr(AscendCTarget, "schedule_context", mismatched_total)
    artifact = _lower(max_blocks=8)
    assert (
        artifact.metadata["ascendc_execution"]["parallel_rejection"]
        == "total-not-outer-multiple"
    )
    assert "<<<1, nullptr," in artifact.primary_source


def test_unavailable_runtime_memory_guard_rejects_parallelism():
    artifact = _lower(
        _tile_four, shapes=((8,), (nt.Symbol("extent") + 1,)), max_blocks=8
    )
    assert (
        artifact.metadata["ascendc_execution"]["parallel_rejection"]
        == "no-runtime-guard"
    )
    assert "<<<1, nullptr," in artifact.primary_source


def test_empty_outer_domain_guards_division_and_launches_at_least_one_block():
    artifact = _lower(shapes=((0,), (0,)), max_blocks=8)
    source = artifact.primary_source
    assert "const int64_t nt_outer_total = (int64_t)(0);" in source
    assert "nt_blocks > 1 && nt_outer_total > 0" in source
    assert "nt_inner_total = nt_outer_total > 0 ?" in source
    assert "/ nt_outer_total : 0;" in source
    assert "if (nt_blocks < 1) nt_blocks = 1;" in source


@pytest.mark.parametrize("invalid", (0, -1, True, 2.5, "4", None, 2**32))
def test_max_blocks_requires_a_positive_launch_integer(invalid):
    with pytest.raises(ValueError, match="max_blocks.*positive"):
        _lower(max_blocks=invalid)


def test_max_blocks_is_included_in_cache_keys_even_for_serial_fallback():
    def compile_with(blocks):
        return DEFAULT_COMPILER.compile(
            CompileRequest(
                arrangement=_overlapping_output,
                application=_increment,
                tensors=(nt.Tensor(1, name="input"), nt.Tensor(1, name="output")),
                backend="ascendc",
                backend_options={"max_blocks": blocks},
            )
        )

    small, large = compile_with(4), compile_with(8)
    assert small.artifact.primary_source == large.artifact.primary_source
    assert compilation_cache_key(small, toolchain={}) != compilation_cache_key(
        large, toolchain={}
    )


def test_block_option_precedence_and_environment_validation(monkeypatch):
    registry = PlatformRegistry()
    profile = PlatformProfile(
        name="ascendc-custom",
        backend_modes={"ascendc": frozenset({"jit"})},
        metadata={"ascendc_max_blocks": 4},
    )
    registry.register(profile)

    def resolve(backend, *, platform=None, compute_arch=None):
        return resolve_target_context(
            backend, platform=platform, compute_arch=compute_arch, registry=registry
        )

    monkeypatch.setattr("ninetoothed.compiler.driver.resolve_compile_target", resolve)
    assert (
        _lower(platform=profile.name).metadata["ascendc_execution"]["max_blocks"] == 4
    )
    monkeypatch.setenv("NINETOOTHED_ASCENDC_MAX_BLOCKS", "7")
    assert (
        _lower(platform=profile.name).metadata["ascendc_execution"]["max_blocks"] == 7
    )
    assert (
        _lower(platform=profile.name, max_blocks=2).metadata["ascendc_execution"][
            "max_blocks"
        ]
        == 2
    )
    monkeypatch.setenv("NINETOOTHED_ASCENDC_MAX_BLOCKS", "2.5")

    with pytest.raises(ValueError, match="NINETOOTHED_ASCENDC_MAX_BLOCKS.*positive"):
        _lower(platform=profile.name)

    assert (
        _lower(platform=profile.name, max_blocks=1).metadata["ascendc_execution"][
            "max_blocks"
        ]
        == 1
    )
