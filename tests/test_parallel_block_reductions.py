"""Row-vector reductions over a meta block of rows run as block programs."""

import functools

import pytest
import torch
import triton.runtime.jit as jit

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size
from ninetoothed.backends.core import Target
from ninetoothed.backends.triton import PARALLEL_BLOCK_VARIABLE
from ninetoothed.backends.triton_reductions import (
    MAX_PARALLEL_BLOCK_ELEMENTS,
    PARALLEL_BLOCK_PROFILE_KEY,
)
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.targets import (
    PlatformProfile,
    create_default_platform_registry,
    resolve_target_context,
)
from tests.utils import get_available_devices

BLOCK = block_size()


def _rows(x, out):
    return x.tile((BLOCK, -1)), out.tile((BLOCK,))


def _folded_rows(x, out):
    return x.flatten(end_dim=2).tile((BLOCK, -1)), out.flatten().tile((BLOCK,))


def _full_rows(x, out):
    return x.tile((BLOCK, -1)), out.tile((BLOCK, -1))


def _row_sum(x, out):
    out = ntl.sum(x, axis=1)  # noqa: F841


def _row_max(x, out):
    out = ntl.max(x, axis=1)  # noqa: F841


def _row_min(x, out):
    out = ntl.min(x, axis=1)  # noqa: F841


def _row_sum_of_squares(x, out):
    out = ntl.sum(x * x, axis=1)  # noqa: F841


def _row_log_sum_exp(x, out):
    maximum = ntl.max(x, axis=1)
    out = maximum + ntl.log(ntl.sum(ntl.exp(x - maximum[:, None]), axis=1))  # noqa: F841


def _row_softmax(x, out):
    numerator = ntl.exp(x - ntl.max(x, axis=1)[:, None])
    out = numerator / ntl.sum(numerator, axis=1)[:, None]  # noqa: F841


APPLICATIONS = {
    "sum": (_row_sum, lambda x: x.float().sum(dim=1)),
    "max": (_row_max, lambda x: x.float().amax(dim=1)),
    "min": (_row_min, lambda x: x.float().amin(dim=1)),
    "sumsq": (_row_sum_of_squares, lambda x: (x.float() * x.float()).sum(dim=1)),
}


def _tensors(width, ndim=2):
    shape = (None,) * (ndim - 1) + (width,)

    return Tensor(shape=shape), Tensor(ndim - 1)


def _compile(arrangement, application, tensors, platform="generic"):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            platform=platform,
            kernel_name="parallel_block_reduction",
        )
    )


def _schedule(compilation):
    metadata = compilation.artifact.metadata

    return metadata["ssa_schedule"], {
        mode for mode, enabled in metadata["program_mode"].items() if enabled
    }


def _make(arrangement, application, tensors, max_num_configs=2):
    # Two candidates keep the matrix fast; one test tunes over all of them.
    return ninetoothed.make(
        arrangement,
        application,
        tensors,
        kernel_name="parallel_block_reduction",
        max_num_configs=max_num_configs,
    )


@functools.cache
def _kernel(case, width):
    return _make(_rows, APPLICATIONS[case][0], _tensors(width))


@pytest.mark.parametrize("width", (3, 4, 5, 7, 8))
@pytest.mark.parametrize("case", APPLICATIONS)
def test_meta_row_blocks_become_block_programs(width, case):
    schedule, modes = _schedule(_compile(_rows, APPLICATIONS[case][0], _tensors(width)))
    block = schedule["block_reductions"]

    assert modes == {"block"}
    assert block["enabled"]
    assert block["parallel_block"]["width"] == width
    assert block["parallel_block"]["padded_width"] == 1 << (width - 1).bit_length()
    assert block["parallel_block"]["max_rows"] == 1024


@pytest.mark.parametrize("width", (5, 7))
def test_padded_columns_are_masked_with_the_reduction_identity(width):
    compilation = _compile(_rows, _row_max, _tensors(width))
    source = compilation.artifact.primary_source
    padded = 1 << (width - 1).bit_length()
    launch = source.split("def launch_")[1]

    assert f"tl.arange(0, {width})" not in source
    assert f"tl.arange(0, {padded})[None, :] < {width}" in source
    assert "_nt_reduction_identity" in source
    assert " or " not in source.split("def launch_")[0]
    # One program per row block, not one per row.
    grid = next(line for line in launch.splitlines() if "grid =" in line)
    assert not grid.rstrip().rstrip(",)").endswith("BLOCK_SIZE_0")


def test_ineligible_kernels_keep_the_row_vector_schedule(monkeypatch):
    # A symbolic width cannot form a bounded block.
    _, modes = _schedule(_compile(_rows, _row_sum, (Tensor(2), Tensor(1))))
    assert modes == {"vector"}

    # A padded width cannot be reshaped by views.
    schedule, modes = _schedule(_compile(_rows, _row_log_sum_exp, _tensors(5)))
    assert modes == {"vector"}

    # Padded columns of a stored row would alias the next row.
    schedule, modes = _schedule(
        _compile(_full_rows, _row_softmax, (Tensor(shape=(None, 5)),) * 2)
    )
    assert modes == {"vector"}

    # Even the smallest row block (32 rows) of a width padded to 512
    # exceeds the element budget.
    _, modes = _schedule(_compile(_rows, _row_sum, _tensors(300)))
    assert modes == {"vector"}

    monkeypatch.setenv(PARALLEL_BLOCK_VARIABLE, "0")
    _, modes = _schedule(_compile(_rows, _row_sum, _tensors(4)))
    assert modes == {"vector"}


def test_wide_rows_cap_the_row_block_instead_of_rejecting():
    # A width of 33 pads to 64 columns; 8192 elements leave 128 rows.
    compilation = _compile(_rows, _row_sum, _tensors(33))
    block, candidates = _row_candidates(compilation)

    assert block["max_rows"] == 128
    assert max(candidates) == 128


def test_unpadded_views_are_allowed():
    _, modes = _schedule(_compile(_rows, _row_log_sum_exp, _tensors(4)))

    assert modes == {"block"}


def _input(case, rows, width, dtype, device, *, strided=False):
    columns = width * 2 if strided else width
    x = torch.randn((rows, columns), device=device, dtype=torch.float32)

    if case == "max":
        # All-negative rows catch padding filled with zero instead of -inf.
        x = -x.abs() - 1
    elif case == "min":
        x = x.abs() + 1

    x = x.to(dtype)

    return x[:, ::2] if strided else x


def _tolerance(dtype, width):
    if dtype == torch.float16:
        return {"atol": 1e-2 * width, "rtol": 1e-2}

    return {"atol": 1e-5, "rtol": 1e-5}


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("rows", (1, 3, 17, 65, 1000))
@pytest.mark.parametrize("width", (3, 4, 5, 7))
@pytest.mark.parametrize("case", APPLICATIONS)
def test_block_reductions_match_torch(device, dtype, rows, width, case):
    reference = APPLICATIONS[case][1]
    kernel = _kernel(case, width)
    x = _input(case, rows, width, dtype, device)
    out = torch.full((rows,), float("nan"), device=device, dtype=dtype)

    kernel(x, out)

    torch.testing.assert_close(
        out.float(), reference(x), **_tolerance(dtype, width), equal_nan=False
    )


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("width", (4, 5))
@pytest.mark.parametrize("case", ("sum", "max"))
def test_strided_inputs_match_torch(device, width, case):
    reference = APPLICATIONS[case][1]
    kernel = _kernel(case, width)
    x = _input(case, 67, width, torch.float32, device, strided=True)
    out = torch.full((67,), float("nan"), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, reference(x), **_tolerance(torch.float32, width))


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("width", (4, 5))
def test_folded_inputs_match_torch(device, width):
    kernel = _make(_folded_rows, _row_max, _tensors(width, ndim=3))
    x = -torch.rand((5, 13, width), device=device) - 1
    out = torch.full((5, 13), float("nan"), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, x.amax(dim=2))


@pytest.mark.parametrize("device", get_available_devices())
def test_launches_one_program_per_row_block(device, monkeypatch):
    grids = []
    original = jit.JITFunction.run

    def run(self, *args, grid, **kwargs):
        grids.append(grid(kwargs) if callable(grid) else grid)

        return original(self, *args, grid=grid, **kwargs)

    monkeypatch.setattr(jit.JITFunction, "run", run)
    kernel = _make(_rows, _row_sum, _tensors(5), max_num_configs=None)
    x = torch.randn((4096, 5), device=device)
    out = torch.empty((4096,), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, x.sum(dim=1), atol=1e-5, rtol=1e-5)
    # Every tuning candidate covers at least 32 rows per program.
    assert grids and all(int(grid[0]) <= 4096 // 32 for grid in grids)


@pytest.fixture
def budget_profile(monkeypatch):
    """Register a CUDA Triton profile with a given row block budget."""
    registry = create_default_platform_registry()

    def register(max_elements):
        name = f"row-block-budget-{max_elements}"
        registry.register(
            PlatformProfile(
                name=name,
                device_types=("cuda",),
                backend_modes={Target.TRITON.value: frozenset({"jit"})},
                metadata={PARALLEL_BLOCK_PROFILE_KEY: max_elements},
            )
        )

        return name

    def resolve(backend, *, platform=None, compute_arch=None):
        return resolve_target_context(
            backend, platform=platform, compute_arch=compute_arch, registry=registry
        )

    monkeypatch.setattr(
        "ninetoothed.compiler.driver.resolve_compile_target",
        resolve,
    )

    return register


def _row_candidates(compilation):
    block = compilation.artifact.metadata["ssa_schedule"]["block_reductions"]
    rows = block["parallel_block"]["rows"]

    return block["parallel_block"], sorted(
        dict(candidate.get("meta_parameters", {}))[rows]
        for candidate in compilation.launch_plan.tuning_candidates
    )


@pytest.mark.parametrize(("width", "max_rows"), ((4, 512), (5, 256), (8, 256)))
@pytest.mark.parametrize("platform", ("ascend-910b3", "ascend-910b4"))
def test_ascend_budget_caps_row_blocks_instead_of_rejecting(platform, width, max_rows):
    compilation = _compile(_rows, _row_sum, _tensors(width), platform=platform)
    schedule, modes = _schedule(compilation)
    block, candidates = _row_candidates(compilation)

    assert modes == {"block"}
    assert block["max_elements"] == 2048
    assert block["max_rows"] == max_rows
    assert candidates
    assert all(rows * block["padded_width"] <= 2048 for rows in candidates)
    assert compilation.kernel.metadata["meta_defaults"][block["rows"]] <= max_rows


@pytest.mark.parametrize("platform", ("generic", "nvidia-a100", "metax-c550"))
def test_other_profiles_keep_the_default_budget(platform):
    compilation = _compile(_rows, _row_sum, _tensors(5), platform=platform)
    block, _ = _row_candidates(compilation)

    assert block["max_elements"] == MAX_PARALLEL_BLOCK_ELEMENTS == 8192
    assert block["max_rows"] == 1024


def test_budget_cuts_every_tuning_candidate(budget_profile):
    platform = budget_profile(2048)
    compilation = _compile(_rows, _row_max, _tensors(5), platform=platform)
    block, candidates = _row_candidates(compilation)

    assert block["max_rows"] == 256
    assert candidates and max(candidates) == 256
    assert all(rows * 8 <= 2048 for rows in candidates)


def test_budget_below_the_smallest_block_keeps_the_row_schedule(budget_profile):
    # A budget of 64 elements fits 8 rows of width 8, under the 32-row bound.
    platform = budget_profile(64)
    _, modes = _schedule(_compile(_rows, _row_sum, _tensors(5), platform=platform))

    assert modes == {"vector"}


@pytest.mark.parametrize("value", (0, -1, True, 2048.0))
def test_invalid_budgets_are_rejected(budget_profile, value):
    platform = budget_profile(value)

    with pytest.raises(ValueError, match=PARALLEL_BLOCK_PROFILE_KEY):
        _compile(_rows, _row_sum, _tensors(5), platform=platform)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("width", (4, 5))
def test_capped_row_blocks_match_torch(device, width, budget_profile):
    platform = budget_profile(256)
    kernel = ninetoothed.make(
        _rows,
        _row_max,
        _tensors(width),
        kernel_name="parallel_block_budget",
        platform=platform,
    )
    x = -torch.rand((1000, width), device=device) - 1
    out = torch.full((1000,), float("nan"), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, x.amax(dim=1))


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("case", ("sum", "max"))
@pytest.mark.parametrize("width", (33, 100))
def test_capped_wide_rows_match_torch(device, case, width):
    application, reference = APPLICATIONS[case]
    kernel = _make(_rows, application, _tensors(width), max_num_configs=None)
    x = _input(case, 517, width, torch.float32, device)
    out = torch.full((517,), float("nan"), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, reference(x), atol=1e-4, rtol=1e-5)
