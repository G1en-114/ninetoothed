"""Unit-row reductions are recompiled as multi-row block programs."""

from types import SimpleNamespace

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.cache import compilation_cache_key
from ninetoothed.compiler.row_coarsening import (
    ELEMENTS_VARIABLE,
    ENVIRONMENT_VARIABLE,
    MAX_ROWS,
    MAX_ROWS_VARIABLE,
    PROFILE_KEY,
    TARGET_ELEMENTS,
    coarsening_parameters,
)
from tests.utils import get_available_devices


def _rows_arrangement(x, out, width):
    return x.tile((1, width.value)), out.tile((1, width.value)), width


def _per_row_arrangement(x, out, width):
    return x.tile((1, width.value)), out.tile((1,)), width


def _keepdim_arrangement(x, out, width):
    return x.tile((1, width.value)), out.tile((1, 1)), width


def _full_row_arrangement(x, out):
    return x.tile((1, -1)), out.tile((1, -1))


def _softmax(x, out, width):
    numerator = ntl.exp(x - ntl.max(x, axis=1)[:, None])
    out = numerator / ntl.sum(numerator, axis=1)[:, None]  # noqa: F841


def _row_sum(x, out, width):
    out = ntl.sum(x, axis=1)  # noqa: F841


def _row_sum_keepdim(x, out, width):
    out = ntl.sum(x, axis=1)[:, None]  # noqa: F841


def _row_abs_sum(x, out, width):
    out = ntl.sum(ntl.where(x < 0.0, 0.0 - x, x), axis=1)  # noqa: F841


def _sum_with_tile_height(x, out, width):
    out = ntl.sum(x, axis=1) + x.shape[0]  # noqa: F841


def _dynamic_softmax(x, out):
    numerator = ntl.exp(x - ntl.max(x, axis=1)[:, None])
    out = numerator / ntl.sum(numerator, axis=1)[:, None]  # noqa: F841


def _width(value):
    return Tensor(0, constexpr=True, value=value, name="width")


def _cases(width):
    return {
        "softmax": (_rows_arrangement, _softmax, (Tensor(2), Tensor(2), _width(width))),
        "row_sum": (
            _per_row_arrangement,
            _row_sum,
            (Tensor(2), Tensor(1), _width(width)),
        ),
        "row_sum_keepdim": (
            _keepdim_arrangement,
            _row_sum_keepdim,
            (Tensor(2), Tensor(2), _width(width)),
        ),
        "row_abs_sum": (
            _per_row_arrangement,
            _row_abs_sum,
            (Tensor(2), Tensor(1), _width(width)),
        ),
    }


def _compile(arrangement, application, tensors):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            max_num_configs=1,
            kernel_name="row_coarsening",
        )
    )


CASES = ("softmax", "row_sum", "row_sum_keepdim", "row_abs_sum")


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(("width", "rows"), ((8, 64), (16, 64), (32, 32), (64, 16)))
def test_unit_row_reductions_are_coarsened(case, width, rows):
    metadata = _compile(*_cases(width)[case]).artifact.metadata

    assert metadata.get("row_coarsening") == {"rows": rows}
    assert metadata["program_mode"]["block"]
    assert metadata["ssa_schedule"]["row_group"]["enabled"]


def test_ineligible_kernels_keep_their_schedule(monkeypatch):
    # A dynamic row extent cannot form a bounded block.
    dynamic = _compile(_full_row_arrangement, _dynamic_softmax, (Tensor(2), Tensor(2)))
    assert "row_coarsening" not in dynamic.artifact.metadata

    # Rows wider than the element budget stay one row per program.
    wide = _compile(*_cases(2048)["softmax"])
    assert "row_coarsening" not in wide.artifact.metadata

    monkeypatch.setenv(ENVIRONMENT_VARIABLE, "0")
    disabled = _compile(*_cases(16)["softmax"])
    assert "row_coarsening" not in disabled.artifact.metadata
    assert disabled.artifact.metadata["program_mode"]["vector"]


@pytest.mark.parametrize("device", get_available_devices())
def test_coarsening_preserves_observable_tile_height(device):
    tensors = (Tensor(2), Tensor(1), _width(16))
    compilation = _compile(_per_row_arrangement, _sum_with_tile_height, tensors)
    assert "row_coarsening" not in compilation.artifact.metadata

    x = torch.ones((65, 16), device=device)
    out = torch.empty_like(x[:, 0])
    DEFAULT_COMPILER.materialize(compilation)(x, out, 16)
    torch.testing.assert_close(out, x.sum(dim=1) + 1)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("rows", (64, 65))
def test_coarsening_preserves_flat_program_order(device, rows):
    compilation = _compile(*_cases(16)["row_sum"])
    assert compilation.artifact.metadata["row_coarsening"] == {"rows": 64}
    kernel = DEFAULT_COMPILER.materialize(compilation)

    x = torch.arange(rows * 32, device=device, dtype=torch.float32).reshape(rows, 32)
    out = torch.full((rows * 2,), float("nan"), device=device)
    kernel(x, out, 16)
    torch.testing.assert_close(out, x.reshape(-1, 16).sum(dim=1))

    x = x[:, :16]

    with pytest.raises(ValueError, match="domains do not match"):
        kernel(x, out[: rows - 1], 16)

    out = out[:rows]
    kernel(x, out, 16)
    torch.testing.assert_close(out, x.sum(dim=1))


def _target(**settings):
    metadata = {PROFILE_KEY: settings} if settings else {}

    return SimpleNamespace(platform=SimpleNamespace(metadata=metadata))


def test_platform_profiles_tune_or_disable_coarsening(monkeypatch):
    monkeypatch.delenv(ELEMENTS_VARIABLE, raising=False)
    monkeypatch.delenv(MAX_ROWS_VARIABLE, raising=False)

    assert coarsening_parameters(_target()) == (TARGET_ELEMENTS, MAX_ROWS)
    assert coarsening_parameters(_target(target_elements=512, max_rows=16)) == (
        512,
        16,
    )
    assert coarsening_parameters(_target(enabled=False)) is None

    monkeypatch.setenv(ELEMENTS_VARIABLE, "256")
    assert coarsening_parameters(_target(target_elements=512)) == (256, MAX_ROWS)

    monkeypatch.setenv(MAX_ROWS_VARIABLE, "24")

    with pytest.raises(ValueError, match="power of two"):
        coarsening_parameters(_target())


@pytest.mark.parametrize("value", (True, 16.5, "1.5"))
def test_platform_profiles_reject_non_integer_coarsening_sizes(monkeypatch, value):
    monkeypatch.delenv(ELEMENTS_VARIABLE, raising=False)

    with pytest.raises(ValueError, match="target_elements.*positive power of two"):
        coarsening_parameters(_target(target_elements=value))


def test_coarsening_sizes_distinguish_compiled_artifacts(monkeypatch):
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, "1")
    monkeypatch.setenv(ELEMENTS_VARIABLE, "256")
    monkeypatch.setenv(MAX_ROWS_VARIABLE, "8")
    request = CompileRequest(
        arrangement=_per_row_arrangement,
        application=_row_sum,
        tensors=(Tensor(2), Tensor(1), _width(16)),
        backend="triton",
        kernel_name="row_coarsening_cache",
    )
    first = DEFAULT_COMPILER.compile(request)
    monkeypatch.setenv(MAX_ROWS_VARIABLE, "16")
    second = DEFAULT_COMPILER.compile(request)

    assert first.artifact.metadata["row_coarsening"]["rows"] == 8
    assert second.artifact.metadata["row_coarsening"]["rows"] == 16
    assert compilation_cache_key(first, toolchain={}) != compilation_cache_key(
        second, toolchain={}
    )


def test_environment_sizes_change_the_rows(monkeypatch):
    monkeypatch.setenv(ELEMENTS_VARIABLE, "256")
    monkeypatch.setenv(MAX_ROWS_VARIABLE, "8")

    assert _compile(*_cases(16)["row_sum"]).artifact.metadata["row_coarsening"] == {
        "rows": 8
    }
    assert _compile(*_cases(64)["row_sum"]).artifact.metadata["row_coarsening"] == {
        "rows": 4
    }


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("rows", (1, 63, 64, 1000))
@pytest.mark.parametrize("case", CASES)
def test_coarsened_kernels_match_torch(device, dtype, rows, case):
    width = 16
    arrangement, application, tensors = _cases(width)[case]
    kernel = ninetoothed.make(
        arrangement,
        application,
        tensors,
        max_num_configs=1,
        kernel_name=f"row_coarsening_{case}",
    )
    x = torch.randn((rows, width), device=device, dtype=dtype)

    if case == "softmax":
        out = torch.full_like(x, float("nan"))
        expected = torch.softmax(x.float(), dim=1).to(dtype)
    elif case == "row_sum_keepdim":
        out = torch.full((rows, 1), float("nan"), device=device, dtype=dtype)
        expected = x.sum(dim=1, keepdim=True)
    elif case == "row_abs_sum":
        out = torch.full((rows,), float("nan"), device=device, dtype=dtype)
        expected = x.abs().sum(dim=1)
    else:
        out = torch.full((rows,), float("nan"), device=device, dtype=dtype)
        expected = x.sum(dim=1)

    kernel(x, out, width)

    tolerance = {} if dtype == torch.float32 else {"atol": 1e-2, "rtol": 1e-2}
    torch.testing.assert_close(out, expected, **tolerance)
