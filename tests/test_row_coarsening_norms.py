"""Row coarsening of normalizations with residual inputs and broadcast weights."""

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.backends.materializers.triton import (
    _RowProgramDomainMismatch,
    _runtime_vector_validator,
)
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.row_coarsening import ENVIRONMENT_VARIABLE
from tests.utils import get_available_devices

EPS = 1e-5


def _rms_arrangement(x, weight, out, width):
    weight = weight[None, :].expand((x.shape[0], -1))

    return (
        x.tile((1, width.value)),
        weight.tile((1, width.value)),
        out.tile((1, width.value)),
        width,
    )


def _rms_norm(x, weight, out, width):
    mean_square = ntl.sum(x * x, axis=1) / width
    out = x * ntl.rsqrt(mean_square[:, None] + 1e-5) * weight  # noqa: F841


def _add_layer_norm_arrangement(x, residual, gamma, beta, out, width):
    gamma = gamma[None, :].expand((x.shape[0], -1))
    beta = beta[None, :].expand((x.shape[0], -1))

    return (
        x.tile((1, width.value)),
        residual.tile((1, width.value)),
        gamma.tile((1, width.value)),
        beta.tile((1, width.value)),
        out.tile((1, width.value)),
        width,
    )


def _add_layer_norm(x, residual, gamma, beta, out, width):
    y = x + residual
    mean = ntl.sum(y, axis=1) / width
    centered = y - mean[:, None]
    var = ntl.sum(centered * centered, axis=1) / width
    out = centered * ntl.rsqrt(var[:, None] + 1e-5) * gamma + beta  # noqa: F841


def _width(value):
    return Tensor(0, constexpr=True, value=value, name="width")


def _cases(width):
    return {
        "rms_norm": (
            _rms_arrangement,
            _rms_norm,
            (Tensor(2), Tensor(1), Tensor(2), _width(width)),
        ),
        "add_layer_norm": (
            _add_layer_norm_arrangement,
            _add_layer_norm,
            (Tensor(2), Tensor(2), Tensor(1), Tensor(1), Tensor(2), _width(width)),
        ),
    }


def test_full_slices_next_to_other_indices_are_dropped():
    vector = Tensor(1)

    assert [func.__name__ for func, *_ in vector[None, :]._history] == ["unsqueeze"]
    assert [func.__name__ for func, *_ in vector[:]._history] == ["_slice_dim"]


@pytest.mark.parametrize("case", ("rms_norm", "add_layer_norm"))
@pytest.mark.parametrize(("width", "rows"), ((16, 64), (64, 16)))
def test_normalizations_are_coarsened(case, width, rows):
    arrangement, application, tensors = _cases(width)[case]
    metadata = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            max_num_configs=1,
            kernel_name=f"row_coarsening_{case}",
        )
    ).artifact.metadata

    assert metadata.get("row_coarsening") == {"rows": rows}
    group = metadata["ssa_schedule"]["row_group"]
    assert group["enabled"]

    if case == "add_layer_norm":
        # Launch checks prove that `x` and `residual` share a domain.
        assert group["program_constraints"]


def _reference(case, x, residual, weight, bias):
    if case == "rms_norm":
        x = x.float()
        normalized = x * torch.rsqrt(x.square().mean(dim=1, keepdim=True) + EPS)

        return normalized * weight.float()

    return torch.nn.functional.layer_norm(
        (x + residual).float(),
        x.shape[1:],
        weight.float(),
        bias.float(),
        EPS,
    )


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("rows", (1, 63, 64, 1000))
@pytest.mark.parametrize("case", ("rms_norm", "add_layer_norm"))
def test_coarsened_normalizations_match_torch(device, dtype, rows, case):
    width = 32
    arrangement, application, tensors = _cases(width)[case]
    kernel = ninetoothed.make(
        arrangement,
        application,
        tensors,
        max_num_configs=1,
        kernel_name=f"row_coarsening_{case}",
    )
    x = torch.randn((rows, width), device=device, dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn((width,), device=device, dtype=dtype)
    bias = torch.randn_like(weight)
    out = torch.full_like(x, float("nan"))

    if case == "rms_norm":
        kernel(x, weight, out, width)
    else:
        kernel(x, residual, weight, bias, out, width)

    expected = _reference(case, x, residual, weight, bias).to(dtype)
    tolerance = {} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    torch.testing.assert_close(out, expected, **tolerance)


def _rms_unsqueeze_arrangement(x, weight, out, width):
    weight = weight.unsqueeze(0).expand((x.shape[0], -1))

    return (
        x.tile((1, width.value)),
        weight.tile((1, width.value)),
        out.tile((1, width.value)),
        width,
    )


def _rms_mixed_rank_arrangement(x, weight, out, width):
    x_arranged = x.tile((1, width.value))
    weight = weight.tile((width.value,)).expand((x_arranged.shape[0], -1))

    return x_arranged, weight, out.tile((1, width.value)), width


def _layer_mixed_rank_arrangement(x, weight, bias, out, width):
    x_arranged = x.tile((1, width.value))
    weight = weight.tile((width.value,)).expand((x_arranged.shape[0], -1))
    bias = bias.tile((width.value,)).expand((x_arranged.shape[0], -1))

    return x_arranged, weight, bias, out.tile((1, width.value)), width


def _layer_norm(x, weight, bias, out, width):
    value = x.to(ntl.float32)
    mean = ntl.sum(value, axis=1) / width
    centered = value - mean[:, None]
    variance = ntl.sum(centered * centered, axis=1) / width
    out = centered * ntl.rsqrt(variance[:, None] + 1e-5) * weight + bias  # noqa: F841


def _unsafe_mixed_rank_arrangement(x, weight, out, width):
    arranged = x.tile((1, width.value))
    # This source has its own row domain; expanding it cannot prove a
    # single shared 1D vector for every row of the coarsened input.
    weight = weight.tile((1, width.value)).expand((arranged.shape[0], -1))

    return arranged, weight, out.tile((1, width.value)), width


def _make(arrangement, application, tensors, name):
    return ninetoothed.make(
        arrangement, application, tensors, max_num_configs=1, kernel_name=name
    )


@pytest.mark.parametrize(
    ("arrangement", "coarsened"),
    ((_rms_unsqueeze_arrangement, True), (_rms_mixed_rank_arrangement, True)),
)
def test_broadcast_forms(arrangement, coarsened):
    width = 16
    metadata = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=_rms_norm,
            tensors=(Tensor(2), Tensor(1), Tensor(2), _width(width)),
            backend="triton",
            max_num_configs=1,
            kernel_name="row_coarsening_broadcast_form",
        )
    ).artifact.metadata

    assert ("row_coarsening" in metadata) is coarsened


def test_nonuniform_mixed_rank_weight_stays_uncoarsened():
    metadata = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_unsafe_mixed_rank_arrangement,
            application=_rms_norm,
            tensors=(Tensor(2), Tensor(2), Tensor(2), _width(16)),
            backend="triton",
            max_num_configs=1,
        )
    ).artifact.metadata
    assert "row_coarsening" not in metadata


@pytest.mark.parametrize("case", ("rms", "layer"))
def test_flagship_layout_has_launch_checked_weight_width(case):
    width = 16
    arrangement = (
        _rms_mixed_rank_arrangement if case == "rms" else _layer_mixed_rank_arrangement
    )
    application = _rms_norm if case == "rms" else _layer_norm
    tensors = (
        (Tensor(2), Tensor(1), Tensor(2), _width(width))
        if case == "rms"
        else (Tensor(2), Tensor(1), Tensor(1), Tensor(2), _width(width))
    )
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            max_num_configs=1,
        )
    )
    assert compilation.uncoarsened is not None
    group = compilation.artifact.metadata["ssa_schedule"]["row_group"]
    assert group["enabled"] and group["program_constraints"]
    validate = _runtime_vector_validator(compilation)
    x = torch.empty((100, width))
    public = {
        "x": x,
        "weight": torch.empty(width),
        "out": torch.empty_like(x),
        "width": width,
    }

    if case == "layer":
        public["bias"] = torch.empty(width)

    validate(public)
    public["weight"] = torch.empty(2 * width)

    with pytest.raises(_RowProgramDomainMismatch):
        validate(public)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("rows", (1, 63, 64, 1000))
@pytest.mark.parametrize("case", ("rms", "layer"))
def test_flagship_broadcast_norms_match_torch(device, dtype, rows, case):
    width = 32
    arrangement = (
        _rms_mixed_rank_arrangement if case == "rms" else _layer_mixed_rank_arrangement
    )
    application = _rms_norm if case == "rms" else _layer_norm
    tensors = (
        (Tensor(2), Tensor(1), Tensor(2), _width(width))
        if case == "rms"
        else (Tensor(2), Tensor(1), Tensor(1), Tensor(2), _width(width))
    )
    dtype_name = str(dtype).split(".")[-1]
    kernel = _make(
        arrangement, application, tensors, f"flagship_{case}_{dtype_name}_{rows}"
    )
    x = torch.randn((rows, width), device=device, dtype=dtype)
    weight = torch.randn((width,), device=device, dtype=dtype)
    bias = torch.randn_like(weight)
    out = torch.full_like(x, float("nan"))

    if case == "rms":
        kernel(x, weight, out, width)
        expected = _reference("rms_norm", x, None, weight, None)
    else:
        kernel(x, weight, bias, out, width)
        expected = torch.nn.functional.layer_norm(
            x.float(), (width,), weight.float(), bias.float(), EPS
        )

    tolerance = {} if dtype == torch.float32 else {"atol": 2e-2, "rtol": 2e-2}
    torch.testing.assert_close(out, expected.to(dtype), **tolerance)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("case", ("rms", "layer"))
def test_flagship_weight_mismatch_falls_back(device, case, monkeypatch):
    width = 16
    arrangement = (
        _rms_mixed_rank_arrangement if case == "rms" else _layer_mixed_rank_arrangement
    )
    application = _rms_norm if case == "rms" else _layer_norm
    tensors = (
        (Tensor(2), Tensor(1), Tensor(2), _width(width))
        if case == "rms"
        else (Tensor(2), Tensor(1), Tensor(1), Tensor(2), _width(width))
    )
    coarsened = _make(arrangement, application, tensors, f"flagship_fallback_{case}")
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, "0")
    plain = _make(arrangement, application, tensors, f"flagship_plain_{case}")
    x = torch.randn((100, width), device=device)
    weight = torch.randn((2 * width,), device=device)
    bias = torch.randn_like(weight)

    def outcome(kernel):
        out = torch.full_like(x, float("nan"))

        try:
            if case == "rms":
                kernel(x, weight, out, width)
            else:
                kernel(x, weight, bias, out, width)
        except ValueError as error:
            return str(error)
        return out

    expected = outcome(plain)
    monkeypatch.delenv(ENVIRONMENT_VARIABLE)
    actual = outcome(coarsened)

    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, equal_nan=True)
    else:
        assert actual == expected


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    "arrangement", (_rms_unsqueeze_arrangement, _rms_mixed_rank_arrangement)
)
def test_broadcast_forms_match_torch(device, arrangement):
    width = 32
    kernel = _make(
        arrangement,
        _rms_norm,
        (Tensor(2), Tensor(1), Tensor(2), _width(width)),
        f"row_coarsening_form_{arrangement.__name__}",
    )
    x = torch.randn((100, width), device=device)
    weight = torch.randn((width,), device=device)
    out = torch.full_like(x, float("nan"))

    kernel(x, weight, out, width)

    torch.testing.assert_close(out, _reference("rms_norm", x, None, weight, None))


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("mismatch", ("residual_rows", "weight_length"))
def test_mismatched_shapes_fall_back_to_the_uncoarsened_kernel(
    device, mismatch, monkeypatch
):
    width, rows = 16, 100
    arrangement, application, tensors = _cases(width)["add_layer_norm"]
    coarsened = _make(arrangement, application, tensors, "norms_fallback_coarsened")

    monkeypatch.setenv(ENVIRONMENT_VARIABLE, "0")
    plain = _make(arrangement, application, tensors, "norms_fallback_plain")

    x = torch.randn((rows, width), device=device)
    residual = torch.randn(
        (2 * rows if mismatch == "residual_rows" else rows, width), device=device
    )
    gamma = torch.randn(
        (2 * width if mismatch == "weight_length" else width,), device=device
    )
    beta = torch.randn_like(gamma)

    def outcome(kernel):
        out = torch.full_like(x, float("nan"))

        try:
            kernel(x, residual, gamma, beta, out, width)
        except ValueError as error:
            return str(error)

        return out

    expected = outcome(plain)
    monkeypatch.delenv(ENVIRONMENT_VARIABLE)
    actual = outcome(coarsened)

    # The coarsened kernel behaves exactly like the uncoarsened one: the same
    # values, or the same rejection of shapes the original contract refuses.
    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, equal_nan=True)
    else:
        assert actual == expected
