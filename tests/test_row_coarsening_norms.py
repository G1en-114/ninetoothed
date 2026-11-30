"""Row coarsening of normalizations with residual inputs and broadcast weights."""

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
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
        # ``x`` and ``residual`` are only proved alike under launch checks.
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
