"""Check row reductions with different inputs and a shared output grid."""

import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.reductions import analyze_reductions
from tests.utils import get_available_devices


def _arrange(x, y, out):
    return x.tile((1, 8)), y.tile((1, 8)), out.tile((1,))


def _independent(x, y, out):
    out = ntl.sum(x, axis=1) - ntl.sum(y, axis=1)  # noqa: F841


def _dependent(x, y, out):
    maximum = ntl.max(x, axis=1)
    out = ntl.sum((x - maximum[:, None]) * y, axis=1)  # noqa: F841


def _compile(application):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_arrange,
            application=application,
            tensors=(Tensor(2), Tensor(2), Tensor(1)),
            backend="triton",
            platform="generic",
            max_num_configs=1,
        )
    )


@pytest.mark.parametrize("application", [_independent, _dependent])
def test_all_reduction_operand_constraints_survive_merging(application):
    compilation = _compile(application)
    kernel = compilation.kernel
    original = analyze_reductions(kernel.ssa, kernel.tensors)

    # The conservative analysis is retained without a launch validator.
    assert original["reduction_schedule"]["mode"] == "scalar-fallback"
    expected = {
        pair
        for domain in original["reduction_domains"]
        for pair in domain["program_constraints"]
    }
    assert len(expected) == 2
    schedule = compilation.artifact.metadata["ssa_schedule"]["reduction"]
    assert schedule["mode"] == "row-vector"
    assert set(schedule["program_constraints"]) == expected
    assert len(schedule["reductions"]) == 2


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("application", [_independent, _dependent])
def test_both_program_domains_are_checked_on_reuse(device, application):
    kernel = DEFAULT_COMPILER.materialize(_compile(application))
    x = torch.randn((127, 8), device=device)
    y = torch.randn_like(x)
    out = torch.empty((127,), device=device)
    kernel(x, y, out)

    if application is _independent:
        expected = x.sum(1) - y.sum(1)
    else:
        expected = ((x - x.amax(1, keepdim=True)) * y).sum(1)

    torch.testing.assert_close(out, expected)

    for args in ((x[:-1], y, out), (x, y[:-1], out), (x, y, out[:-1])):
        with pytest.raises(ValueError, match="program domains do not match"):
            kernel(*args)

    kernel(x, y, out)
    torch.testing.assert_close(out, expected)
