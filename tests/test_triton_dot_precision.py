"""Check explicit input precision before and after dot accumulator fusion."""

import ast

import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.backends.emitters.triton_optimizations import fuse_dot_accumulators
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from tests.utils import get_available_devices


def _arrangement(a, b, out):
    result = out.tile((16, 16))
    left = a.tile((16, 16)).tile((1, -1)).expand((-1, result.shape[1]))
    right = b.tile((16, 16)).tile((-1, 1)).expand((result.shape[0], -1))
    left.dtype = left.dtype.squeeze(0)
    right.dtype = right.dtype.squeeze(1)

    return left, right, result


def _ieee(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k], input_precision="ieee")

    out = acc  # noqa: F841


def _tf32(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k], input_precision="tf32")

    out = acc  # noqa: F841


def _default(a, b, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k])

    out = acc  # noqa: F841


def _compile(application):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_arrangement,
            application=application,
            tensors=tuple(Tensor(2) for _ in range(3)),
            backend="triton",
            platform="generic",
            max_num_configs=1,
        )
    )


@pytest.mark.parametrize(
    ("application", "precision"), [(_ieee, "ieee"), (_tf32, "tf32"), (_default, None)]
)
def test_dot_precision_is_preserved_in_source(application, precision):
    source = _compile(application).artifact.primary_source
    (dot,) = [
        call
        for call in ast.walk(ast.parse(source))
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "tl.dot"
    ]
    keywords = {kw.arg: ast.literal_eval(kw.value) for kw in dot.keywords}
    assert keywords.get("input_precision") == precision


def test_fusion_keeps_precision_and_respects_explicit_accumulators():
    body = """\
acc = tl.full((32, 32), 0.0, tl.float32)
for k in range(2):
    product = tl.dot(a, b, input_precision='ieee')
    next_value = acc + product
    acc = next_value
"""
    assert "tl.dot(a, b, acc, input_precision='ieee')" in fuse_dot_accumulators(body)

    for argument in ("acc=other", "out_dtype=tl.float16", "**options"):
        explicit = body.replace("input_precision='ieee'", argument)
        assert fuse_dot_accumulators(explicit) == explicit


@pytest.mark.parametrize("device", get_available_devices())
def test_ieee_dot_preserves_low_mantissa_bits(device):
    kernel = DEFAULT_COMPILER.materialize(_compile(_ieee))
    a = torch.full((32, 32), 1.000244140625, device=device)
    b = torch.eye(32, device=device)
    out = torch.empty_like(a)
    kernel(a, b, out)
    torch.testing.assert_close(out, a, atol=0, rtol=0)
