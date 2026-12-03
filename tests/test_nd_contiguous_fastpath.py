"""Contiguous flat-tile addressing must preserve the general strided path."""

import ast

import pytest
import torch

from ninetoothed import Tensor, block_size
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest

BLOCK = block_size()


def _flat_tiles(x, out):
    return x.flatten().tile((BLOCK,)), out.flatten().tile((BLOCK,))


def _permuted_tiles(x, out):
    return x.permute((1, 0)).flatten().tile((BLOCK,)), out.flatten().tile((BLOCK,))


def _expanded_tiles(x, out):
    return x.unsqueeze(0).expand((2, -1, -1)).flatten().tile(
        (BLOCK,)
    ), out.flatten().tile((BLOCK,))


def _identity(x, out):
    out = x  # noqa: F841


def _double(x, out):
    out = x + x  # noqa: F841


def _compile(ndim, arrangement=_flat_tiles, application=_identity):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=(Tensor(ndim), Tensor(ndim)),
            backend="triton",
            platform="generic",
            max_num_configs=1,
        )
    )


def _branch(compilation):
    source = compilation.artifact.primary_source
    kernel = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name.endswith("_kernel")
    )

    return next((node for node in kernel.body if isinstance(node, ast.If)), None)


@pytest.mark.parametrize("ndim", (2, 3, 4, 5))
def test_flat_tiled_nd_branch_has_linear_addresses_and_bounds(ndim):
    branch = _branch(_compile(ndim, application=_double))
    assert branch is not None
    fast = ast.unparse(branch.body)
    fallback = ast.unparse(branch.orelse)
    guard = ast.unparse(branch.test)

    assert "tl.load(x + index" in fast
    assert "tl.store(out + index" in fast
    assert "index >= 0" in fast
    assert "index <" in fast
    assert "//" not in fast
    assert "%" not in fast
    assert "//" in fallback and "%" in fallback
    assert guard.count("stride_") >= 2 * ndim
    assert "size_" in guard


@pytest.mark.parametrize("ndim", (2, 3, 4, 5))
def test_guard_selects_fallback_for_strided_inputs(ndim):
    compilation = _compile(ndim)
    branch = _branch(compilation)
    assert branch is not None
    predicate = compile(ast.Expression(branch.test), "<guard>", "eval")
    shapes = (2,) * (ndim - 1) + (17,)
    x = torch.arange(17 * 2 ** (ndim - 1)).reshape(shapes)
    out = torch.empty_like(x)

    def guarded(input_tensor, output_tensor):
        bindings = {}

        for info, tensor in zip(
            compilation.artifact.metadata["tensors"], (input_tensor, output_tensor)
        ):
            attrs = info["attrs"]

            for dim, (size, stride) in enumerate(
                zip(attrs["source_shape"], attrs["source_strides"])
            ):
                bindings[size] = tensor.shape[dim]
                bindings[stride] = tensor.stride()[dim]
        return eval(predicate, bindings)

    assert guarded(x, out)
    assert not guarded(x, torch.empty((*shapes[:-1], 18)))
    assert not guarded(x.transpose(0, 1), out)
    assert not guarded(x[..., ::2], out[..., ::2])


@pytest.mark.parametrize("arrangement", (_permuted_tiles, _expanded_tiles))
def test_nonidentity_layout_does_not_emit_linear_branch(arrangement):
    assert _branch(_compile(2, arrangement=arrangement)) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ndim", (4, 5))
@pytest.mark.parametrize("kind", ("contiguous", "transpose", "slice"))
def test_dropout_style_flat_tiles_match_torch_with_tail(ndim, kind):
    shape = (2,) * (ndim - 1) + (17,)
    x = torch.arange(17 * 2 ** (ndim - 1), device="cuda").reshape(shape).float()

    if kind == "transpose":
        x = x.transpose(0, 1)
    elif kind == "slice":
        x = x[..., ::2]

    out = torch.empty_like(x)
    DEFAULT_COMPILER.materialize(_compile(ndim))(x, out)
    torch.testing.assert_close(out, x, rtol=0, atol=0)
