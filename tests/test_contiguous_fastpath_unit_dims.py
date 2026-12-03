"""Size-one dimensions may have any stride on the contiguous fast path."""

import ast

import pytest
import torch

from ninetoothed import Tensor, block_size
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest

BLOCK = block_size()


def _flat_tiles(x, out):
    return x.flatten().tile((BLOCK,)), out.flatten().tile((BLOCK,))


def _vector_tiles(x, out):
    return x.tile((BLOCK,)), out.tile((BLOCK,))


def _double(x, out):
    out = x + x  # noqa: F841


def _compile(tensors, arrangement=_flat_tiles):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=_double,
            tensors=tensors,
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


def _guard(compilation):
    branch = _branch(compilation)
    assert branch is not None
    predicate = compile(ast.Expression(branch.test), "<guard>", "eval")

    def guarded(*tensors):
        bindings = {}

        for info, tensor in zip(compilation.artifact.metadata["tensors"], tensors):
            attrs = info["attrs"]

            for dim, (size, stride) in enumerate(
                zip(attrs["source_shape"], attrs["source_strides"])
            ):
                bindings[size] = tensor.shape[dim]
                bindings[stride] = tensor.stride()[dim]

        return bool(eval(predicate, bindings))

    return guarded, ast.unparse(branch.test)


def _views(ndim):
    """Return ``(name, tensor, contiguous)`` cases with a size-one dimension."""
    cases = []

    for unit in range(ndim):
        shape = [3] * ndim
        shape[unit] = 1
        base = torch.arange(3 ** (ndim - 1)).reshape(shape)

        # A fresh tensor and the same data with an arbitrary size-one stride.
        strides = list(base.stride())
        strides[unit] = 1000
        cases.append((f"fresh-{unit}", base, True))
        cases.append((f"odd-stride-{unit}", base.as_strided(base.shape, strides), True))

        # Size-one dimensions do not excuse a non-dense neighbour.
        wide = torch.arange(3 ** (ndim - 1) * 2).reshape([*shape[:-1], shape[-1] * 2])

        if shape[-1] != 1:
            cases.append((f"sliced-{unit}", wide[..., ::2], False))

    # Broadcasting a size-one dimension gives stride zero with size > 1.
    broadcast = torch.arange(3 ** (ndim - 1)).reshape([1] + [3] * (ndim - 1))
    cases.append(("expanded", broadcast.expand([2] + [3] * (ndim - 1)), False))

    return cases


@pytest.mark.parametrize("ndim", (2, 3, 4))
def test_guard_ignores_strides_of_size_one_dimensions(ndim):
    compilation = _compile((Tensor(ndim), Tensor(ndim)))
    guarded, text = _guard(compilation)

    assert "== 1) |" in text

    for name, view, contiguous in _views(ndim):
        out = torch.empty(view.shape, dtype=view.dtype)

        assert guarded(view, out) is contiguous, name
        assert guarded(out, view) is contiguous, name


def test_guard_still_rejects_transposes_and_mismatched_sizes():
    compilation = _compile((Tensor(2), Tensor(2)))
    guarded, _ = _guard(compilation)
    x = torch.arange(12).reshape(3, 4)

    assert guarded(x, torch.empty(3, 4))
    assert not guarded(x.t(), torch.empty(4, 3))
    assert not guarded(x, torch.empty(3, 5))
    # A transposed (1, n) is dense: its only size-one dimension has stride n.
    row = torch.arange(5).reshape(1, 5)
    assert guarded(row.t(), torch.empty(5, 1))


def test_static_dimensions_need_no_unit_check():
    compilation = _compile((Tensor(shape=(1, None)), Tensor(shape=(1, None))))
    _, text = _guard(compilation)

    # The static size-one dimension is not checked at all.
    assert "== 1) |" in text
    assert text.count("== 1) |") == 2

    static = _compile((Tensor(shape=(4, None)), Tensor(shape=(4, None))))
    _, text = _guard(static)

    assert "== 1) |" in text
    assert text.count("== 1) |") == 2


def test_one_dimensional_unit_vectors_may_have_any_stride():
    compilation = _compile((Tensor(1), Tensor(1)), arrangement=_vector_tiles)
    guarded, text = _guard(compilation)
    x = torch.arange(20)

    assert "== 1) |" in text
    assert guarded(x[::5][:1], torch.empty(1))
    assert guarded(x, torch.empty(20))
    assert not guarded(x[::5], torch.empty(4))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("ndim", (2, 3, 4))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
def test_unit_dimension_views_match_torch(ndim, dtype):
    compilation = _compile((Tensor(ndim), Tensor(ndim)))
    kernel = DEFAULT_COMPILER.materialize(compilation)

    for name, view, _ in _views(ndim):
        if 0 in view.stride():
            # A broadcast input aliases itself; rebuild it on the device.
            x = view[:1].to(device="cuda", dtype=dtype).expand(view.shape)
        else:
            x = torch.empty_strided(
                view.shape, view.stride(), device="cuda", dtype=dtype
            )
            x.copy_(view)

        assert x.stride() == view.stride()

        out = torch.full(x.shape, float("nan"), device="cuda", dtype=dtype)

        kernel(x, out)

        torch.testing.assert_close(out, x + x, rtol=0, atol=0, msg=name)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "shape", ((1, 1), (1, 1000), (1000, 1), (1, 7, 1), (3, 1, 1025))
)
def test_triton_compiles_constant_unit_sizes(shape):
    # Triton turns integer arguments equal to one into constants, so the
    # guard mixes Python booleans with runtime comparisons.
    compilation = _compile((Tensor(len(shape)), Tensor(len(shape))))
    kernel = DEFAULT_COMPILER.materialize(compilation)
    x = torch.randn(shape, device="cuda")
    strides = [1 if size == 1 else stride for size, stride in zip(shape, x.stride())]
    odd = torch.empty_strided(shape, strides, device="cuda")
    odd.copy_(x)

    for source in (x, odd):
        out = torch.empty_like(x)
        kernel(source, out)
        torch.testing.assert_close(out, source + source, rtol=0, atol=0)
