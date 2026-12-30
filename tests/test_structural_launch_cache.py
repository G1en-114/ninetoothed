"""Launch preparation is reused across calls with fresh tensors of one structure.

Operator wrappers usually allocate a new output per call, which never hits the
identity-keyed prepared-call cache.  The structural cache must make such calls
skip the full launch preparation, while still distinguishing shapes, strides,
dtypes and memory aliasing, and must not keep call tensors alive.
"""

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

import ninetoothed
import ninetoothed.backends.materializers.triton as triton_materializer
from ninetoothed import Tensor, block_size
from ninetoothed.compiler.runtime import _structural_call_key
from tests.utils import get_available_devices

BLOCK_SIZE = block_size()


def _arrangement(x, y, out):
    return x.tile((BLOCK_SIZE,)), y.tile((BLOCK_SIZE,)), out.tile((BLOCK_SIZE,))


def _application(x, y, out):
    out = x + y  # noqa: F841


@pytest.fixture
def counted_prepare(monkeypatch):
    counter = {"calls": 0}
    original = triton_materializer._triton_prepare_invocation

    def counting(function, kernel):
        prepare = original(function, kernel)

        if prepare is None:
            return None

        def wrapped(*args, **kwargs):
            counter["calls"] += 1

            return prepare(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(triton_materializer, "_triton_prepare_invocation", counting)

    return counter


def _make_kernel():
    return ninetoothed.make(
        _arrangement,
        _application,
        (Tensor(1), Tensor(1), Tensor(1)),
        kernel_name="structural_launch_cache_add",
    )


@pytest.mark.parametrize("device", get_available_devices())
def test_fresh_outputs_reuse_preparation(device, counted_prepare):
    kernel = _make_kernel()
    x = torch.randn(4096, device=device)
    y = torch.randn(4096, device=device)

    kernel(x, y, torch.empty_like(x))
    warm = counted_prepare["calls"]

    for _ in range(8):
        out = torch.empty_like(x)
        kernel(x, y, out)
        torch.testing.assert_close(out, x + y)

    assert counted_prepare["calls"] == warm


@pytest.mark.parametrize("device", get_available_devices())
def test_offset_views_reuse_preparation(device, counted_prepare, monkeypatch):
    kernel = _make_kernel()
    storage = torch.randn(64, 1024, device=device)
    other = torch.randn(64, 1024, device=device)
    views = []
    as_strided = torch.Tensor.as_strided

    def count_view(tensor, *args, **kwargs):
        views.append(tensor.data_ptr())

        return as_strided(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "as_strided", count_view)

    kernel(storage[0], other[0], torch.empty(1024, device=device))
    warm = counted_prepare["calls"]

    # Row views at different storage offsets, plus an unaligned offset that
    # Triton itself must specialise differently at launch.
    for row in (*range(1, 32), "unaligned"):
        if row == "unaligned":
            x, y = storage.view(-1)[1:1025], other.view(-1)[3:1027]
        else:
            x, y = storage[row], other[row]

        out = torch.empty(1024, device=device)
        kernel(x, y, out)
        torch.testing.assert_close(out, x + y)

    assert counted_prepare["calls"] == warm
    assert views == []


@pytest.mark.parametrize("device", get_available_devices())
def test_structure_changes_are_not_reused(device):
    kernel = _make_kernel()

    for size in (4096, 1000, 1, 4096):
        x = torch.randn(size, device=device)
        y = torch.randn(size, device=device)
        out = torch.empty_like(x)
        kernel(x, y, out)
        torch.testing.assert_close(out, x + y)

    storage = torch.randn(8192, device=device)
    y = torch.randn(4096, device=device)

    for x in (storage[::2], storage[:4096], storage[1::2]):
        out = torch.empty_like(y)
        kernel(x, y, out)
        torch.testing.assert_close(out, x + y)


@pytest.mark.parametrize("device", get_available_devices())
def test_aliasing_is_part_of_the_structure(device):
    kernel = _make_kernel()
    x = torch.randn(4096, device=device)
    y = torch.randn(4096, device=device)
    expected = x + y

    kernel(x, y, torch.empty_like(x))
    kernel(x, y, x)
    torch.testing.assert_close(x, expected)

    x = torch.randn(4096, device=device)
    out = torch.empty_like(x)
    kernel(x, y, out)
    torch.testing.assert_close(out, x + y)


@pytest.mark.parametrize("device", get_available_devices())
def test_identical_tensor_and_overlapping_views_use_different_plans(device):
    kernel = _make_kernel()
    storage = torch.arange(4097, device=device, dtype=torch.float32)
    first, second = storage[:-1], storage[1:]

    kernel(first, first, torch.empty_like(first))
    out = torch.empty_like(first)
    kernel(first, second, out)
    torch.testing.assert_close(out, first + second)


@pytest.mark.parametrize("device", get_available_devices())
def test_launch_does_not_retain_call_tensors(device):
    kernel = _make_kernel()
    x = torch.randn(4096, device=device)
    y = torch.randn(4096, device=device)
    kernel(x, y, torch.empty_like(x))

    gc.collect()
    gc.disable()

    try:
        references = []

        for _ in range(4):
            out = torch.empty_like(x)
            kernel(x, y, out)
            references.append(weakref.ref(out))
            del out

        assert all(reference() is None for reference in references)
    finally:
        gc.enable()


def test_dense_key_matches_general_alias_and_stride_checks():
    storage = torch.arange(128, dtype=torch.float32)
    adjacent = storage[:32], storage[32:64], storage[64:96]
    left = storage[:32]
    overlapping = left, storage[1:33], storage[32:64]

    for args in (
        adjacent,
        overlapping,
        (left, left, left),
        (storage[::4], storage[1::4], left),
        (storage[:0], storage[:0], storage[1:1]),
        (left[0], left[0], left[:1].expand(32)),
        (left, left.view(1, -1), left.view(torch.int32)),
        (left, torch.nn.Parameter(left), storage[32:64]),
    ):
        assert _cache_key(*args, dense=True) == _cache_key(*args, dense=False)

    assert _cache_key(*adjacent) != _cache_key(*overlapping)
    assert _cache_key(*overlapping) != _cache_key(left, left, storage[32:64])


def _cache_key(*args, dense=True, scalars=frozenset(), **kwargs):
    abi = SimpleNamespace(public_args=("x", "y", "out"))

    return _structural_call_key(
        abi,
        scalars,
        args,
        kwargs,
        torch.Tensor if dense else None,
        ((0, 1), (0, 2), (1, 2)) if dense else None,
    )


def test_dense_key_handles_literals_keywords_and_scalar_tensor_bindings():
    x, y = torch.randn(11), torch.randn(11)
    out = torch.empty_like(x)
    assert _cache_key(x, y, out=out) == _cache_key(x, y, out=out, dense=False)
    assert _cache_key(x, 7, x) == _cache_key(x, 7, x, dense=False)
    assert _cache_key(x, 7, x) != _cache_key(x, 8, x)
    assert _cache_key(x, y, out=out, scalars={"y"}) is None
    assert _cache_key(x, y, out=out, scalars={"out"}) is None


def test_direct_triton_runner_filters_constexpr_signature_args():
    from ninetoothed.backends.materializers.triton import _triton_prepare_invocation

    recorded = []

    class CompiledKernel:
        def __init__(self, signature):
            self.src = SimpleNamespace(
                signature=signature,
                fn=SimpleNamespace(arg_names=("x", "n", "BLOCK")),
            )

        def __getitem__(self, grid):
            def runner(*args):
                recorded.append((grid, args))

            return runner

    class FakeKernel:
        arg_names = ("x", "n", "BLOCK")
        used_global_vals = None

        def __init__(self, signature):
            self._signature = signature

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                recorded.append(("orig", grid, args, kwargs))

                return CompiledKernel(self._signature)

            return launch

    class FakeTensor:
        shape = (16,)
        dtype = torch.float32

        def data_ptr(self):
            return 64

    fake_kernel = FakeKernel({"x": "*fp32", "n": "i32"})
    namespace = {"fake_kernel": fake_kernel}
    exec(
        "def launch(x, n):\n    fake_kernel[(4,)](x, n, BLOCK=256, num_warps=4)\n",
        namespace,
    )

    plan = _triton_prepare_invocation(namespace["launch"], fake_kernel)
    tensor = FakeTensor()
    invoke = plan(
        (tensor, 16),
        static_values=(tensor, 16),
        call_sources=(("positional", 0), None),
    )
    assert invoke is not None

    invoke((tensor, 16), (tensor, 16), {})
    invoke((tensor, 16), (tensor, 16), {})

    assert recorded[0][0] == "orig"
    assert recorded[1] == ((4, 1, 1), (tensor, 16))
