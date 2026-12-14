"""Ascend JIT resource handling, without depending on the vendor runtime."""

import pytest

from ninetoothed.backends.emitters.triton import _canonicalize_ceil_divisions
from ninetoothed.backends.materializers.triton import _with_ub_fallback
from tests.test_triton_grid_stride import _compile


class MLIRCompilationError(Exception):
    pass


_OVERFLOW = "error: ub overflow, requires 1708032 bits while 1572864 bits available!"


def test_ub_retry_is_lazy_and_remembers_the_safe_launch():
    calls = []

    def primary(x):
        calls.append(("primary", x))

        if x > 0:
            raise MLIRCompilationError(_OVERFLOW)
        return x

    def make_fallback():
        calls.append("build")

        return lambda x: x + 1

    launch = _with_ub_fallback(primary, make_fallback)
    assert launch(0) == 0
    assert launch(1) == 2
    assert launch(x=2) == 3
    assert calls == [("primary", 0), ("primary", 1), "build"]


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(_OVERFLOW),
        MLIRCompilationError("error: other pipeline failure"),
        RuntimeError("507035"),
    ],
)
def test_unrelated_failures_are_never_replayed(error):
    def primary():
        raise error

    launch = _with_ub_fallback(primary, lambda: pytest.fail("Unexpected retry."))

    with pytest.raises(type(error)) as caught:
        launch()

    assert caught.value is error


def test_retry_failure_propagates_once():
    attempts = []

    def fail():
        attempts.append(1)
        raise MLIRCompilationError(_OVERFLOW)

    with pytest.raises(MLIRCompilationError, match="ub overflow"):
        _with_ub_fallback(fail, lambda: fail)()

    assert len(attempts) == 2


@pytest.mark.parametrize("profile", ["ascend-910b3", "ascend-910b4"])
def test_ub_retry_recomputes_the_grid(profile, monkeypatch):
    monkeypatch.delenv("NINETOOTHED_TRITON_BLOCK_SIZE", raising=False)
    source = _compile("flat", profile).artifact.primary_source
    # Exercise the generated host code without compiling a device kernel.
    launch_source = source[source.index("def launch_grid_stride(") :]
    calls = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: calls.append((grid, kwargs["BLOCK"]))

    import triton

    namespace = {"triton": triton, "grid_stride_kernel": Kernel()}
    exec(launch_source, namespace)
    launch = namespace["launch_grid_stride"]
    assert launch._ninetoothed_retry_ub
    launch(None, None, 2049, 1, 2049, 1)
    launch(None, None, 2049, 1, 2049, 1, _ninetoothed_retry_ub=True)
    assert calls == [((2,), 2048), ((3,), 1024)]


@pytest.mark.parametrize(
    "case,profile",
    [
        ("flat", "generic"),
        ("scalar", "ascend-910b4"),
        ("vector", "ascend-910b4"),
        ("matmul", "ascend-910b4"),
    ],
)
def test_fixed_tile_contracts_and_other_targets_do_not_retry(case, profile):
    assert (
        "_ninetoothed_retry_ub" not in _compile(case, profile).artifact.primary_source
    )


def test_explicit_block_override_is_respected(monkeypatch):
    monkeypatch.setenv("NINETOOTHED_TRITON_BLOCK_SIZE", "2048")
    assert (
        "_ninetoothed_retry_ub"
        not in _compile("flat", "ascend-910b4").artifact.primary_source
    )


def test_cdiv_keeps_static_shapes_in_constexpr_arithmetic():
    expr = "x = (N - 1) // BK + 1\ny = (n - 1) // BK + 1"
    options = dict(positive_tiles={"BK"}, constexpr_extents={"N"})
    assert _canonicalize_ceil_divisions(expr, **options) == (
        "x = (N - 1) // BK + 1\ny = tl.cdiv(n, BK)"
    )
    assert (
        _canonicalize_ceil_divisions(expr, host=True, **options).count("triton.cdiv(")
        == 2
    )
