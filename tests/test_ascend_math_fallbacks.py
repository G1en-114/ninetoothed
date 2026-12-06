import ast
import importlib.util
import math
import tempfile
from pathlib import Path

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.backends.emitters.triton import _canonicalize_ceil_divisions
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.targets import (
    PlatformProfile,
    PlatformRegistry,
    resolve_target_context,
)
from tests.test_matmul import application as matmul_application
from tests.test_matmul import arrangement as matmul_arrangement
from tests.test_row_coarsening import _cases


def _tile(*tensors):
    return tuple(tensor.tile((32,)) for tensor in tensors)


def _erf(x, out):
    out = ntl.erf(x)  # noqa: F841


def _nearbyint(x, out):
    out = ntl.libdevice.nearbyint(x)  # noqa: F841


def _fmod(x, y, out):
    out = ntl.libdevice.fmod(x, y)  # noqa: F841


def _xor(x, out):
    out = (x != 0.0) != True  # noqa: E712, F841


def _compile(application, count):
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_tile,
            application=application,
            tensors=tuple(Tensor(1) for _ in range(count)),
            backend="triton",
            platform="ascend-910b4",
            kernel_name="ascend_math_probe",
            max_num_configs=1,
        )
    )
    source = compilation.artifact.primary_source

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ascend_math_probe.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("ascend_math_probe", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return source, module.launch_ascend_math_probe


def _launch(function, *tensors):
    args = list(tensors)

    for tensor in tensors:
        args.extend((tensor.numel(), tensor.stride(0)))

    function(*args, _ninetoothed_num_warps=4)


@pytest.mark.parametrize(
    "application,helper",
    [(_erf, "_nt_erf"), (_nearbyint, "_nt_nearbyint"), (_fmod, "_nt_fmod")],
)
def test_helpers_are_emitted_only_when_used(application, helper):
    source, _ = _compile(application, 3 if application is _fmod else 2)
    assert f"def {helper}(" in source
    assert source.count(f"def {helper}(") == 1

    for other in {"_nt_erf", "_nt_nearbyint", "_nt_fmod"} - {helper}:
        assert f"def {other}(" not in source


def test_canonical_cdiv_preserves_zero_and_positive_extents():
    expression = "(n - 31 - 1 + 32 - 1) // 32 + 1"
    assert _canonicalize_ceil_divisions(expression) == "tl.cdiv(n, 32)"
    assert (
        _canonicalize_ceil_divisions("(n - 30 - 1 + 32 - 1) // 32 + 1")
        != "tl.cdiv(n, 32)"
    )

    for extent in range(0, 129):
        assert (extent - 31 - 1 + 32 - 1) // 32 + 1 == (extent + 31) // 32

    symbolic = "v3 = ((n) - 1) // BK + 1"
    assert (
        _canonicalize_ceil_divisions(symbolic, positive_tiles={"BK"})
        == "v3 = tl.cdiv(n, BK)"
    )
    assert _canonicalize_ceil_divisions(symbolic) == symbolic


def test_ascend_profile_keeps_unit_row_reduction_schedule():
    arrangement, application, tensors = _cases(16)["row_sum"]
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            platform="ascend-910b4",
            max_num_configs=1,
        )
    )
    assert compilation.artifact.metadata.get("row_coarsening") is None
    assert "tl.arange(0, BLOCK)" in compilation.artifact.primary_source


def test_ascend_gemm_prefers_aligned_tile():
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=matmul_arrangement,
            application=matmul_application,
            tensors=(Tensor(2), Tensor(2), Tensor(2)),
            backend="triton",
            platform="ascend-910b4",
            max_num_configs=1,
        )
    )
    assert compilation.artifact.metadata["ssa_schedule"]["tile"] == {
        "block_m": 64,
        "block_n": 64,
        "block_k": 32,
    }
    dots = [
        node
        for node in ast.walk(ast.parse(compilation.artifact.primary_source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "dot"
    ]
    assert len(dots) == 1 and len(dots[0].args) == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_accumulating_dot_matches_torch_on_cuda(monkeypatch):
    registry = PlatformRegistry()
    registry.register(
        PlatformProfile(
            name="test-cuda-accumulator",
            device_types=("cuda",),
            backend_modes={"triton": frozenset({"jit"})},
            metadata={
                "triton_dot_accumulator": True,
                "triton_gemm_preferred": {
                    "block_m": 64,
                    "block_n": 64,
                    "block_k": 32,
                },
            },
        )
    )
    monkeypatch.setattr(
        "ninetoothed.compiler.driver.resolve_compile_target",
        lambda backend, **kwargs: resolve_target_context(
            backend, platform="test-cuda-accumulator", registry=registry
        ),
    )
    kernel = ninetoothed.make(
        matmul_arrangement,
        matmul_application,
        (Tensor(2), Tensor(2), Tensor(2)),
        max_num_configs=1,
    )
    lhs = torch.randn((96, 80), device="cuda", dtype=torch.float16)
    rhs = torch.randn((80, 112), device="cuda", dtype=torch.float16)
    output = torch.empty((96, 112), device="cuda", dtype=torch.float16)
    kernel(lhs, rhs, output)
    torch.testing.assert_close(output, lhs @ rhs, atol=0.02, rtol=0.02)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_erf_fallback_matches_torch_on_cuda(dtype):
    _, launch = _compile(_erf, 2)
    values = torch.linspace(-6, 6, 4097, device="cuda").to(dtype)
    values[0] = -math.inf
    values[-1] = math.inf
    output = torch.empty_like(values)
    _launch(launch, values, output)
    expected = torch.erf(values)
    tolerance = 1e-6 if dtype == torch.float32 else 2e-3
    torch.testing.assert_close(output, expected, atol=tolerance, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_nearbyint_ties_and_signed_zero_on_cuda():
    _, launch = _compile(_nearbyint, 2)
    values = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5] * 6, device="cuda")
    output = torch.empty_like(values)
    _launch(launch, values, output)
    torch.testing.assert_close(output, torch.round(values), atol=0, rtol=0)
    assert torch.signbit(output[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fmod_fallback_signs_and_near_multiples_on_cuda():
    _, launch = _compile(_fmod, 3)
    divisor = torch.linspace(0.5, 3.5, 4096, device="cuda")
    dividend = torch.nextafter(17 * divisor, torch.full_like(divisor, -math.inf))
    dividend[::2] = -dividend[::2]
    divisor[::3] = -divisor[::3]
    dividend = torch.cat(
        (dividend, torch.tensor([0.0, 1.0, math.inf, math.inf], device="cuda"))
    )
    divisor = torch.cat(
        (divisor, torch.tensor([-2.0, math.inf, 2.0, math.inf], device="cuda"))
    )
    output = torch.empty_like(dividend)
    _launch(launch, dividend, divisor, output)
    torch.testing.assert_close(
        output, torch.fmod(dividend, divisor), atol=1e-5, rtol=1e-5, equal_nan=True
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_boolean_literal_comparison_on_cuda():
    source, launch = _compile(_xor, 2)
    assert "tl.where(" in source
    values = torch.tensor([-1.0, 0.0, 1.0] * 12, device="cuda")
    output = torch.empty(values.numel(), dtype=torch.bool, device="cuda")
    _launch(launch, values, output)
    torch.testing.assert_close(output, ~(values != 0.0))
