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


def _copysign_scalar_zero(y, out):
    out = ntl.libdevice.copysign(0.0, y)  # noqa: F841


def _copysign_scalar_sign(x, out):
    out = ntl.libdevice.copysign(x, -0.0)  # noqa: F841


def _copysign_tensors(x, y, out):
    out = ntl.libdevice.copysign(x, y)  # noqa: F841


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
    [(_erf, "_nt_erf"), (_nearbyint, "_nt_nearbyint")],
)
def test_helpers_are_emitted_only_when_used(application, helper):
    source, _ = _compile(application, 3 if application is _fmod else 2)
    assert f"def {helper}(" in source
    assert source.count(f"def {helper}(") == 1

    for other in {"_nt_erf", "_nt_nearbyint"} - {helper}:
        assert f"def {other}(" not in source


def test_fmod_fallback_is_scoped_to_ascend_fp32():
    for platform in ("ascend-910b3", "ascend-910b4"):
        context = resolve_target_context("triton", platform=platform)
        assert "fmod" in context.platform.metadata["triton_libdevice_fallbacks"]

    source, _ = _compile(_fmod, 3)
    assert "_nt_fmod" in source
    assert "if dtype != tl.float32:" in source
    assert "libdevice.fmod" in source


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fmod_handles_large_quotients_and_exact_multiples(dtype):
    _, launch = _compile(_fmod, 3)
    values = torch.tensor(
        [1e10, -(2**40 + 3), -25.671875, 0.0] * 8,
        device="cuda",
        dtype=dtype,
    )
    divisors = torch.tensor(
        [3.0, 7.0, 6.41796875, -2.0] * 8, device="cuda", dtype=dtype
    )
    output = torch.empty_like(values)
    _launch(launch, values, divisors, output)
    expected = torch.fmod(values, divisors)
    torch.testing.assert_close(output, expected, atol=0, rtol=0, equal_nan=True)
    assert torch.equal(torch.signbit(output[2::4]), torch.signbit(expected[2::4]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_fmod_matches_scalar_reference_across_fp32_exponents():
    _, launch = _compile(_fmod, 3)
    generator = torch.Generator().manual_seed(1213)
    x, y = torch.randint(
        -(2**31), 2**31, (2, 4096), dtype=torch.int32, generator=generator
    ).view(torch.float32)
    x[:10] = torch.tensor(
        [0.0, -0.0, 1e-45, 1e-44, 7e-38, 1e30, -4.0, 1.0, float("inf"), float("nan")]
    )
    y[:10] = torch.tensor([1.0, 1.0, 1e-45, 3e-45, 4e-45, 1e-10, 2.0, 0.0, 2.0, 5.0])
    expected = torch.tensor(
        [
            math.fmod(a, b) if math.isfinite(a) and b != 0 else float("nan")
            for a, b in zip(x.tolist(), y.tolist())
        ],
        dtype=torch.float32,
    )
    output = torch.empty_like(x, device="cuda")
    _launch(launch, x.cuda(), y.cuda(), output)
    actual = output.cpu()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True)
    zeros = expected == 0
    assert torch.equal(actual[zeros].signbit(), expected[zeros].signbit())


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


@pytest.mark.parametrize(
    "expression",
    (
        "2 * (n - 31 - 1 + 32 - 1) // 32 + 1",
        "7 - (n - 31 - 1 + 32 - 1) // 32 + 1",
        "(n - 31 - 1 + 32 - 1) // 32 + 10",
    ),
)
def test_canonical_cdiv_respects_expression_precedence(expression):
    rewritten = _canonicalize_ceil_divisions(expression)

    for n in (0, 1, 31, 32, 65):
        assert eval(rewritten, {"tl": __import__("triton"), "n": n}) == eval(
            expression, {"n": n}
        )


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
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_erf_fallback_small_values_and_signed_zero_on_cuda(dtype):
    _, launch = _compile(_erf, 2)
    values = torch.tensor(
        [1e-8, 1e-6, -0.0, 0.0, -6.0, 6.0, -math.inf, math.inf] * 4,
        device="cuda",
        dtype=dtype,
    )
    output = torch.empty_like(values)
    _launch(launch, values, output)
    expected = torch.erf(values)
    torch.testing.assert_close(
        output, expected, atol=2e-3 if dtype != torch.float32 else 1e-7, rtol=1e-4
    )
    assert torch.equal(torch.signbit(output), torch.signbit(expected))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_nearbyint_ties_and_signed_zero_on_cuda():
    _, launch = _compile(_nearbyint, 2)
    values = torch.tensor([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5] * 6, device="cuda")
    output = torch.empty_like(values)
    _launch(launch, values, output)
    torch.testing.assert_close(output, torch.round(values), atol=0, rtol=0)
    assert torch.signbit(output[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_nearbyint_fp64_large_values_on_cuda():
    _, launch = _compile(_nearbyint, 2)
    values = torch.tensor(
        [2**40 + 1, -(2**40 + 1), 2.5, -0.5, math.inf, -math.inf, math.nan, 0.0] * 4,
        device="cuda",
        dtype=torch.float64,
    )
    output = torch.empty_like(values)
    _launch(launch, values, output)
    torch.testing.assert_close(
        output, torch.round(values), atol=0, rtol=0, equal_nan=True
    )
    assert torch.equal(
        torch.signbit(output[:4]), torch.signbit(torch.round(values[:4]))
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_boolean_literal_comparison_on_cuda():
    source, launch = _compile(_xor, 2)
    assert "tl.where(" in source
    values = torch.tensor([-1.0, 0.0, 1.0] * 12, device="cuda")
    output = torch.empty(values.numel(), dtype=torch.bool, device="cuda")
    _launch(launch, values, output)
    torch.testing.assert_close(output, ~(values != 0.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_copysign_fallback_handles_scalars_and_signed_zero_on_cuda():
    source, launch = _compile(_copysign_scalar_zero, 2)
    assert "def _nt_copysign(" in source
    assert "libdevice.copysign" not in source
    signs = torch.tensor([-2.0, -0.0, 0.0, 3.0] * 8, device="cuda")
    output = torch.empty_like(signs)
    _launch(launch, signs, output)
    expected = torch.copysign(torch.zeros_like(signs), signs)
    assert torch.equal(output, expected)
    assert torch.equal(torch.signbit(output), torch.signbit(expected))

    _, launch_two = _compile(_copysign_tensors, 3)
    magnitudes = torch.tensor([-1.5, 2.5, -0.0, 4.0] * 8, device="cuda")
    out_two = torch.empty_like(magnitudes)
    _launch(launch_two, magnitudes, signs, out_two)
    expected_two = torch.copysign(magnitudes, signs)
    assert torch.equal(out_two, expected_two)
    assert torch.equal(torch.signbit(out_two), torch.signbit(expected_two))

    _, launch_sign = _compile(_copysign_scalar_sign, 2)
    out_sign = torch.empty_like(magnitudes)
    _launch(launch_sign, magnitudes, out_sign)
    expected_sign = torch.copysign(magnitudes, torch.full_like(magnitudes, -0.0))
    assert torch.equal(out_sign, expected_sign)
    assert torch.equal(torch.signbit(out_sign), torch.signbit(expected_sign))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_copysign_preserves_nan_sign_bits_on_cuda(dtype):
    _, launch = _compile(_copysign_tensors, 3)
    values = torch.tensor(
        [0.0, -0.0, math.nan, -math.nan, math.inf, -math.inf, 1.5, -2.0] * 4,
        device="cuda",
        dtype=dtype,
    )
    signs = values.roll(2)
    output = torch.empty_like(values)
    _launch(launch, values, signs, output)
    expected = torch.copysign(values, signs)
    assert torch.equal(torch.isnan(output), torch.isnan(expected))
    assert torch.equal(torch.signbit(output), torch.signbit(expected))
    torch.testing.assert_close(output, expected, atol=0, rtol=0, equal_nan=True)


def test_ascend_gemm_canonical_masks_drop_nonnegative_guards():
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
    source = compilation.artifact.primary_source
    assert ">= 0" not in source


def _gemm_bias_arrangement(a, b, bias, out):
    out_arr = out.tile((64, 64))
    a_arr = a.tile((64, 32)).tile((1, -1)).expand((-1, out_arr.shape[1]))
    a_arr.dtype = a_arr.dtype.squeeze(0)
    b_arr = b.tile((32, 64)).tile((-1, 1)).expand((out_arr.shape[0], -1))
    b_arr.dtype = b_arr.dtype.squeeze(1)
    bias_arr = bias[None, :].expand((out.shape[0], -1)).tile((64, 64))

    return a_arr, b_arr, bias_arr, out_arr


def _gemm_bias_application(a, b, bias, out):
    acc = ntl.zeros(out.shape, dtype=ntl.float32)

    for k in range(a.shape[0]):
        acc += ntl.dot(a[k], b[k])

    out = (acc + bias).to(ntl.float16)  # noqa: F841


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_canonical_masks_hoist_1d_broadcast_load_and_match_torch_on_cuda(monkeypatch):
    ascend_source = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_gemm_bias_arrangement,
            application=_gemm_bias_application,
            tensors=(Tensor(2), Tensor(2), Tensor(1), Tensor(2)),
            backend="triton",
            platform="ascend-910b4",
            max_num_configs=1,
        )
    ).artifact.primary_source
    assert ">= 0" not in ascend_source
    assert "_nt_where_like(" in ascend_source
    assert "tl.dot(tl.load(" in ascend_source

    registry = PlatformRegistry()
    registry.register(
        PlatformProfile(
            name="test-cuda-canonical-masks",
            device_types=("cuda",),
            backend_modes={"triton": frozenset({"jit"})},
            metadata={
                "triton_canonical_cdiv": True,
                "triton_canonical_masks": True,
                "triton_dot_accumulator": True,
                "triton_rewrite_linalg_coordinates": True,
            },
        )
    )
    monkeypatch.setattr(
        "ninetoothed.compiler.driver.resolve_compile_target",
        lambda backend, **kwargs: resolve_target_context(
            backend, platform="test-cuda-canonical-masks", registry=registry
        ),
    )
    kernel = ninetoothed.make(
        _gemm_bias_arrangement,
        _gemm_bias_application,
        (Tensor(2), Tensor(2), Tensor(1), Tensor(2)),
        max_num_configs=1,
    )
    a = torch.randn((37, 45), device="cuda", dtype=torch.float16)
    b = torch.randn((45, 53), device="cuda", dtype=torch.float16)
    bias = torch.randn((53,), device="cuda", dtype=torch.float16)
    out = torch.empty((37, 53), device="cuda", dtype=torch.float16)
    kernel(a, b, bias, out)
    torch.testing.assert_close(out, a @ b + bias, atol=0.05, rtol=0.05)


def _tile_rows(x, out):
    return x.tile((1, -1)), out.tile((1, -1))


def _guarded_exp(x, out):
    peak = ntl.max(x, axis=1)
    guarded = ntl.where(
        peak[:, None] == float("-inf"), float("-inf"), x - peak[:, None]
    )
    numerator = ntl.exp(guarded)
    denominator = ntl.sum(numerator, axis=1)[:, None]
    out = numerator / ntl.where(denominator == 0.0, 1.0, denominator)  # noqa: F841


def _guard_source(profile):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_tile_rows,
            application=_guarded_exp,
            tensors=(Tensor(2, other=float("-inf")), Tensor(2)),
            backend="triton",
            platform=profile,
            kernel_name="row_guard",
            max_num_configs=1,
        )
    ).artifact.primary_source


def test_scalar_fill_branch_scoped_to_ascend():
    assert "_nt_select_neg_inf" not in _guard_source("generic")
    source = _guard_source("ascend-910b4")
    assert "def _nt_select_neg_inf(" in source
    assert source.count("_nt_select_neg_inf(") >= 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_scalar_fill_branch_preserves_masked_rows(tmp_path):
    path = tmp_path / "row_guard.py"
    path.write_text(_guard_source("ascend-910b4"))
    spec = importlib.util.spec_from_file_location("row_guard", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    x = torch.randn((129, 31), device="cuda")
    x[::5] = -math.inf
    x[1::5, ::3] = -math.inf
    x[2, 2] = math.nan
    x[3, 1] = math.inf
    out = torch.empty_like(x)
    module.launch_row_guard(x, out, *x.shape, *x.stride(), *out.shape, *out.stride())
    expected = torch.softmax(x, dim=1)
    expected[::5] = 0
    torch.testing.assert_close(out, expected, equal_nan=True)
    assert out[::5].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fmod_promotes_mixed_width_inputs_before_bitcast(dtype):
    _, launch = _compile(_fmod, 3)
    x = torch.tensor([-15.5, 1.125, 2.25, -8.75] * 8, device="cuda", dtype=dtype)
    y = torch.tensor(
        [2.125, -0.375, 1.5, 0.125] * 8, device="cuda", dtype=torch.float32
    )

    for a, b in ((x, y), (y, x)):
        out = torch.empty_like(y)
        _launch(launch, a, b, out)
        torch.testing.assert_close(
            out, torch.fmod(a.float(), b.float()), atol=0, rtol=0
        )
