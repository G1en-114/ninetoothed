import pytest
import torch

from ninetoothed import Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.cache import compilation_cache_key
from ninetoothed.targets import (
    PlatformProfile,
    PlatformRegistry,
    resolve_target_context,
    target_backend_options,
)
from tests.test_matmul import application, arrangement
from tests.test_triton_grid_stride import _compile as _compile_bounded
from tests.test_triton_grid_stride import profiles  # noqa: F401


@pytest.mark.parametrize("num_pid_m", (1, 2, 7, 8, 9, 15, 16, 17))
@pytest.mark.parametrize("num_pid_n", (1, 2, 3, 5, 8))
@pytest.mark.parametrize("group_size_m", (1, 4, 8))
def test_group_mapping_is_bijective(num_pid_m, num_pid_n, group_size_m):
    visited = set()

    for pid_2d in range(num_pid_m * num_pid_n):
        num_pid_in_group = group_size_m * num_pid_n
        group_id = pid_2d // num_pid_in_group
        first_pid_m = group_id * group_size_m
        active_group = min(num_pid_m - first_pid_m, group_size_m)
        pid_m = first_pid_m + (pid_2d % num_pid_in_group) % active_group
        pid_n = (pid_2d % num_pid_in_group) // active_group
        visited.add((pid_m, pid_n))

    assert visited == {
        (pid_m, pid_n) for pid_m in range(num_pid_m) for pid_n in range(num_pid_n)
    }


def _matmul_compile(**options):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=(Tensor(2), Tensor(2), Tensor(2)),
            backend="triton",
            kernel_name="group_swizzle",
            num_warps=4,
            max_num_configs=1,
            backend_options=options,
        )
    )


def test_source_and_cache_key_change_with_group_size(monkeypatch):
    grouped = _matmul_compile(triton_group_size_m=8)
    linear = _matmul_compile(triton_group_size_m=1)
    assert "nt_swizzled_pid =" in grouped.artifact.primary_source
    assert "nt_swizzled_pid =" not in linear.artifact.primary_source
    assert compilation_cache_key(grouped, toolchain={}) != compilation_cache_key(
        linear, toolchain={}
    )
    monkeypatch.setenv("NINETOOTHED_TRITON_GROUP_SIZE_M", "4")
    environment = _matmul_compile()
    assert (
        "nt_num_pid_in_group = 4 * nt_num_pid_n" in environment.artifact.primary_source
    )

    for invalid in (True, 0, -1):
        with pytest.raises(ValueError, match="positive integer"):
            _matmul_compile(triton_group_size_m=invalid)


def test_platform_profile_group_size_and_environment_precedence(monkeypatch):
    registry = PlatformRegistry()
    registry.register(
        PlatformProfile(
            name="swizzle-profile",
            backend_modes={"triton": frozenset({"jit"})},
            metadata={"triton_group_size_m": 4},
        )
    )
    target = resolve_target_context(
        "triton", platform="swizzle-profile", registry=registry
    )
    assert target_backend_options(target, {})["triton_group_size_m"] == 4
    monkeypatch.setenv("NINETOOTHED_TRITON_GROUP_SIZE_M", "8")
    assert target_backend_options(target, {})["triton_group_size_m"] == 8
    assert (
        target_backend_options(target, {"triton_group_size_m": 1})[
            "triton_group_size_m"
        ]
        == 1
    )


@pytest.mark.usefixtures("profiles")
def test_grid_stride_swizzles_each_logical_program():
    source = _compile_bounded("matmul", "bounded").artifact.primary_source
    assert "for ninetoothed_program_id in tl.range(" in source
    assert "nt_pid_2d = ninetoothed_program_id % nt_pid_2d_total" in source
    assert "nt_swizzled_pid =" in source
    compile(source, "group_stride.py", "exec")


def test_ascend_profile_skips_linalg_grid_stride_and_swizzle():
    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=(Tensor(2), Tensor(2), Tensor(2)),
            backend="triton",
            platform="ascend-910b3",
            kernel_name="ascend_matmul",
            num_warps=4,
            max_num_configs=1,
        )
    )
    source = compilation.artifact.primary_source
    assert "for ninetoothed_program_id in tl.range(" not in source
    assert "nt_swizzled_pid =" not in source
    compile(source, "ascend_matmul.py", "exec")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_matmul_runtime_correctness():
    lhs = torch.randn((48, 64), device="cuda", dtype=torch.float16)
    rhs = torch.randn((64, 48), device="cuda", dtype=torch.float16)
    out = torch.empty((48, 48), device="cuda", dtype=torch.float16)
    DEFAULT_COMPILER.materialize(_matmul_compile(triton_group_size_m=8))(lhs, rhs, out)
    torch.testing.assert_close(out, lhs @ rhs, rtol=1e-2, atol=1e-2)
