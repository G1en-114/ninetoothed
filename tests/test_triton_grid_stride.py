import pytest
import torch
import triton

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.backends.emitters.triton import _grid_stride_body
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.runtime import _binding_value
from ninetoothed.targets import (
    PlatformProfile,
    PlatformRegistry,
    resolve_target_context,
)
from tests.test_matmul import application as matmul
from tests.test_matmul import arrangement as matmul_arrangement
from tests.test_row_coarsening import _cases


def _identity(*tensors):
    return tensors


def _increment(x, out):
    out = x + 1.0  # noqa: F841


def _vector_rows(x, out):
    return x.tile((1, 13)), out.tile((1,))


def _sum_rows(x, out):
    out = ntl.sum(x, axis=1)  # noqa: F841


def _matmul_tiles(lhs, rhs, out):
    return matmul_arrangement(lhs, rhs, out, 16, 16, 32)


def _count(out):
    ntl.atomic_add(out.source.data_ptr(), 1.0)


_CASES = {
    "flat": (_identity, _increment, (Tensor(1), Tensor(1))),
    "vector": (_vector_rows, _sum_rows, (Tensor(2), Tensor(1))),
    "coarsened": _cases(16)["row_sum"],
    "matmul": (_matmul_tiles, matmul, (Tensor(2), Tensor(2), Tensor(2))),
    "scalar": (_identity, _count, (Tensor(1),)),
}


@pytest.fixture
def profiles(monkeypatch):
    registry = PlatformRegistry()

    for name, metadata in (
        ("bounded", {"triton_grid_limit": 4, "triton_block_size": 16}),
        ("unbounded", {"triton_block_size": 16}),
        ("no-limit", {"triton_grid_limit": None, "triton_block_size": 16}),
    ):
        registry.register(
            PlatformProfile(
                name=name,
                backend_modes={"triton": frozenset({"jit"})},
                metadata=metadata,
            )
        )

    monkeypatch.setattr(
        "ninetoothed.compiler.driver.resolve_compile_target",
        lambda backend, **kwargs: resolve_target_context(
            backend, registry=registry, **kwargs
        ),
    )


def _compile(case, platform):
    arrangement, application, tensors = _CASES[case]

    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            platform=platform,
            kernel_name="grid_stride",
            num_warps=4 if case == "matmul" else 1,
            max_num_configs=1,
        )
    )


def test_environment_overrides_block_and_grid_limits(profiles, monkeypatch):
    monkeypatch.setenv("NINETOOTHED_TRITON_BLOCK_SIZE", "64")
    monkeypatch.setenv("NINETOOTHED_TRITON_GRID_LIMIT", "2")
    source = _compile("flat", "bounded").artifact.primary_source
    assert "block = 64" in source
    assert "max(1, 2 // _ninetoothed_num_warps)" in source


def test_persistent_program_cap_counts_programs_not_warps(profiles, monkeypatch):
    monkeypatch.setenv("NINETOOTHED_TRITON_PERSISTENT_PROGRAMS", "40")
    source = _compile("flat", "unbounded").artifact.primary_source
    assert ", 40),)" in source


def test_invalid_coordinate_override_is_rejected(profiles, monkeypatch):
    monkeypatch.setenv("NINETOOTHED_TRITON_REWRITE_2D_COORDINATES", "maybe")

    with pytest.raises(ValueError, match="expected 0, 1, false or true"):
        _compile("flat", "bounded")


def _inputs(case, device):
    if case == "flat":
        x = torch.arange(131, dtype=torch.float32, device=device)

        return (x, torch.full_like(x, float("nan"))), x + 1

    if case in {"vector", "coarsened"}:
        rows, width = (32, 13) if case == "vector" else (301, 16)
        x = torch.arange(rows * width, dtype=torch.float32, device=device).reshape(
            rows, width
        )
        expected = x.sum(dim=1)
        args = (x, torch.full_like(expected, float("nan")))

        return (*args, 16) if case == "coarsened" else args, expected

    if case == "matmul":
        lhs = torch.ones((48, 64), dtype=torch.float16, device=device)
        rhs = torch.ones((64, 48), dtype=torch.float16, device=device)
        expected = lhs @ rhs

        return (lhs, rhs, torch.full_like(expected, float("nan"))), expected

    out = torch.zeros(32, device=device)
    expected = torch.zeros_like(out)
    expected[0] = 32

    return (out,), expected


@pytest.mark.parametrize(
    ("case", "mode", "logical_grid", "block"),
    (
        ("flat", None, 9, 16),
        ("vector", "vector", 32, 16),
        ("coarsened", "block", 5, 1),
        ("matmul", "block", 9, 1),
        ("scalar", "scalar", 32, 1),
    ),
)
def test_grid_stride_source_and_launch(
    profiles, monkeypatch, case, mode, logical_grid, block
):
    bounded = _compile(case, "bounded")
    unbounded = _compile(case, "unbounded")
    source = bounded.artifact.primary_source
    assert (
        unbounded.artifact.primary_source
        == _compile(case, "no-limit").artifact.primary_source
    )
    assert set(
        key for key, value in bounded.artifact.metadata["program_mode"].items() if value
    ) == ({mode} if mode else set())
    assert source.count("tl.program_id(0)") == 1
    assert source.count("tl.num_programs(0)") == 1
    assert "    for ninetoothed_program_id in tl.range(tl.program_id(0)," in source
    assert "        index = offsets" in source

    if case == "coarsened":
        assert bounded.artifact.metadata["row_coarsening"] == {"rows": 64}

    if case == "matmul":
        assert (
            bounded.artifact.metadata["ssa_schedule"]["granularity"] == "blocked-linalg"
        )
        assert "tl.dot(" in source

    launches = []

    class GridRecorder:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: launches.append((grid, kwargs["BLOCK"]))

    monkeypatch.setattr(triton, "jit", lambda function: GridRecorder())

    for compilation in (unbounded, bounded):
        namespace = {}
        exec(
            compile(compilation.artifact.primary_source, "grid_stride.py", "exec"),
            namespace,
        )
        abi = compilation.launch_abi
        args, _ = _inputs(case, "cpu")
        public = dict(zip(abi.public_args, args, strict=True))
        namespace["launch_grid_stride"](
            *(_binding_value(binding, public) for binding in abi.kernel_args)
        )

    assert launches == [
        ((logical_grid,), block),
        ((1 if case == "matmul" else 4,), block),
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("case", tuple(_CASES))
def test_grid_stride_runs_all_logical_programs(profiles, case):
    args, expected = _inputs(case, "cuda")
    output = args[-2] if case == "coarsened" else args[-1]
    DEFAULT_COMPILER.materialize(_compile(case, "bounded"))(*args)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("body", "message"),
    (
        ("pid = tl.program_id(1)", "only tl.program_id"),
        ("pid = tl.program_id(2)", "only tl.program_id"),
        ("total = tl.num_programs(0)", "only tl.program_id"),
        ("if tl.program_id(0) == 0:\n    return", "kernel returns"),
    ),
)
def test_grid_stride_rejects_incompatible_bodies(body, message):
    with pytest.raises(ValueError, match=message):
        _grid_stride_body(body, "logical_pid")
