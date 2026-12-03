"""Full-row reductions coarsen once their launch-time width is known."""

import pytest
import torch

import ninetoothed
import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from ninetoothed.compiler.row_coarsening import (
    ENVIRONMENT_VARIABLE,
    MAX_ROWS,
    TARGET_ELEMENTS,
    compile_width_specialization,
    specialized_width,
)
from tests.utils import get_available_devices

BLOCK = block_size()
PARAMETERS = (TARGET_ELEMENTS, MAX_ROWS)


def _per_row_arrangement(x, out):
    return x.tile((1, -1)), out.tile((1,))


def _keepdim_arrangement(x, out):
    return x.tile((1, -1)), out.tile((1, 1))


def _full_row_arrangement(x, out):
    return x.tile((1, -1)), out.tile((1, -1))


def _meta_width_arrangement(x, out):
    return x.tile((1, BLOCK)), out.tile((1,))


def _row_sum(x, out):
    out = ntl.sum(x, axis=1)  # noqa: F841


def _row_max_keepdim(x, out):
    out = ntl.max(x, axis=1)[:, None]  # noqa: F841


def _row_softmax(x, out):
    numerator = ntl.exp(x - ntl.max(x, axis=1)[:, None])
    out = numerator / ntl.sum(numerator, axis=1)[:, None]  # noqa: F841


def _row_log_softmax(x, out):
    value = x.to(ntl.float32)
    maximum = ntl.max(value, axis=1)
    shifted = value - maximum[:, None]
    out = shifted - ntl.log(ntl.sum(ntl.exp(shifted), axis=1))[:, None]  # noqa: F841


def _row_logsumexp(x, out):
    value = x.to(ntl.float32)
    maximum = ntl.max(value, axis=1)
    out = maximum + ntl.log(  # noqa: F841
        ntl.sum(ntl.exp(value - maximum[:, None]), axis=1)
    )


PADDED_CASES = {
    "softmax": (_full_row_arrangement, _row_softmax, Tensor(2)),
    "log_softmax": (_full_row_arrangement, _row_log_softmax, Tensor(2)),
    "logsumexp": (_per_row_arrangement, _row_logsumexp, Tensor(1)),
}


@pytest.mark.parametrize("case", PADDED_CASES)
@pytest.mark.parametrize("static", (False, True))
def test_padded_other_coarsens_only_with_checked_launches(case, static):
    arrangement, application, output = PADDED_CASES[case]

    if static:

        def static_arrangement(x, out):
            return x.tile((1, 32)), out.tile((1, 32) if output.ndim == 2 else (1,))

        arrangement = static_arrangement

    compilation = _compile(
        arrangement, application, (Tensor(2, other=float("-inf")), output)
    )

    if not static:
        assert compilation.row_width_specialization is not None
        compilation = compile_width_specialization(
            compilation.row_width_specialization, 32
        )

    assert compilation.artifact.metadata["row_coarsening"] == {"rows": 32}
    assert compilation.uncoarsened is not None
    source = compilation.artifact.primary_source
    assert "other=-float('inf')" in source
    assert "tl.store(" in source and "mask=" in source


@pytest.mark.parametrize("case", PADDED_CASES)
@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("rows", (1, 3, 63, 64, 1000))
@pytest.mark.parametrize("width", (16, 32, 64, 256, 48, 4096))
def test_padded_other_launches_match_torch(case, device, dtype, rows, width):
    arrangement, application, output = PADDED_CASES[case]
    kernel = ninetoothed.make(
        arrangement,
        application,
        (Tensor(2, other=float("-inf")), output),
        max_num_configs=1,
        kernel_name=f"padded_row_{case}",
    )
    x = torch.randn((rows, width), device=device, dtype=dtype)
    x[0, 0] = float("-inf")
    x[-1, -1] = 1e4

    if rows > 1:
        x[1, 0] = -1e4

    shape = (rows,) if case == "logsumexp" else (rows, width)
    out = torch.full(shape, float("nan"), device=device, dtype=dtype)

    kernel(x, out)

    if case == "softmax":
        expected = x.float().softmax(dim=1)
    elif case == "log_softmax":
        expected = x.float().log_softmax(dim=1)
    else:
        expected = x.float().logsumexp(dim=1)

    torch.testing.assert_close(out, expected.to(dtype), atol=0.02, rtol=0.02)
    variants = _variants(kernel)

    if width in (16, 32, 64, 256):
        assert variants[width]._compilation.artifact.metadata["row_coarsening"] == {
            "rows": min(64, 1024 // width)
        }
    else:
        assert width not in variants


CASES = {
    "sum": (_per_row_arrangement, _row_sum, (Tensor(2), Tensor(1))),
    "max_keepdim": (_keepdim_arrangement, _row_max_keepdim, (Tensor(2), Tensor(2))),
    "softmax": (_full_row_arrangement, _row_softmax, (Tensor(2), Tensor(2))),
}


def _compile(arrangement, application, tensors):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            max_num_configs=1,
            kernel_name="symbolic_row_coarsening",
        )
    )


def _make(case):
    arrangement, application, tensors = CASES[case]

    return ninetoothed.make(
        arrangement,
        application,
        tensors,
        max_num_configs=1,
        kernel_name=f"symbolic_row_coarsening_{case}",
    )


def _reference(case, x):
    if case == "sum":
        return x.float().sum(dim=1).to(x.dtype)

    if case == "max_keepdim":
        return x.max(dim=1, keepdim=True).values

    return torch.softmax(x.float(), dim=1).to(x.dtype)


def _output(case, x):
    if case == "sum":
        shape = (x.shape[0],)
    elif case == "max_keepdim":
        shape = (x.shape[0], 1)
    else:
        shape = tuple(x.shape)

    return torch.full(shape, float("nan"), device=x.device, dtype=x.dtype)


def _variants(kernel):
    return getattr(kernel._launch, "row_width_variants", None)


@pytest.mark.parametrize("case", CASES)
def test_full_row_reductions_record_a_width_specialization(case):
    compilation = _compile(*CASES[case])
    specialization = compilation.row_width_specialization

    assert "row_coarsening" not in compilation.artifact.metadata
    assert compilation.artifact.metadata["program_mode"]["vector"]
    assert specialization is not None
    assert ("x", 1) in {(source, dim) for _, source, dim in specialization.bindings}

    if case == "softmax":
        # Both row tensors' widths are read and must agree at launch.
        assert {source for _, source, _ in specialization.bindings} == {"x", "out"}


def test_meta_parameter_widths_are_not_specialized():
    # Binding a block-size meta-parameter would change the arrangement.
    compilation = _compile(_meta_width_arrangement, _row_sum, (Tensor(2), Tensor(1)))

    assert compilation.row_width_specialization is None


def test_static_widths_keep_compile_time_coarsening():
    def arrangement(x, out):
        return x.tile((1, 16)), out.tile((1,))

    compilation = _compile(arrangement, _row_sum, (Tensor(2), Tensor(1)))

    assert compilation.artifact.metadata["row_coarsening"] == {"rows": 64}
    assert compilation.row_width_specialization is None


def test_disabled_coarsening_records_no_specialization(monkeypatch):
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, "0")

    assert _compile(*CASES["sum"]).row_width_specialization is None


@pytest.mark.parametrize(
    ("widths", "expected"),
    (
        ((32,), 32),
        ((32, 32), 32),
        ((8, 8), 8),
        ((512,), 512),
        ((32, 16), None),
        ((33,), None),
        ((1,), 1),
        ((3,), None),
        ((1024,), None),
        ((4096,), None),
        ((0,), None),
        ((), None),
        ((True,), None),
    ),
)
def test_only_common_coarsenable_widths_are_specialized(widths, expected):
    assert specialized_width(list(widths), PARAMETERS) == expected


def test_disabled_parameters_specialize_nothing():
    assert specialized_width([32], None) is None


@pytest.mark.parametrize(("width", "rows"), ((8, 64), (32, 32), (64, 16), (512, 2)))
def test_specialized_compilations_coarsen_like_static_widths(width, rows):
    specialization = _compile(*CASES["sum"]).row_width_specialization
    compilation = compile_width_specialization(specialization, width)

    assert compilation.artifact.metadata["row_coarsening"] == {"rows": rows}
    assert compilation.artifact.metadata["program_mode"]["block"]
    assert compilation.uncoarsened is not None


def test_specialization_compiles_a_public_request():
    specialization = _compile(*CASES["sum"]).row_width_specialization
    request = specialization.request

    # The public request carries no internal proof options; the size-equating
    # proof is only enabled inside automatic coarsening's checked compile.
    assert not request.pass_options
    assert request.pipeline is None
    assert request.frontend is None
    assert compile_width_specialization(specialization, 32) is not None


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16))
@pytest.mark.parametrize("rows", (1, 63, 64, 1000))
@pytest.mark.parametrize("width", (8, 32, 33, 2048))
@pytest.mark.parametrize("case", CASES)
def test_symbolic_width_kernels_match_torch(device, dtype, rows, width, case):
    kernel = _make(case)
    x = torch.randn((rows, width), device=device, dtype=dtype)
    out = _output(case, x)

    kernel(x, out)

    tolerance = {} if dtype == torch.float32 else {"atol": 1e-2, "rtol": 1e-2}

    if case == "sum":
        # Long rows sum in a different order than PyTorch; half rows of 2048
        # elements differ by about 0.13, as before this change.
        tolerance = {"atol": 1e-4 if dtype == torch.float32 else 0.25, "rtol": 1e-2}

    torch.testing.assert_close(out, _reference(case, x), **tolerance)
    variants = _variants(kernel)

    if width in (8, 32):
        variant = variants[width]
        assert variant is not None
        assert "row_coarsening" in variant._compilation.artifact.metadata
    else:
        # Non-power-of-two and too-wide rows run the original kernel.
        assert width not in variants


@pytest.mark.parametrize("device", get_available_devices())
def test_each_width_runs_only_its_own_specialization(device):
    kernel = _make("sum")

    for width in (32, 16, 32, 33, 16):
        x = torch.randn((100, width), device=device)
        out = torch.full((100,), float("nan"), device=device)

        kernel(x, out)

        torch.testing.assert_close(out, x.sum(dim=1))

    assert set(_variants(kernel)) == {16, 32}


@pytest.mark.parametrize("device", get_available_devices())
def test_strided_inputs_match_torch(device):
    kernel = _make("sum")
    base = torch.randn((64, 200), device=device)
    x = base[:, 3:67:2]
    out = torch.full((64,), float("nan"), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, x.sum(dim=1))
    assert _variants(kernel)[32] is not None


@pytest.mark.parametrize("device", get_available_devices())
def test_mismatched_row_widths_use_the_original_kernel(device):
    kernel = _make("softmax")
    x = torch.randn((10, 32), device=device)
    out = torch.full((10, 32), float("nan"), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, torch.softmax(x, dim=1))
    assert _variants(kernel)[32] is not None

    with pytest.raises(Exception):  # noqa: B017 - the original contract decides
        kernel(x, torch.empty((10, 64), device=device))

    assert set(_variants(kernel)) == {32}


@pytest.mark.parametrize("device", get_available_devices())
def test_disabled_coarsening_launches_without_dispatch(device, monkeypatch):
    monkeypatch.setenv(ENVIRONMENT_VARIABLE, "0")
    kernel = _make("sum")
    x = torch.randn((100, 32), device=device)
    out = torch.empty((100,), device=device)

    kernel(x, out)

    torch.testing.assert_close(out, x.sum(dim=1))
    assert _variants(kernel) is None
