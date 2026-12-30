"""Check gathered reduction blocks independently of any particular operator."""

import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size
from ninetoothed.backends.triton import PARALLEL_BLOCK_VARIABLE
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from tests.utils import get_available_devices

ROWS = block_size(upper_bound=128)


def _rows(index, table, out):
    return index.tile((ROWS, -1)), table, out.tile((ROWS,))


def _columns(index, table, out):
    expanded = index[:, None, :].expand((-1, out.shape[1], -1)).flatten(end_dim=2)

    return expanded.tile((ROWS, -1)), table, out.flatten().tile((ROWS,))


def _sum(index, table, out):
    out = ntl.sum(table.source[index], axis=1)  # noqa: F841


def _maximum(index, table, out):
    out = ntl.max(table.source[index], axis=1)  # noqa: F841


def _minimum(index, table, out):
    out = ntl.min(table.source[index], axis=1)  # noqa: F841


def _column_sum(index, table, out):
    selected = table.source[index, out.offsets(1)[:, None]]
    out = ntl.sum(selected, axis=1)  # noqa: F841


def _compile(application, width, *, platform="generic"):
    rank = 2 if application is _column_sum else 1

    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_columns if rank == 2 else _rows,
            application=application,
            tensors=(
                Tensor(shape=(None, width)),
                Tensor(rank, other=37.0),
                Tensor(rank),
            ),
            backend="triton",
            platform=platform,
            max_num_configs=1,
        )
    )


@pytest.mark.parametrize("width", [3, 4, 5, 16])
@pytest.mark.parametrize("application", [_column_sum, _sum, _minimum, _maximum])
def test_indexed_rows_are_bounded_by_the_index_tile(application, width):
    compilation = _compile(application, width)
    metadata = compilation.artifact.metadata
    plan = metadata["ssa_schedule"]["block_reductions"]
    assert metadata["program_mode"]["block"]
    assert plan["indexed_loads"]
    assert plan["parallel_block"]["padded_width"] == 1 << (width - 1).bit_length()
    source = compilation.artifact.primary_source
    assert source.count("tl.load(index +") == 1
    assert source.count("tl.load(table +") == 1
    assert "_nt_reduction_identity" in source
    table = compilation.kernel.tensors[1]
    constraints = str(plan.get("program_constraints", ()))
    assert all(str(dim) not in constraints for dim in table.attrs["source_shape"])


def test_indexed_rows_retain_vector_fallback(monkeypatch):
    for width in (None, 513):
        assert _compile(_sum, width).artifact.metadata["program_mode"]["vector"]

    monkeypatch.setenv(PARALLEL_BLOCK_VARIABLE, "0")
    assert _compile(_column_sum, 5).artifact.metadata["program_mode"]["vector"]


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("width", [3, 4, 5, 17])
@pytest.mark.parametrize(
    ("application", "reference", "identity"),
    [
        (_sum, torch.sum, 0.0),
        (_maximum, torch.amax, -torch.inf),
        (_minimum, torch.amin, torch.inf),
    ],
)
def test_out_of_range_indices_use_identity(
    device, width, application, reference, identity
):
    kernel = DEFAULT_COMPILER.materialize(_compile(application, width))
    table = torch.arange(-17.0, 0.0, device=device)[::2]
    ids = (torch.arange(137 * width * 2, device=device).reshape(137, -1) % 13 - 2)[
        :, ::2
    ]
    ids[0] = -1
    ids[1] = len(table)
    output = torch.empty((len(ids),), dtype=table.dtype, device=device)
    kernel(ids, table, output)
    valid = (ids >= 0) & (ids < len(table))
    gathered = torch.where(valid, table[ids.clamp(0, len(table) - 1)], identity)
    torch.testing.assert_close(output, reference(gathered, dim=1), rtol=0, atol=0)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("width", [1, 4, 5])
def test_column_gather_handles_partial_blocks_and_table_resizing(device, width):
    kernel = DEFAULT_COMPILER.materialize(_compile(_column_sum, width))

    for rows, vocab, channels in ((3, 11, 7), (131, 13, 9), (1, 3, 1)):
        table = torch.arange(vocab * channels * 2, dtype=torch.float32, device=device)
        table = table.reshape(vocab, -1)[:, ::2]
        ids = torch.arange(rows * width, device=device).reshape(rows, width) % vocab
        out = torch.full((rows, channels * 2), 99.0, device=device)
        kernel(ids, table, out[:, ::2])
        torch.testing.assert_close(out[:, ::2], table[ids].sum(1), rtol=0, atol=0)
        assert (out[:, 1::2] == 99).all()
