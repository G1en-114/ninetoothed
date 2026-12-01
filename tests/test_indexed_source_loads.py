import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from tests.utils import get_available_devices


def _arrangement(index, table, out):
    return index.tile((4, 4)), table, out.tile((4, -1))


def _indexed_sum(index, table, out):
    values = table.source[index[:, None], out.offsets(1)[None, :, None]]
    out = ntl.sum(values, axis=-1)  # noqa: F841


def _indexed_min(index, table, out):
    values = table.source[index[:, None, :], out.offsets(1)[None, :, None]]
    out = ntl.min(values, axis=-1)  # noqa: F841


def _lookup_arrangement(index, table, out):
    return index.tile((4,)), table, out.tile((4,))


def _lookup(index, table, out):
    out = table.source[index]  # noqa: F841


def _lookup_with_replacement(index, table, out):
    selected = ntl.where(index.offsets(0) < index.source.shape[0], index, 1)
    out = table.source[selected]  # noqa: F841


def _compile(application):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_arrangement,
            application=application,
            tensors=(Tensor(2), Tensor(2), Tensor(2)),
            backend="triton",
            max_num_configs=1,
        )
    )


def test_indexed_source_retains_broadcast_shape_in_reduction():
    compilation = _compile(_indexed_sum)
    extract, reduction = [
        op
        for op in compilation.kernel.ssa.blocks[0].operations
        if op.opcode in {"tensor.extract", "reduce.sum"}
    ]

    assert extract.results[0].type.shape[::2] == ("4", "4")
    assert reduction.results[0].type.shape == extract.results[0].type.shape[:-1]
    schedule = compilation.artifact.metadata["ssa_schedule"]["reduction"]
    assert schedule["mode"] == "row-vector"
    table_extents = compilation.kernel.tensors[1].attrs["source_shape"]
    assert all(
        str(extent) not in str(schedule["program_constraints"])
        for extent in table_extents
    )


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    ("application", "reference"),
    ((_indexed_sum, torch.sum), (_indexed_min, torch.amin)),
)
def test_indexed_source_reduction_masks_partial_index_tile(
    device, application, reference
):
    compilation = _compile(application)
    kernel = DEFAULT_COMPILER.materialize(compilation)
    index = torch.arange(27, dtype=torch.int64, device=device).reshape(9, 3) % 11
    table = torch.arange(1, 11 * 14 + 1, device=device, dtype=torch.float32).reshape(
        11, 14
    )[:, ::2]
    out = torch.full((9, 7), float("nan"), device=device)

    kernel(index, table, out)

    torch.testing.assert_close(out, reference(table[index], dim=1), rtol=0, atol=0)


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize(
    ("application", "last_index"), ((_lookup, 0), (_lookup_with_replacement, 1))
)
def test_source_lookup_uses_computed_indices_in_partial_tile(
    device, application, last_index
):
    kernel = DEFAULT_COMPILER.materialize(
        CompileRequest(
            arrangement=_lookup_arrangement,
            application=application,
            tensors=(Tensor(1, other=0), Tensor(1, other=0), Tensor(1)),
            backend="triton",
            max_num_configs=1,
        )
    )
    index = torch.tensor([4, 2, 3], device=device, dtype=torch.int64)
    table = torch.arange(10, 20, device=device, dtype=torch.float32)
    out = torch.full((4,), float("nan"), device=device)

    kernel(index, table, out)

    torch.testing.assert_close(out, table[[4, 2, 3, last_index]])
