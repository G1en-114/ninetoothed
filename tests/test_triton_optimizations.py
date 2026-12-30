import ast
import importlib.util
import tempfile
from pathlib import Path
from textwrap import dedent
from types import SimpleNamespace

import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size
from ninetoothed.backends.emitters.triton_optimizations import (
    canonicalize_masks_and_broadcast_loads,
    fuse_dot_accumulators,
    optimize_body,
)
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest


def _optimize(body, *, positive_tiles=frozenset({"B"})):
    return optimize_body(
        dedent(body),
        index_names={"index", "offsets", "B", "unknown_tile"} | set(positive_tiles),
        positive_tiles=set(positive_tiles),
        reserved_names={"_nt_load_0"},
    )


def test_dot_accumulator_fusion_requires_single_use_and_fp32_initializer():
    body = """\
acc = tl.full((64, 64), 0.0, tl.float32)
for k in range(4):
    product = tl.dot(a, b)
    next_value = acc + product
    acc = next_value
"""
    fused = fuse_dot_accumulators(body)
    assert "tl.dot(a, b, acc)" in fused
    assert "next_value = product" in fused
    assert fuse_dot_accumulators(
        body.replace("tl.float32", "tl.float16")
    ) == body.replace("tl.float32", "tl.float16")
    assert fuse_dot_accumulators(
        body.replace(
            "    acc = next_value", "    extra = product\n    acc = next_value"
        )
    ) == body.replace(
        "    acc = next_value", "    extra = product\n    acc = next_value"
    )
    mixed = body.replace(
        "tl.full((64, 64), 0.0, tl.float32)",
        "tl.where(condition, tl.full((64, 64), 0.0, tl.float32), tl.full((64, 64), 0.0, tl.float16))",
    )
    assert fuse_dot_accumulators(mixed) == mixed


def test_dot_accumulator_fusion_rejects_loop_and_branch_overwrites():
    base = "acc = tl.full((64, 64), 0, tl.float32)\nfor k in range(4):\n    d = tl.dot(a, b)\n    next_acc = acc + d\n    acc = next_acc\n"
    assert "tl.dot(a, b, acc)" in fuse_dot_accumulators(base)
    narrowed = base.replace("    d =", "    acc = acc.to(tl.float16)\n    d =")
    assert fuse_dot_accumulators(narrowed) == narrowed
    branched = base.replace("for k", "if flag:\n    acc = acc.to(tl.float16)\nfor k")
    assert fuse_dot_accumulators(branched) == branched
    overwritten = base.replace(
        "    d =", "    acc = tl.full((64, 64), 2, tl.float32)\n    d ="
    )
    assert fuse_dot_accumulators(overwritten) == overwritten
    aliased_end = base.replace("acc = next_acc", "acc = other_acc")
    assert fuse_dot_accumulators(aliased_end) == aliased_end


def _canonical(body, *, outer=()):
    return canonicalize_masks_and_broadcast_loads(
        dedent(body),
        nonnegative_names={"k", "i", "j", "M", "N", "B"},
        positive_tiles={"B", "N"},
        outer_grid_bounds=outer,
    )


def test_outer_grid_bound_checks_inner_divisor():
    body = (
        "v = tl.load(p, mask=(tl.program_id(0) // 2 < M) & (i[:, None] < M), other=0.0)"
    )
    assert "// 2 < M" in _canonical(body, outer=("M", "N"))
    matching = body.replace("// 2", "// N")
    assert "// N < M" not in _canonical(matching, outer=("M", "N"))


def test_mask_facts_invalidate_across_loop_and_branch_assignments():
    body = """\
    for step in range(2):
        k = k - 5
        v = tl.load(p, mask=(k >= 0) & (i[:, None] < M), other=0.0)
    if flag:
        k = k - 100
    w = tl.load(p, mask=(k >= 0) & (i[:, None] < M), other=0.0)
    """
    assert _canonical(body).count("k >= 0") == 2


def test_unknown_broadcast_rank_and_mixed_axis_clause_are_kept():
    high_rank = "v = tl.load(p + i[:, None, None], mask=(i[:, None, None] < M) & (j[None, None, :] >= 0), other=0.0)"
    assert "j[None, None, :] >= 0" in _canonical(high_rank)
    mixed = "v = tl.load(p + i[:, None], mask=(i[:, None] < M) & (i[:, None] + j[None, :] < N), other=0.0)"
    assert "_nt_where_like" not in _canonical(mixed)


def test_hoisted_load_uses_dtype_preserving_where():
    body = "v = tl.load(p + j[None, :], mask=(j[None, :] < N) & (i[:, None] < M), other=0.0)"
    result = _canonical(body)
    assert "_nt_where_like(" in result


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_integer_broadcast_load_hoisting_preserves_int32_on_cuda():
    body = _canonical("""\
    i = tl.arange(0, 32)
    j = tl.arange(0, 32)
    v = tl.load(p + j[None, :], mask=(j[None, :] < 32) & (i[:, None] < M), other=0.0)
    tl.store(out + i[:, None] * 32 + j[None, :], v)
    """)
    assert "_nt_where_like(" in body
    source = (
        "import triton\nimport triton.language as tl\n"
        "@triton.jit\ndef _nt_where_like(condition, value, other):\n"
        "    return tl.where(condition, value, tl.full((), other, value.dtype))\n"
        "@triton.jit\ndef kernel(p, out, M):\n"
        + "\n".join("    " + line for line in body.splitlines())
        + "\n"
    )

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "int_load_hoist.py"
        path.write_text(source)
        spec = importlib.util.spec_from_file_location("int_load_hoist", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        values = torch.arange(32, device="cuda", dtype=torch.int32) + 2**25
        output = torch.empty((32, 32), device="cuda", dtype=torch.int32)
        module.kernel[(1,)](values, output, 17)

    expected = values.expand(32, -1).clone()
    expected[17:] = 0
    assert torch.equal(output, expected)


@pytest.mark.parametrize(
    "expression",
    (
        "(index // B) * B + index % B",
        "index % B + B * (index // B)",
        "((index // 3) * 3 + (index % 3)) * 1 + 0",
        "0 + 1 * (index // 1)",
        "(offsets[:, None] % B) + (offsets[:, None] // B) * B",
    ),
)
def test_index_identities_preserve_value_and_shape(expression):
    source = _optimize(f"result = {expression}")
    expected = "offsets[:, None]" if "offsets" in expression else "index"
    assert ast.unparse(ast.parse(source)) == f"result = {expected}"

    index = torch.arange(-9, 15, dtype=torch.int32)
    scope = {"index": index, "offsets": index, "B": 4}
    exec(source, scope)
    torch.testing.assert_close(scope["result"], eval(expression, scope))


def test_zero_terms_keep_block_shape_and_broadcasting():
    source = _optimize("result = (offsets[:, None] % 1) + (0 * offsets[None, :])")
    assert "%" not in source
    offsets = torch.arange(5, dtype=torch.int32)
    scope = {"offsets": offsets}
    exec(source, scope)
    torch.testing.assert_close(scope["result"], torch.zeros((5, 5), dtype=torch.int32))
    assert _optimize("result = 0 * offsets") == "result = 0 * offsets"
    assert _optimize("result = offsets - offsets") == "result = offsets - offsets"


def test_integer_offsets_and_tile_bound_require_complete_guards():
    assert (
        ast.unparse(
            ast.parse(_optimize("result = (index - (B - 1) - 1 + B - 1) // B + 1"))
        )
        == "result = (index - 1) // B + 1"
    )
    bound = "(index // B < (end - 1) // B + 1)"

    for guards in ("(index < end)", "(index >= 0)"):
        assert bound in _optimize(f"result = {guards} & {bound}")

    source = _optimize(f"result = (index < end) & (index >= 0) & {bound}")
    assert "index // B <" not in source
    assert "0 < 1" not in _optimize("result = (0 < 1) & (index < end)")
    assert "0 < 1" in _optimize("result = (0 < 1)")
    assert _optimize("result = (0 < 1) & (1 > 0)").count("<") == 0


@pytest.mark.parametrize("divisor", ("unknown_tile", "0", "-2", "2.0", "2147483648"))
def test_roundtrip_requires_proven_positive_int32_tile(divisor):
    original = f"result = (index // ({divisor})) * ({divisor}) + index % ({divisor})"
    result = _optimize(original)

    if divisor == "-2":
        assert "// -2" in result and "% -2" in result
    else:
        assert result == original


def test_integer_identities_are_not_applied_to_unknown_values():
    source = "result = (scalar // 1) + scalar % 1 + scalar * 1 + 0"
    assert _optimize(source) == source


def test_paired_division_and_modulo_preserve_signed_int32_values():
    source = _optimize("quotient = index // B\nremainder = index % B")
    assert source.count("//") == 1
    assert "%" not in source
    index = torch.arange(-17, 18, dtype=torch.int32)
    scope = {"index": index, "B": 4}
    exec(source, scope)
    torch.testing.assert_close(scope["quotient"], index // 4)
    torch.testing.assert_close(scope["remainder"], index % 4)
    assert scope["remainder"].dtype == index.dtype


def test_integer_cse_respects_rebinding_and_control_flow():
    source = _optimize(
        "first = index // B\nindex = index + 1\nsecond = index // B\n"
        "if flag:\n    branch = index // B\n"
        "for step in range(2):\n    loop = index // B\n"
    )
    assert "_nt_div_" not in source
    assert source.count("//") == 4


def test_repeated_multidimensional_tile_counts_share_division():
    source = _optimize(
        "a = (index - 1) // B + 1\nb = (index - 1) // B + 1\nc = (index - 1) // B + 1\n"
    )
    assert source.count("//") == 1
    assert source.count("_nt_div_") == 4


@pytest.mark.parametrize("dimensions", (2, 3, 4))
def test_strided_multidimensional_indices_share_division(dimensions):
    expressions = [f"axis_{axis} = index // B" for axis in range(dimensions)]
    expressions += [f"lane_{axis} = index % B" for axis in range(dimensions)]
    source = _optimize("\n".join(expressions))
    assert source.count("//") == 1
    assert "%" not in source


def test_mask_retains_real_bounds_and_removes_only_duplicates_and_implied_terms():
    source = _optimize(
        "result = (index < end) & (index >= 0) & (index % B >= 0) "
        "& (index // B >= 0) & (index % B < B) & (index // B < rows) & (index < end)"
    )
    assert ast.unparse(ast.parse(source)) == (
        "result = (index < end) & (index >= 0) & (index // B < rows)"
    )
    original = "result = (index % B >= 0) & (index % B < B) & (index < end)"
    assert _optimize(original) == original
    assert ast.unparse(ast.parse(_optimize("result = condition & condition"))) == (
        "result = condition"
    )


def test_load_cse_handles_embedded_calls_and_runs_once_per_straight_line_block():
    source = _optimize(
        """\
        comparison = tl.load(ptr + ((index // B) * B + index % B), mask=valid, other=0) < 0
        negated = -tl.load(ptr + index, mask=valid, other=0)
        result = tl.where(comparison, negated, tl.load(ptr + index, mask=valid, other=0))
        """
    )
    assert source.count("tl.load(") == 1
    assert "_nt_load_1 = tl.load(" in source
    assert source.count("_nt_load_1") == 4


@pytest.mark.parametrize("conversion", ("float('inf')", "int('1')"))
def test_constant_conversion_allows_load_cse_through_reduction_identity(conversion):
    load = f"tl.load(x + index, mask=valid, other=-{conversion})"
    source = _optimize(
        f"first = {load}\n"
        f"identity = _nt_reduction_identity(({load}).dtype, 'max', ())\n"
        f"last = {load}\n"
    )
    assert source.count("tl.load(") == 1
    assert source.count("_nt_load_1") == 4
    ast.parse(source)


def test_scalar_folding_reaches_fixed_point_without_erasing_vector_shape():
    source = _optimize(
        "result = tl.program_id(0) // (((31)) // 32 + 1) "
        "+ tl.program_id(0) % 1 * 32 + 0 * 32"
    )
    assert ast.unparse(ast.parse(source)) == "result = tl.program_id(0)"
    assert ast.unparse(ast.parse(_optimize("result = 0 // B + 0 % B"))) == (
        "result = 0"
    )
    assert ast.unparse(ast.parse(_optimize("result = +3 + -2"))) == "result = 1"
    vector = _optimize("result = offsets % 1")
    assert "offsets * 0" in vector
    assert _optimize("result = 0 * offsets") == "result = 0 * offsets"


def test_2d_tile_coordinates_simplify_only_when_broadcast_axes_survive():
    row = "tl.arange(0, 32)[:, None]"
    column = "tl.arange(0, 32)[None, :]"
    linear = f"({row} * 32 + {column})"
    quotient, remainder = f"{linear} // 32", f"{linear} % 32"
    isolated = _optimize(f"result = {quotient}")
    assert "// 32" in isolated
    pointer = _optimize(
        f"result = ptr + ({quotient}) * stride_0 + ({remainder}) * stride_1"
    )
    assert "//" not in pointer and "%" not in pointer
    assert row in pointer and column in pointer
    mask = _optimize(f"result = ({quotient} < rows) & ({remainder} < columns)")
    assert "//" not in mask and "%" not in mask
    assert row in mask and column in mask
    assert "//" not in _optimize(f"result = (0 * 32 + {column}) // 32 + {column}")


def test_symbolic_tile_coordinates_preserve_pointer_and_mask_axes():
    row = "tl.arange(0, BLOCK_SIZE_0)[:, None]"
    column = "tl.arange(0, BLOCK_SIZE_1)[None, :]"
    linear = f"({row} * BLOCK_SIZE_1 + {column})"
    quotient = f"{linear} // BLOCK_SIZE_1"
    remainder = f"{linear} % BLOCK_SIZE_1"
    tiles = {"BLOCK_SIZE_0", "BLOCK_SIZE_1"}
    pointer = _optimize(
        f"tl.store(out + ({quotient}) * stride_0 + ({remainder}) * stride_1, value)",
        positive_tiles=tiles,
    )
    assert "// BLOCK_SIZE_1" not in pointer
    assert "% BLOCK_SIZE_1" not in pointer
    assert row in pointer and column in pointer
    mask = _optimize(
        f"mask = ({quotient} < M) & ({remainder} < N)", positive_tiles=tiles
    )
    assert "// BLOCK_SIZE_1" not in mask
    assert "% BLOCK_SIZE_1" not in mask
    assert row in mask and column in mask
    assert "// BLOCK_SIZE_1" in _optimize(f"result = {quotient}", positive_tiles=tiles)
    assert "// BLOCK_SIZE_1" in _optimize(
        f"result = ptr + ({quotient}) * stride_0 + ({remainder}) * stride_1",
        positive_tiles={"BLOCK_SIZE_0"},
    )
    bias = _optimize(
        f"result = tl.load(bias + ((tl.program_id(0) % N) * BLOCK_SIZE_1 "
        f"+ ({remainder})) * stride_0, mask=({column} < N), other=0)",
        positive_tiles=tiles,
    )
    assert "% BLOCK_SIZE_1" in bias


def test_symbolic_arange_mask_pruning_keeps_last_axis_reference():
    row = "tl.arange(0, BLOCK_SIZE_0)[:, None]"
    column = "tl.arange(0, BLOCK_SIZE_1)[None, :]"
    tiles = {"BLOCK_SIZE_0", "BLOCK_SIZE_1"}
    source = _optimize(
        f"mask = ({row} >= 0) & ({row} < M) & ({column} >= 0) "
        f"& ({column} < BLOCK_SIZE_1) & ({column} < N)",
        positive_tiles=tiles,
    )
    assert f"{row} >= 0" not in source
    assert f"{column} >= 0" not in source
    assert f"{column} < BLOCK_SIZE_1" not in source
    assert f"{row} < M" in source and f"{column} < N" in source
    assert f"{column} < BLOCK_SIZE_1" in _optimize(
        f"mask = ({column} >= 0) & ({column} < BLOCK_SIZE_1)",
        positive_tiles=tiles,
    )


def test_scalar_zero_product_in_gemm_loop_simplifies():
    source = _optimize(
        "for vacc_i in range(4):\n    k_index = tl.program_id(0) % B * 0 * B + vacc_i\n"
    )
    assert "* 0" not in source
    assert ast.unparse(ast.parse(source)).endswith("k_index = vacc_i")


def test_tiled_gemm_store_has_no_vector_tile_division():
    from tests.test_matmul import application, arrangement

    compilation = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=(Tensor(2), Tensor(2), Tensor(2)),
            backend="triton",
            max_num_configs=1,
        )
    )
    source = compilation.artifact.primary_source
    assert (
        compilation.artifact.metadata["ssa_schedule"]["granularity"] == "blocked-linalg"
    )
    stores = (
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tl"
        and node.func.attr == "store"
    )
    pointers = [store.args[0] for store in stores]
    assert pointers
    assert not any(
        isinstance(part, ast.BinOp)
        and isinstance(part.op, (ast.FloorDiv, ast.Mod))
        and isinstance(part.right, ast.Name)
        and part.right.id.startswith("BLOCK_SIZE")
        and any(
            isinstance(inner, ast.Call)
            and isinstance(inner.func, ast.Attribute)
            and inner.func.attr == "arange"
            for inner in ast.walk(part.left)
        )
        for pointer in pointers
        for part in ast.walk(pointer)
    )


@pytest.mark.parametrize("product", ("{row} * 32", "32 * {row}"))
@pytest.mark.parametrize("reverse", (False, True))
def test_tile_coordinate_accepts_both_product_and_sum_orders(product, reverse):
    row = "tl.arange(0, 32)[:, None]"
    column = "tl.arange(0, 16)[None, :]"
    term = product.format(row=row)
    linear = f"{column} + {term}" if reverse else f"{term} + {column}"
    source = _optimize(
        f"result = ptr + (({linear}) // 32) * s0 + (({linear}) % 32) * s1"
    )
    assert "//" not in source and "%" not in source
    assert row in source and column in source


def test_tile_coordinate_rejects_lanes_outside_divisor():
    row = "tl.arange(0, 32)[:, None]"
    column = "tl.arange(0, 64)[None, :]"
    linear = f"{row} * 32 + {column}"
    source = _optimize(
        f"result = ptr + (({linear}) // 32) * s0 + (({linear}) % 32) * s1"
    )
    assert "// 32" in source
    assert column in source


def test_true_mask_bounds_keep_the_last_reference_to_each_vector_axis():
    column = "tl.arange(0, 32)[None, :]"
    source = _optimize(
        f"result = ({column} >= 0) & ({column} < 32) "
        "& (tl.program_id(0) >= 0) & (0 < 1) & (0 >= 0)"
    )
    assert ast.unparse(ast.parse(source)) == f"result = {column} < 32"
    assert f"{column} < 32" in _optimize(
        f"result = ({column} < 32) & (tl.program_id(0) >= 0)"
    )
    assert f"{column} >= 0" in _optimize(
        f"result = ({column} >= 0) & (tl.program_id(0) >= 0)"
    )


def test_load_cse_crosses_pure_math_and_helpers():
    load = "tl.load(ptr + index, mask=valid, other=0)"
    source = _optimize(
        f"before = {load}\n"
        "middle = tl.exp(_nt_exp_input(before)) + tl.math.sqrt(before) + libdevice.tanh(before)\n"
        f"after = {load}\n"
    )
    assert source.count("tl.load(") == 1


@pytest.mark.parametrize(
    "barrier",
    (
        "tl.store(alias, before)",
        "tl.atomic_add(alias, before)",
        "tl.rand(1)",
        "unknown(before)",
        "index = index + 1",
    ),
)
def test_pure_math_does_not_hide_effect_barriers(barrier):
    load = "tl.load(ptr + index)"
    source = _optimize(
        f"before = {load}\nvalue = tl.exp(before)\neffect = {barrier}\nafter = {load}"
    )
    assert source.count("tl.load(") == 2


@pytest.mark.parametrize(
    "barrier",
    (
        "tl.store(alias + index, value)",
        "previous = tl.atomic_add(alias + index, value)",
        "if flag:\n    tl.store(alias + index, value)",
        "for step in range(3):\n    tl.store(alias + index, value)",
        "unknown_effect(alias)",
        "index = index + 1",
        "valid = index < end",
        "value = tl.load(alias, volatile=True)",
    ),
)
def test_load_cse_does_not_cross_effects_boundaries_or_rebindings(barrier):
    load = "tl.load(ptr + index, mask=valid, other=0)"
    source = _optimize(f"before = {load}\n{barrier}\nafter = {load}\n")
    assert source.count(load) == 2


def test_load_cse_observes_store_through_aliased_argument():
    source = _optimize(
        """\
        before = tl.load(ptr)
        tl.store(alias, before + 1)
        after = tl.load(ptr)
        """
    )
    memory = {0: 10}
    tl = SimpleNamespace(load=memory.__getitem__, store=memory.__setitem__)
    scope = {"tl": tl, "ptr": 0, "alias": 0}
    exec(source, scope)
    assert (scope["before"], scope["after"]) == (10, 11)


def test_load_cse_does_not_merge_different_pointer_mask_or_other():
    source = _optimize(
        """\
        first = tl.load(ptr + index, mask=valid, other=0)
        second = tl.load(ptr + index, mask=valid, other=1)
        third = tl.load(ptr + index, mask=other_valid, other=0)
        fourth = tl.load(other_ptr + index, mask=valid, other=0)
        """
    )
    assert source.count("tl.load(") == 4


def test_load_cse_stays_inside_each_branch_and_loop_body():
    source = _optimize(
        """\
        first = tl.load(ptr)
        if flag:
            left = tl.load(ptr)
            twice = tl.load(ptr) + left
        else:
            right = tl.load(ptr)
        for step in range(3):
            iteration = tl.load(ptr) + tl.load(ptr)
        last = tl.load(ptr)
        """
    )
    tree = ast.parse(source)
    loop = next(node for node in tree.body if isinstance(node, ast.For))
    assert source.count("tl.load(") == 5
    assert "tl.load(" in ast.unparse(loop.body[0])


_TILE = block_size()


def _pointwise_tiles(*tensors):
    return tuple(tensor.tile((_TILE,)) for tensor in tensors)


def _abs(x, out):
    out = ntl.where(x < 0.0, -x, x)  # noqa: F841


def _add(x, y, out):
    out = x + y  # noqa: F841


def _clamp(x, out):
    out = ntl.minimum(ntl.maximum(x, -1.0), 1.0)  # noqa: F841


def _clamp_where(x, out):
    lower = ntl.where(x < -1.0, -1.0, x)
    out = ntl.where(lower > 1.0, 1.0, lower)  # noqa: F841


def _silu(x, out):
    out = x / (1 + ntl.exp(-x))  # noqa: F841


def _compile(application, count, profile):
    return DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=_pointwise_tiles,
            application=application,
            tensors=tuple(Tensor(1) for _ in range(count)),
            backend="triton",
            platform=profile,
            max_num_configs=1,
        )
    )


@pytest.mark.parametrize("profile", ("generic", "ascend-910b4"))
@pytest.mark.parametrize(
    ("application", "count", "divisions", "loads"),
    (
        (_abs, 2, 1, 2),
        (_add, 3, 1, 4),
        (_clamp, 2, 1, 2),
        (_clamp_where, 2, 1, 2),
        (_silu, 2, 1, 2),
    ),
)
def test_pointwise_source_simplifies_tiled_index_and_loads(
    profile, application, count, divisions, loads
):
    source = _compile(application, count, profile).artifact.primary_source
    kernel = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name.endswith("_kernel")
    )
    body = ast.unparse(kernel)
    assert body.count("tl.load(") == loads
    assert body.count("//") == divisions + (profile == "ascend-910b4")
    assert "%" not in body
    assert "tl.load(x + index," in body


def test_coarsened_softmax_compiles_with_one_load_and_no_vector_division():
    from tests.test_row_coarsening import _cases

    arrangement, application, tensors = _cases(32)["softmax"]
    artifact = DEFAULT_COMPILER.compile(
        CompileRequest(
            arrangement=arrangement,
            application=application,
            tensors=tensors,
            backend="triton",
            max_num_configs=1,
            kernel_name="optimized_softmax",
        )
    ).artifact
    assert artifact.metadata["row_coarsening"] == {"rows": 32}
    tree = ast.parse(artifact.primary_source)
    kernel = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "optimized_softmax_kernel"
    )
    loads = [
        node
        for node in ast.walk(kernel)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load"
    ]
    assert len(loads) == 1
    assert not any(
        isinstance(node, ast.BinOp)
        and isinstance(node.op, (ast.FloorDiv, ast.Mod))
        and any(
            isinstance(part, ast.Call)
            and isinstance(part.func, ast.Attribute)
            and part.func.attr == "arange"
            for part in ast.walk(node.left)
        )
        for node in ast.walk(kernel)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("stride", (1, 2))
@pytest.mark.parametrize(
    ("application", "reference"),
    ((_abs, torch.abs), (_clamp_where, lambda x: x.clamp(-1, 1))),
)
def test_optimized_pointwise_inplace_with_tail(application, reference, stride):
    storage = torch.linspace(-3, 3, steps=547, device="cuda")
    x = storage[::stride]
    expected = storage.clone()
    expected[::stride] = reference(x)
    DEFAULT_COMPILER.materialize(_compile(application, 2, "generic"))(x, x)
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)


def test_tile_coordinate_rewrite_rejects_possibly_negative_factors():
    negative_sub = (
        "result = (((index - 1) * B + tl.arange(0, B)) // B) * 8"
        " + (((index - 1) * B + tl.arange(0, B)) % B)"
    )
    negative_usub = (
        "result = (((-index) * B + tl.arange(0, B)) // B) * 8"
        " + (((-index) * B + tl.arange(0, B)) % B)"
    )
    nonnegative = (
        "result = ((index * B + tl.arange(0, B)) // B) * 8"
        " + ((index * B + tl.arange(0, B)) % B)"
    )

    assert "//" in _optimize(negative_sub)
    assert "//" in _optimize(negative_usub)
    assert (
        ast.unparse(ast.parse(_optimize(nonnegative)))
        == "result = index * 8 + tl.arange(0, B)"
    )


def test_rewrite_2d_coordinates_can_be_disabled():
    body = (
        "result = ((index * B + tl.arange(0, B)) // B) * 8"
        " + ((index * B + tl.arange(0, B)) % B)"
    )
    disabled = optimize_body(
        body,
        index_names={"index", "B"},
        positive_tiles={"B"},
        reserved_names=(),
        rewrite_2d_coordinates=False,
    )
    enabled = optimize_body(
        body,
        index_names={"index", "B"},
        positive_tiles={"B"},
        reserved_names=(),
        rewrite_2d_coordinates=True,
    )

    assert "//" in disabled
    assert ast.unparse(ast.parse(enabled)) == "result = index * 8 + tl.arange(0, B)"


def test_gather_reuses_one_index_across_address_and_bounds():
    row = "tl.load(ids + index, mask=valid, other=0)"
    body = _optimize(
        f"value = tl.load(data + {row} * B, mask=({row} >= 0) & ({row} < size), other=0)\n"
        f"result = tl.where({row} < size, value, 0)\n"
    )
    assert body.count("tl.load(ids") == 1
    assert body.count("tl.load(data") == 1
    assert body.count("_nt_load_1") == 5
    ast.parse(body)


@pytest.mark.parametrize(
    "barrier",
    (
        "tl.store(alias + index, value)",
        "index = index + 1",
        "result = tl.load(other + index, volatile=True)",
        "result = unknown(value)",
    ),
)
def test_gather_cse_observes_effects_and_changed_indices(barrier):
    row = "tl.load(ids + index)"
    gather = f"tl.load(data + {row}, mask={row} < size, other=0)"
    body = _optimize(f"value = {gather}\n{barrier}\nnext_value = {gather}\n")
    assert body.count("tl.load(ids") == 2
    assert body.count("tl.load(data") == 2
    ast.parse(body)


def test_nested_volatile_or_unknown_load_prevents_hoisting():
    for row in ("tl.load(ids, volatile=True)", "unknown(tl.load(ids))"):
        body = _optimize(f"value = tl.load(data + {row}, mask={row} < size)\n")
        assert body.count("tl.load(ids") == 2
        assert "_nt_load_" not in body


@pytest.mark.parametrize(
    "lane", ("tl.arange(0, 16)[None, :]", "tl.arange(0, B)[:, None]")
)
def test_bounded_lane_arithmetic_preserves_broadcast_shape(lane):
    divisor = "B" if "B" in lane else "32"
    result = _optimize(
        f"remainder = {lane} % {divisor}\nquotient = {lane} // {divisor}"
    )
    assert "//" not in result and "%" not in result
    namespace = {"tl": SimpleNamespace(arange=torch.arange), "B": 8}
    exec(result, namespace)
    expected = eval(lane, namespace)
    torch.testing.assert_close(namespace["remainder"], expected)
    torch.testing.assert_close(namespace["quotient"], torch.zeros_like(expected))
    assert "//" in _optimize(f"quotient = {lane} // 4")
    assert "%" in _optimize(f"remainder = {lane} % unknown_tile")


def test_vector_division_temporary_keeps_its_axis():
    body = optimize_body(
        "a = (offsets // B) * 0\nb = offsets // B\n",
        index_names={"offsets", "B"},
        positive_tiles={"B"},
        reserved_names=set(),
        simplify_cse_temporaries=True,
    )
    namespace = {"offsets": torch.arange(12)[:, None], "B": 4}
    exec(body, namespace)
    torch.testing.assert_close(namespace["a"], torch.zeros_like(namespace["offsets"]))
    torch.testing.assert_close(namespace["b"], namespace["offsets"] // 4)


def test_existing_temporary_name_does_not_imply_a_scalar():
    body = optimize_body(
        "_nt_div_0 = 1\n_nt_div_0 = offsets\na = _nt_div_0 * 0\n"
        "b = B // 2\nc = B // 2\n",
        index_names={"offsets", "B"},
        positive_tiles={"B"},
        reserved_names=set(),
        simplify_cse_temporaries=True,
    )
    namespace = {"offsets": torch.arange(12)[:, None], "B": 4}
    exec(body, namespace)
    torch.testing.assert_close(namespace["a"], torch.zeros_like(namespace["offsets"]))
    assert namespace["b"] == namespace["c"] == 2


def test_scatter_shares_index_inside_the_store_only():
    load = "tl.load(ids, mask=valid, other=-1)"
    source = _optimize(
        f"before = {load}\n"
        f"tl.store(base + {load}, 7, mask=({load} >= 0) & ({load} < size))\n"
        f"after = {load}\n"
    )
    assert source.count(load) == 3
    memory = {0: 0}
    reads = []

    def read(pointer, mask, other):
        reads.append(pointer)

        return memory[pointer] if mask else other

    def write(pointer, value, mask):
        if mask:
            memory[pointer] = value

    scope = {
        "tl": SimpleNamespace(load=read, store=write),
        "valid": True,
        "ids": 0,
        "base": 0,
        "size": 1,
    }
    exec(source, scope)
    assert reads == [0, 0, 0]
    assert (scope["before"], scope["after"]) == (0, 7)


@pytest.mark.parametrize(
    "effect",
    ("side_effect()", "tl.load(ids, volatile=True)", "tl.atomic_add(base, 1)"),
)
def test_scatter_with_an_effectful_argument_remains_untouched(effect):
    source = f"tl.store(base + tl.load(ids), {effect}, mask=tl.load(ids) < size)"
    assert _optimize(source) == source


@pytest.mark.parametrize(
    "body",
    [
        "v = tl.load(p + tl.load(ids + i % B), mask=i < B, other=0)",
        "tl.store(p + tl.load(ids + i % B), v, mask=i < B)",
    ],
)
def test_outer_mask_does_not_relax_bounds_of_a_nested_read(body):
    assert "ids + i % B" in _canonical(body)
