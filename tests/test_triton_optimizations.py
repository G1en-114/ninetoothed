import ast
from textwrap import dedent
from types import SimpleNamespace

import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor, block_size
from ninetoothed.backends.emitters.triton_optimizations import optimize_body
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest


def _optimize(body):
    return optimize_body(
        dedent(body),
        index_names={"index", "offsets", "B", "unknown_tile"},
        positive_tiles={"B"},
        reserved_names={"_nt_load_0"},
    )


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
    assert "0 < 1" in _optimize("result = (0 < 1) & (1 > 0)")


@pytest.mark.parametrize("divisor", ("unknown_tile", "0", "-2", "2.0", "2147483648"))
def test_roundtrip_requires_proven_positive_int32_tile(divisor):
    original = f"result = (index // ({divisor})) * ({divisor}) + index % ({divisor})"
    assert _optimize(original) == original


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
