"""Opt-in block scheduling for small, straight-line reduction graphs.

Insert ``ssa.triton.block_reductions`` after the default schedule passes and
before target validation through ``CompileRequest.pipeline``. The default
pipeline is unchanged. Rejected graphs retain their original schedule, with
the reason recorded in ``schedule.block_reductions``.

``CompileRequest.pass_options`` can set ``max_block_elements`` (default 4096)
and ``max_total_elements`` (default 32768) for this pass. The latter bounds the
sum of SSA value sizes, conservatively estimating register pressure rather than
predicting occupancy. The block size also has a hard limit of 65536 elements.
These limits are candidate controls, not an automatic tuning policy.

Only FP32 reductions with explicit axes are scheduled. Parallel summation can
change rounding relative to the serial fallback; it is not bitwise equivalent.

A row-vector reduction whose arranged rows are a power-of-two meta block size,
as in ``x.tile((BLOCK, -1))`` with a small static row width, is also accepted
for the Triton default schedule (see ``parallel_block_rows``): each program then
reduces a ``(BLOCK, next_power_of_2(width))`` block instead of one row.  The row
budget uses the meta-parameter's upper bound, and columns padded past the width
are replaced by the reduction identity before every reduction.
"""

import os
from dataclasses import replace
from math import prod

from ninetoothed.backends.core import Target
from ninetoothed.compiler.passes import LANGUAGE_SPECIFIC, Pass
from ninetoothed.dtype import normalize_dtype
from ninetoothed.naming import is_meta

#: Element budget of one `(BLOCK, padded width)` block for meta row blocks,
#: e.g. 1024 rows of a width padded to 8.  A platform profile can lower it
#: through its `triton_parallel_block_max_elements` metadata.
MAX_PARALLEL_BLOCK_ELEMENTS = 8192
PARALLEL_BLOCK_PROFILE_KEY = "triton_parallel_block_max_elements"

_OPERATIONS = frozenset(
    {
        "arith.constant",
        # Dtype descriptors are compile-time metadata used by tensor casts.
        "dtype.constant",
        "dtype.of",
        "arith.add",
        "arith.sub",
        "arith.mul",
        "arith.div",
        "arith.neg",
        "arith.maximum",
        "arith.minimum",
        "math.exp",
        "math.exp2",
        "math.log",
        "math.log2",
        "math.sqrt",
        "math.rsqrt",
        "math.erf",
        "cmp.eq",
        "cmp.ne",
        "cmp.lt",
        "cmp.le",
        "cmp.gt",
        "cmp.ge",
        "select.where",
        "tensor.view",
        "linalg.transpose",
        "shape.dim",
        "index.offset",
        "tensor.cast",
        "reduce.sum",
        "reduce.max",
        "reduce.min",
        "mem.store",
    }
)


class TritonBlockReductions(Pass):
    """Evaluate bounded reduction graphs once per arranged output block."""

    name = "ssa.triton.block_reductions"
    category = LANGUAGE_SPECIFIC
    phase = "optimization"
    supported_backends = (Target.TRITON,)
    default_enabled = False

    def run(self, program, context):
        schedule = dict(program.metadata.get("schedule", {}))
        schedule["block_reductions"] = analyze_block_reductions(program, context)

        return replace(
            program, metadata=dict(program.metadata) | {"schedule": schedule}
        )


def analyze_block_reductions(program, context, *, allow_row_vector=False):
    """Check block legality, preserving row-vector schedules unless opted out."""
    options = dict(context.pass_options.get(TritonBlockReductions.name, {}))
    unknown = options.keys() - {"max_block_elements", "max_total_elements"}

    if unknown:
        raise ValueError(f"Unknown block reduction options: {sorted(unknown)}.")

    limits = {"max_block_elements": 4096, "max_total_elements": 32768} | options

    for name, value in limits.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Block reduction option `{name}` must be positive.")

    schedule = program.metadata.get("schedule", {})
    reason = _rejection(
        program, context, schedule, allow_row_vector=allow_row_vector, **limits
    )

    result = {
        "enabled": reason is None,
        "reason": reason or "bounded straight-line reduction graph",
        **limits,
    }

    if reason is None:
        rows = parallel_block_rows(schedule, context) if allow_row_vector else None
        static_block = (
            rows is None
            and allow_row_vector
            and not schedule.get("row_group", {}).get("enabled")
            and is_static_parallel_block(schedule, context)
        )

        if rows is not None:
            result["parallel_block"] = rows

            if any(
                op.opcode == "tensor.extract" for op in program.blocks[0].operations
            ):
                result["indexed_loads"] = True

        if static_block:
            result["static_parallel_block"] = True

        group = schedule.get("row_group", {}) if allow_row_vector else {}
        constraints = tuple(
            dict.fromkeys(
                (
                    *group.get("program_constraints", ()),
                    *_per_dimension_constraints(program, context),
                )
            )
        )

        if constraints:
            result["program_constraints"] = constraints

    return result


def _indexed_sources(operations, context, rows):
    """Identify tables used only by fully indexed loads in a row block.

    A source table has no tile of its own. Its physical extents do not
    participate in the grid or the SSA tile budget. Its indices and the
    gathered tile still have to pass all the usual domain and size checks.
    """
    extracts = [op for op in operations if op.opcode == "tensor.extract"]

    if not extracts:
        return frozenset()

    if rows is None:
        return None

    tensors = {tensor.name: tensor for tensor in context.tensors}
    sources = set()

    for op in extracts:
        source = tensors.get(op.operands[0])

        if (
            not op.attrs.get("source")
            or not op.attrs.get("index_broadcast")
            or source is None
            or source.layout is None
            or source.layout.levels
            or source.jagged_dim is not None
            or source.attrs.get("layout_operations")
            or len(op.operands) != source.ndim + 1
            or tuple(map(str, op.results[0].type.shape))
            != (rows["rows"], str(rows["width"]))
        ):
            return None

        sources.add(source.name)

    for op in operations:
        operands = op.operands[1:] if op.opcode == "tensor.extract" else op.operands

        if not sources.isdisjoint(operands):
            return None

    return sources


def _rejection(
    program,
    context,
    schedule,
    *,
    allow_row_vector,
    max_block_elements,
    max_total_elements,
):
    if context.resolved_target.backend != Target.TRITON:
        return "requires the Triton backend"

    if (
        schedule.get("reduction", {}).get("mode") == "row-vector"
        and not allow_row_vector
    ):
        return "preserve the existing row-vector schedule"

    operations = program.blocks[0].operations
    reductions = tuple(op for op in operations if op.opcode.startswith("reduce."))

    if not reductions:
        return "no reductions"

    rows = parallel_block_rows(schedule, context) if allow_row_vector else None
    sources = _indexed_sources(operations, context, rows)

    if sources is None or any(
        op.regions or (op.opcode not in _OPERATIONS and op.opcode != "tensor.extract")
        for op in operations
    ):
        return "unsupported operation or region"

    stores = tuple(op for op in operations if op.opcode == "mem.store")

    if len(stores) != 1 or stores[0] is not operations[-1]:
        return "requires one terminal store"

    store = stores[0]

    if set(store.attrs) - {"target", "target_shape"}:
        return "requires a whole arranged output store"

    output = store.operands[1]

    if any(
        output in op.operands
        and (not sources or op.opcode not in {"index.offset", "shape.dim"})
        for op in operations[:-1]
    ):
        return "output is also read"

    values = {value.name: value for value in program.inputs}
    values.update((value.name, value) for op in operations for value in op.results)

    if "target_shape" in store.attrs:
        target_shape = store.attrs["target_shape"]

        if not isinstance(target_shape, tuple) or _static_shape(target_shape) != (
            _static_shape(values[output].type.shape)
        ):
            return "store domain must match the arranged output shape"

    total_elements = 0
    group = schedule.get("row_group", {}) if allow_row_vector else {}
    reduction = schedule.get("reduction", {})
    static_block = (
        rows is None
        and allow_row_vector
        and not group.get("enabled")
        and is_static_parallel_block(schedule, context)
    )
    max_rank = 3 if static_block else 2

    for value in values.values():
        if value.name in sources:
            continue

        shape = _block_shape(value.type.shape, rows)

        if shape is None or len(shape) > max_rank:
            return "requires static rank-zero, rank-one, or rank-two values"

        if any(extent & (extent - 1) for extent in shape):
            return "requires power-of-two block dimensions"

        elements = prod(shape)

        if rows is not None:
            if elements > rows["max_elements"]:
                return "parallel row block element budget exceeded"

            total_elements += elements

            continue

        if static_block:
            # Static blocks cannot shrink their row count during tuning.
            if elements > min(max_block_elements, parallel_block_max_elements(context)):
                return "parallel row block element budget exceeded"

            total_elements += elements

            continue

        if group.get("enabled") and group.get("groups_per_tile", 1) > 1:
            parallel_axis = reduction["parallel_axes"][0]

            if len(shape) == len(reduction["value_shape"]) and shape[
                parallel_axis
            ] == int(reduction["parallel_shape"][0]):
                elements = elements // group["groups_per_tile"]

        if elements > min(max_block_elements, 65536):
            return "block element budget exceeded"

        total_elements += elements

    if total_elements > max_total_elements:
        return "total value element budget exceeded"

    if (
        rows is not None
        and rows["padded_width"] != rows["width"]
        and any(
            op.opcode == "tensor.view"
            and (
                not sources
                or tuple(map(str, values[op.operands[0]].type.shape)) != (rows["rows"],)
                or tuple(map(str, op.results[0].type.shape)) != (rows["rows"], "1")
            )
            for op in operations
        )
    ):
        # A view would reshape the padded block with the unpadded width.
        return "padded row blocks do not support views"

    if rows is not None and rows["padded_width"] != rows["width"]:
        stored = tuple(map(str, values[store.operands[0]].type.shape))

        if stored not in {(rows["rows"],), (rows["rows"], "1")}:
            # Padded columns of a stored row would address the next row.
            return "padded row blocks must store one value per row"

    for op in operations:
        if op.opcode == "tensor.view":
            parts = str(op.attrs.get("subscript", "")).strip("()").split(",")

            if op.attrs.get("source") or any(
                part.strip() not in {":", "None"} for part in parts
            ):
                return "only broadcast-axis views are supported"

    for op in reductions:
        shape = values[op.operands[0]].type.shape
        axis = op.attrs.get("axis")

        # An unresolved dtype is emitted with a dtype-generic identity, like
        # the row-vector path; checked row coarsening also accepts integer/bool
        # reductions because its block lowering matches the row-vector identity.
        allowed_dtypes = (
            {None, "float32", "int32", "uint32", "int64", "uint64", "bool"}
            if group.get("launch_checked_sizes")
            else {None, "float32"}
        )

        if normalize_dtype(op.results[0].type.dtype) not in allowed_dtypes:
            return "requires FP32 reduction results"

        if isinstance(axis, bool) or not isinstance(axis, int):
            return "requires an explicit reduction axis"

        if not shape or not -len(shape) <= axis < len(shape):
            return "requires a ranked reduction operand"

    tensors = {tensor.name: tensor for tensor in context.tensors}
    outer_sizes = set()
    validated_domains = (
        _validated_program_domains(reduction) if allow_row_vector else frozenset()
    )

    for value in program.inputs:
        if value.type.kind != "tensor" or value.name in sources:
            continue

        tensor = tensors.get(value.name)
        layout = None if tensor is None else tensor.layout

        if layout is None or len(layout.levels) != 1 or tensor.jagged_dim is not None:
            return "requires a single-level dense arranged layout"

        rendered = tuple(axis.render() for axis in layout.view_shape)
        outer = _static_shape(rendered)

        if outer is None:
            # A symbolic outer domain is legal when the row-vector schedule's
            # launch-time validator already proves it equal to the others.
            if _canonical_domain(rendered) in validated_domains:
                outer_sizes.add(validated_domains)
                continue

            # Under launch-checked row coarsening, ``_per_dimension_constraints``
            # equates every symbolic domain of the reference's rank with the
            # reference dimension by dimension at launch, and a mismatch falls
            # back to the uncoarsened kernel.  That proves this domain equal
            # to the reference, so it is legal when the reference is validated.
            reference = _reference_domain(program, context)

            if (
                group.get("launch_checked_sizes")
                and reference is not None
                and len(reference) == len(rendered)
                and _canonical_domain(reference) in validated_domains
            ):
                outer_sizes.add(validated_domains)
                continue

            if (
                group.get("launch_checked_sizes")
                and reference is not None
                and len(reference) == 2
                and _canonical_domain(reference) in validated_domains
                and _checked_broadcast_vector(tensor, context, group)
            ):
                outer_sizes.add(validated_domains)
                continue

            return "requires a static outer program domain"

        outer_sizes.add(prod(outer))

    if len(outer_sizes) != 1:
        return "input and output program domains differ"

    if output not in tensors or not values[output].type.shape:
        return "requires a ranked arranged output"

    if values[store.operands[0]].type.shape != values[output].type.shape:
        return "store value must match the arranged output shape"

    return None


def _per_dimension_constraints(program, context):
    """Equate symbolic outer domains of equal rank dimension by dimension.

    Block programs decompose the program id with each tensor's own outer
    shape, so equal products are not enough: ``(2, 50)`` and ``(100, 1)``
    would map one program to different tiles.  Static domains were already
    compared exactly; each symbolic domain of the reference's rank is paired
    with the reference (the first symbolic domain), one ``((a,), (b,))``
    constraint per differing dimension, for the launch-time validator.
    """
    domains = _symbolic_domains(program, context)
    constraints = []

    for reference in domains[:1]:
        for domain in domains[1:]:
            if len(domain) != len(reference):
                continue

            constraints.extend(
                ((actual,), (expected,))
                for actual, expected in zip(domain, reference)
                if _canonical_domain((actual,)) != _canonical_domain((expected,))
            )

    return tuple(constraints)


def _checked_broadcast_vector(tensor, context, group):
    """Prove a 1D tile reads one column vector for every program row."""
    import sympy

    attrs = tensor.attrs

    if (
        attrs.get("source_ndim") != 1
        or tuple(attrs.get("layout_operations") or ()) != ("expand", "tile")
        or tensor.layout is None
        or len(tensor.layout.value_accesses) != 1
    ):
        return False

    templates = tuple(attrs.get("access_templates") or ())

    if len(templates) != 1:
        return False

    offsets = tuple(templates[0].get("offsets", ()))

    if len(offsets) != 1:
        return False

    try:
        offset = sympy.sympify(offsets[0])
    except (sympy.SympifyError, TypeError):
        return False

    if sympy.Symbol("outer_index") in offset.free_symbols:
        return False

    row = next(
        (
            candidate
            for candidate in context.tensors
            if tuple(candidate.attrs.get("layout_operations") or ()) == ("tile",)
            and candidate.attrs.get("source_ndim") == 2
        ),
        None,
    )

    if row is None:
        return False

    source = tuple(map(str, attrs.get("source_shape", ())))
    row_source = tuple(map(str, row.attrs.get("source_shape", ())))
    constraints = tuple(group.get("program_constraints", ()))

    return (
        len(source) == 1
        and len(row_source) == 2
        and tuple(map(str, attrs.get("application_shape", ())))
        == tuple(map(str, row.attrs.get("application_shape", ())))[1:]
        and ((source[0],), (row_source[1],)) in constraints
        and (
            (tensor.layout.view_shape[0].render(),),
            (row.layout.view_shape[0].render(),),
        )
        in constraints
    )


def _reference_domain(program, context):
    """Return the domain ``_per_dimension_constraints`` compares others with."""
    domains = _symbolic_domains(program, context)

    return domains[0] if domains else None


def _symbolic_domains(program, context):
    tensors = {tensor.name: tensor for tensor in context.tensors}
    domains = []

    for value in program.inputs:
        tensor = tensors.get(value.name)

        if (
            value.type.kind != "tensor"
            or tensor is None
            or tensor.layout is None
            or not tensor.layout.levels
        ):
            continue

        rendered = tuple(axis.render() for axis in tensor.layout.view_shape)

        if _static_shape(rendered) is None:
            domains.append(rendered)

    return domains


def _canonical_domain(shape):
    import sympy

    try:
        return tuple(sympy.simplify(sympy.sympify(str(axis))) for axis in shape)
    except (sympy.SympifyError, TypeError):
        return tuple(str(axis) for axis in shape)


def _validated_program_domains(reduction):
    """Return outer domains equated by the row-vector launch validator.

    ``program_constraints`` pairs are checked at every launch (see the
    Triton materializer's row-vector validator), so all domains that appear
    in one connected set of constraints are equal whenever the kernel runs.
    Only a single connected set proves one shared domain; otherwise nothing
    is returned and symbolic domains stay rejected.
    """
    if reduction.get("mode") != "row-vector":
        return frozenset()

    constraints = tuple(reduction.get("program_constraints", ()))

    if not constraints:
        return frozenset()

    groups = []

    for actual, expected in constraints:
        pair = {_canonical_domain(actual), _canonical_domain(expected)}
        merged = [group for group in groups if group & pair]

        for group in merged:
            groups.remove(group)
            pair |= group

        groups.append(pair)

    return frozenset(groups[0]) if len(groups) == 1 else frozenset()


def is_static_parallel_block(schedule, context) -> bool:
    """Whether a row-vector reduction already tiles multiple static power-of-two rows."""
    reduction = schedule.get("reduction", {})

    if reduction.get("mode") != "row-vector" or schedule.get("row_group", {}).get(
        "enabled"
    ):
        return False

    value_shape = _static_shape(reduction.get("value_shape", ()))
    parallel_shape = _static_shape(reduction.get("parallel_shape", ()))

    if (
        value_shape is None
        or parallel_shape is None
        or not 2 <= len(value_shape) <= 3
        or prod(parallel_shape) < 2
    ):
        return False

    if any(extent & (extent - 1) for extent in value_shape):
        return False

    return prod(value_shape) <= parallel_block_max_elements(context)


def parallel_block_rows(schedule, context):
    """Describe a row-vector reduction over a meta block of rows, or ``None``.

    The single parallel axis must be axis 0 and a power-of-two meta-parameter
    with a known upper bound, and the reduced axis the last of a static rank-two
    ``(rows, width)`` value domain; such a schedule keeps one program per row.
    """
    reduction = schedule.get("reduction", {})

    if reduction.get("mode") != "row-vector" or schedule.get("row_group", {}).get(
        "enabled"
    ):
        return None

    parallel = tuple(map(str, reduction.get("parallel_shape", ())))
    value_shape = tuple(map(str, reduction.get("value_shape", ())))

    if (
        len(parallel) != 1
        or tuple(reduction.get("parallel_axes", ())) != (0,)
        or reduction.get("axis") != 1
        or len(value_shape) != 2
        or value_shape[0] != parallel[0]
        or not is_meta(parallel[0])
    ):
        return None

    try:
        width = int(value_shape[1])
    except ValueError:
        return None

    domain = dict(context.kernel_metadata.get("meta_domains", {})).get(parallel[0])

    if not domain or not domain.get("power_of_two"):
        return None

    upper = domain.get("upper")
    lower = domain.get("lower", 1)

    if (
        isinstance(upper, bool)
        or not isinstance(upper, int)
        or upper < 1
        or upper & (upper - 1)
        or isinstance(lower, bool)
        or not isinstance(lower, int)
        or width < 1
    ):
        return None

    padded_width = 1 << (width - 1).bit_length()
    max_elements = parallel_block_max_elements(context)
    # Tuning candidates are cut to this row count rather than rejecting the
    # schedule, so a smaller budget still gets row blocks.
    fitting = max_elements // padded_width
    max_rows = min(upper, 1 << (fitting.bit_length() - 1)) if fitting else 0

    if max_rows < max(lower, 1):
        return None

    return {
        "rows": parallel[0],
        "max_rows": max_rows,
        "width": width,
        "padded_width": padded_width,
        "max_elements": max_elements,
    }


def parallel_block_max_elements(context):
    """Return the platform's element budget for one meta row block."""
    target = getattr(context, "resolved_target", None)
    platform = getattr(target, "platform", None)
    value = dict(getattr(platform, "metadata", None) or {}).get(
        PARALLEL_BLOCK_PROFILE_KEY, MAX_PARALLEL_BLOCK_ELEMENTS
    )

    if "NINETOOTHED_TRITON_PARALLEL_BLOCK_MAX_ELEMENTS" in os.environ:
        value = int(os.environ["NINETOOTHED_TRITON_PARALLEL_BLOCK_MAX_ELEMENTS"])

    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(
            f"Platform `{PARALLEL_BLOCK_PROFILE_KEY}` must be a positive integer."
        )

    return value


def _block_shape(shape, rows):
    """Return the static block shape, sizing meta rows and padding the width."""
    if rows is None:
        return _static_shape(shape)

    dimensions = []

    for axis in map(str, shape):
        if axis == rows["rows"]:
            dimensions.append(rows["max_rows"])
        elif (
            axis == str(rows["width"])
            and len(shape) == 2
            and str(shape[0]) == rows["rows"]
        ):
            dimensions.append(rows["padded_width"])
        else:
            dimensions.append(_static_shape((axis,)))

            if dimensions[-1] is None:
                return None

            dimensions[-1] = dimensions[-1][0]

    return tuple(dimensions)


def _static_shape(shape):
    try:
        dimensions = tuple(int(str(axis)) for axis in shape)
    except (TypeError, ValueError):
        return None

    return dimensions if all(axis > 0 for axis in dimensions) else None
