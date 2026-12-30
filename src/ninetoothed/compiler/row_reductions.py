"""Backend-neutral grouping of already arranged independent reduction rows."""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

from ninetoothed.backends.core import Target
from ninetoothed.compiler.passes import HARDWARE_INDEPENDENT, Pass
from ninetoothed.compiler.reduction_geometry import reduction_inputs_share_domain

#: Internal option of the row-grouping pass.  It lets the domain proof equate
#: different tensors' size symbols, which is only sound when every launch
#: checks the equalities and falls back when they fail.  Automatic row
#: coarsening sets it on its own compile; public requests may not.
LAUNCH_CHECKED_SIZES = "launch_checked_sizes"
_CHECKED_COARSENING_COMPILE = ContextVar("checked_coarsening_compile", default=False)
_INTERNAL_OPTION_ERROR = (
    f"`{LAUNCH_CHECKED_SIZES}` is internal to automatic row coarsening "
    "and cannot be requested."
)


@contextmanager
def _checked_coarsening_compile():
    """Allow the checked proof during compilation with an uncoarsened fallback."""
    token = _CHECKED_COARSENING_COMPILE.set(True)

    try:
        yield
    finally:
        _CHECKED_COARSENING_COMPILE.reset(token)


def reject_internal_options(pass_options):
    """Reject internal row-grouping options in a public compile request."""
    for options in (pass_options or {}).values():
        if isinstance(options, Mapping) and LAUNCH_CHECKED_SIZES in options:
            raise ValueError(_INTERNAL_OPTION_ERROR)


class GroupReductionRows(Pass):
    """Partition arranged independent rows into physical execution groups.

    Insert after ``ssa.select_schedule`` and before backend optimization. The
    backend selects a legal implementation or retains its original schedule.
    The optional ``rows`` divides the logical row tile without changing its
    shape or arithmetic. By default, one group covers the entire logical tile.
    """

    name = "ssa.group_reduction_rows"
    category = HARDWARE_INDEPENDENT
    phase = "schedule_intent"
    default_enabled = False

    def run(self, program, context):
        options = dict(context.pass_options.get(self.name, {}))

        if LAUNCH_CHECKED_SIZES in options and not _CHECKED_COARSENING_COMPILE.get():
            raise ValueError(_INTERNAL_OPTION_ERROR)

        if options.keys() - {"rows", LAUNCH_CHECKED_SIZES}:
            raise ValueError(
                "Row grouping only accepts a physical row count and "
                "`launch_checked_sizes`."
            )

        # Equating different tensors' size symbols is only sound for a caller
        # that checks the equalities at every launch and falls back when they
        # fail; automatic Triton row coarsening opts in, nothing else does.
        launch_checked_sizes = (
            options.pop(LAUNCH_CHECKED_SIZES, False) is True
            and context.resolved_target.backend == Target.TRITON
        )

        schedule = dict(program.metadata.get("schedule", {}))
        reduction = schedule.get("reduction", {})
        shape = reduction.get("parallel_shape", ())
        operations = program.blocks[0].operations
        stores = tuple(op for op in operations if op.opcode == "mem.store")
        reason = None
        size_constraints = [] if launch_checked_sizes else None

        if not (
            reduction.get("mode") == "row-vector"
            and len(shape) == 1
            and str(shape[0]).isdigit()
            and int(str(shape[0])) > 1
        ):
            reason = "requires multiple arranged independent reduction rows"
        elif (
            any(
                op.regions
                or not (
                    op.opcode.startswith(("arith.", "cmp.", "math.", "dtype."))
                    or op.opcode
                    in {
                        "reduce.sum",
                        "reduce.max",
                        "reduce.min",
                        "index.offset",
                        "tensor.cast",
                        "tensor.view",
                        "shape.dim",
                        "select.where",
                        "mem.store",
                    }
                )
                for op in operations
            )
            or len(stores) != 1
        ):
            reason = "requires a straight-line reduction graph with one store"
        elif any(
            tensor.jagged_dim is not None
            or tensor.layout is None
            or len(tensor.layout.levels) != 1
            or tensor.attrs.get("layout_operations") is None
            or set(tensor.attrs["layout_operations"])
            - (
                {
                    "tile",
                    "expand",
                    "unsqueeze",
                    "squeeze",
                    "flatten",
                    "permute",
                }
                if launch_checked_sizes
                else {
                    "tile",
                    "expand",
                    "unsqueeze",
                    "squeeze",
                }
            )
            or tensor.attrs.get("custom_tiling", True)
            for tensor in context.tensors
            if tensor.attrs.get("source_ndim", tensor.ndim)
        ):
            reason = (
                "requires a single-level layout with regular tiling and broadcasting"
            )
        elif any(
            op.opcode == "tensor.view"
            and (
                op.attrs.get("source")
                or any(
                    part.strip() not in {":", "None"}
                    for part in str(op.attrs.get("subscript", ""))
                    .strip("()")
                    .split(",")
                )
            )
            for op in operations
        ):
            reason = "only broadcast-axis views are grouped"
        elif stores[0] is not operations[-1] or set(stores[0].attrs) - {
            "target",
            "target_shape",
        }:
            reason = "requires one terminal whole-output store"
        elif launch_checked_sizes and any(
            op.attrs.get("axis") != 1
            for op in operations
            if op.opcode.startswith("reduce.")
        ):
            reason = "requires reductions along the row axis"
        else:
            values = {value.name: value for value in program.inputs}
            values.update((v.name, v) for op in operations for v in op.results)
            output = stores[0].operands[1]

            target_shape = stores[0].attrs.get("target_shape")

            if target_shape is not None and tuple(map(str, target_shape)) != tuple(
                map(str, values[output].type.shape)
            ):
                reason = "requires a whole-output store domain"
            elif any(output in op.operands for op in operations[:-1]):
                reason = "output is also read"
            elif tuple(map(str, values[output].type.shape)) not in {
                tuple(reduction.get("value_shape", ())),
                *(
                    # Triton's block lowering stores per-row results directly,
                    # with or without the reduced axis kept as extent one.
                    _per_row_result_shapes(reduction)
                    if context.resolved_target.backend == Target.TRITON
                    else ()
                ),
            }:
                reason = "requires output to match the reduction input domain"
            elif not reduction_inputs_share_domain(
                operations,
                {name: value.type for name, value in values.items()},
                context.tensors,
                size_constraints=size_constraints,
                allow_padded_other=launch_checked_sizes,
            ):
                reason = (
                    "requires matching reduction input domains without broadcasting"
                )

        schedule["row_group"] = {
            "enabled": reason is None,
            "rows": int(str(shape[0])) if reason is None else 1,
            "reason": reason or "independent arranged reduction rows",
        }

        if reason is None and launch_checked_sizes:
            schedule["row_group"]["launch_checked_sizes"] = True
            group_rows = int(str(shape[0]))
            logical_rows = []

            for tensor in context.tensors:
                if (
                    not tensor.attrs.get("source_ndim", tensor.ndim)
                    or tensor.layout is None
                ):
                    continue

                ops = tuple(tensor.attrs.get("layout_operations") or ())

                if "flatten" in ops:
                    if len(tensor.layout.view_shape) == 2:
                        size_constraints.append(
                            ((tensor.layout.view_shape[1].render(),), ("1",))
                        )

                    extracted = _logical_rows_from_view_axis(
                        tensor.layout.view_shape[0], group_rows
                    )

                    if extracted is not None:
                        logical_rows.append(extracted)

            if len(logical_rows) >= 2:
                reference_rows = logical_rows[0]

                for other_rows in logical_rows[1:]:
                    if other_rows != reference_rows:
                        size_constraints.append(((other_rows,), (reference_rows,)))

            # A tiled 1D vector expanded across rows reads its first tile for
            # every row. Validate both its width and outer row domain at launch.
            row_tensor = next(
                (
                    tensor
                    for tensor in context.tensors
                    if tuple(tensor.attrs.get("layout_operations") or ()) == ("tile",)
                    and tensor.attrs.get("source_ndim") == 2
                ),
                None,
            )

            if row_tensor is not None:
                for tensor in context.tensors:
                    if tuple(tensor.attrs.get("layout_operations") or ()) != (
                        "expand",
                        "tile",
                    ):
                        continue

                    source = tuple(map(str, tensor.attrs.get("source_shape", ())))
                    row_source = tuple(
                        map(str, row_tensor.attrs.get("source_shape", ()))
                    )

                    if len(source) == 1 and len(row_source) == 2:
                        size_constraints.append(((source[0],), (row_source[1],)))
                        size_constraints.append(
                            (
                                (tensor.layout.view_shape[0].render(),),
                                (row_tensor.layout.view_shape[0].render(),),
                            )
                        )

            if size_constraints:
                # Checked at every launch with the other row-group constraints.
                schedule["row_group"]["program_constraints"] = tuple(
                    dict.fromkeys(size_constraints)
                )

        group = schedule["row_group"]

        if group["enabled"]:
            rows = options.get("rows", group["rows"])

            if (
                isinstance(rows, bool)
                or not isinstance(rows, int)
                or rows < 1
                or group["rows"] % rows
            ):
                raise ValueError("Physical rows must divide the logical row tile.")

            group["groups_per_tile"] = group["rows"] // rows
            group["rows"] = rows

        return replace(
            program, metadata=dict(program.metadata) | {"schedule": schedule}
        )


def _logical_rows_from_view_axis(expr, rows):
    """Extract logical row count ``N`` from ``((N - (rows - 1) - 1 + rows - 1) // rows) + 1``."""
    if (
        expr.op == "add"
        and len(expr.operands) == 2
        and expr.operands[1].op == "constant"
        and expr.operands[1].value == 1
    ):
        div = expr.operands[0]

        if (
            div.op == "floordiv"
            and len(div.operands) == 2
            and div.operands[1].op == "constant"
            and div.operands[1].value == rows
        ):
            num = div.operands[0]

            if (
                num.op == "sub"
                and num.operands[1].op == "constant"
                and num.operands[1].value == 1
                and num.operands[0].op == "add"
                and num.operands[0].operands[1].op == "constant"
                and num.operands[0].operands[1].value == rows
                and num.operands[0].operands[0].op == "sub"
                and num.operands[0].operands[0].operands[1].op == "constant"
                and num.operands[0].operands[0].operands[1].value == 1
                and num.operands[0].operands[0].operands[0].op == "sub"
                and num.operands[0].operands[0].operands[0].operands[1].op == "constant"
                and num.operands[0].operands[0].operands[0].operands[1].value
                == rows - 1
            ):
                return num.operands[0].operands[0].operands[0].operands[0].render()
    return None


def _per_row_result_shapes(reduction):
    """Return the shapes of one reduced value per row: dropped and kept axis."""
    shapes = {tuple(map(str, reduction.get("result_shape", ())))}
    value_shape = tuple(map(str, reduction.get("value_shape", ())))
    axis = reduction.get("axis")

    if isinstance(axis, int) and -len(value_shape) <= axis < len(value_shape):
        keepdim = list(value_shape)
        keepdim[axis] = "1"
        shapes.add(tuple(keepdim))

    return shapes
