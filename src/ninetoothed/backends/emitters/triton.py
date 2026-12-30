"""Triton syntax hooks for the common SSA emitter."""

import ast
import keyword
import math
import os
import re
from dataclasses import dataclass, replace
from typing import Any

from ninetoothed.backends.core import Target
from ninetoothed.backends.emitters import ssa as common
from ninetoothed.backends.emitters.base import EmitterTarget, ModuleRenderContext
from ninetoothed.backends.emitters.expressions import replace_symbols
from ninetoothed.backends.emitters.triton_optimizations import (
    canonicalize_masks_and_broadcast_loads,
    cse_loads,
    fuse_dot_accumulators,
    optimize_body,
)
from ninetoothed.compiler.layout import LayoutTransfer, serialize_layout_transfer
from ninetoothed.ir import Kernel, ssa
from ninetoothed.naming import is_meta


def _uniform_initializer(name, operations):
    """Identify scalarized tensor fills, including arithmetic on uniform fills."""
    pending = [name]
    seen = set()

    while pending:
        current = pending.pop()

        if current in seen:
            continue

        seen.add(current)
        operation = operations.get(current)

        if operation is None:
            return False

        opcode = operation.opcode

        if opcode in {"arith.constant", "tensor.zeros", "tensor.full"}:
            continue

        if not operation.operands or not (
            opcode.startswith(("arith.", "math.", "cmp."))
            or opcode in {"select.where", "tensor.cast"}
        ):
            return False

        pending.extend(operation.operands)

    return True


def _legal_pre_tiled_block(shape, *, max_numel):
    static_numel = 1

    for extent in shape:
        if extent.op == "constant":
            value = int(extent.value)

            if value <= 0 or value & (value - 1):
                return False

            static_numel *= value
            continue

        symbols = _index_symbols(extent)

        if not symbols or any(not is_meta(symbol) for symbol in symbols):
            return False

    return max_numel is None or static_numel <= max_numel


def _index_symbols(expression):
    if expression.op == "symbol":
        return frozenset({str(expression.value)})

    return frozenset().union(
        *(_index_symbols(operand) for operand in expression.operands)
    )


def _target_metadata(kernel: Kernel) -> dict[str, Any]:
    target = dict(kernel.compiler_options.get("target", {}))
    profile = dict(target.get("profile", {}))

    metadata = dict(profile.get("metadata", {}))
    overrides = {
        "NINETOOTHED_TRITON_BLOCK_SIZE": "triton_block_size",
        "NINETOOTHED_TRITON_GRID_LIMIT": "triton_grid_limit",
        "NINETOOTHED_TRITON_PERSISTENT_PROGRAMS": "triton_persistent_programs",
        "NINETOOTHED_TRITON_PARALLEL_BLOCK_MAX_ELEMENTS": "triton_parallel_block_max_elements",
    }

    for variable, key in overrides.items():
        if variable in os.environ:
            metadata[key] = int(os.environ[variable])

    variable = "NINETOOTHED_TRITON_REWRITE_2D_COORDINATES"

    if variable in os.environ:
        value = os.environ[variable].lower()

        if value not in {"0", "1", "false", "true"}:
            raise ValueError(f"Invalid {variable}: expected 0, 1, false or true.")

        metadata["triton_rewrite_2d_coordinates"] = value in {"1", "true"}
        metadata["triton_rewrite_linalg_coordinates"] = value in {"1", "true"}
    return metadata


def _canonicalize_ceil_divisions(
    source: str,
    *,
    host: bool = False,
    positive_tiles=frozenset(),
    constexpr_extents=frozenset(),
) -> str:
    """Use cdiv for the frontend's positive tile count formula."""

    def integer(node, value):
        return (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and node.value == value
        )

    def binop(node, kind):
        return isinstance(node, ast.BinOp) and isinstance(node.op, kind)

    def replacement(node):
        if not (
            binop(node, ast.Add)
            and integer(node.right, 1)
            and binop(node.left, ast.FloorDiv)
        ):
            return None

        numerator, divisor = node.left.left, node.left.right

        if binop(numerator, ast.Sub) and integer(numerator.right, 1):
            inner = numerator.left

            if (
                binop(inner, ast.Add)
                and binop(inner.left, ast.Sub)
                and integer(inner.left.right, 1)
                and binop(inner.left.left, ast.Sub)
                and isinstance(inner.left.left.left, ast.Name)
                and isinstance(inner.left.left.right, ast.Constant)
                and type(inner.left.left.right.value) is int
                and integer(inner.right, getattr(divisor, "value", None))
                and integer(divisor, inner.left.left.right.value + 1)
            ):
                return inner.left.left.left, divisor

            if (
                isinstance(divisor, ast.Name)
                and divisor.id in positive_tiles
                and isinstance(inner, ast.Name)
            ):
                return inner, divisor
        return None

    tree = ast.parse(
        source, mode="eval" if "\n" not in source and "=" not in source else "exec"
    )
    lines = source.splitlines(keepends=True)
    offsets = [0]

    for line in lines:
        offsets.append(offsets[-1] + len(line.encode()))

    edits = []

    for node in ast.walk(tree):
        pair = replacement(node) if isinstance(node, ast.BinOp) else None

        if pair is None:
            continue

        extent, divisor = pair
        # Keep static dimensions as compile-time integer expressions. Ascend
        # Triton can mix a JIT cdiv result with constexpr-only shape arithmetic.

        if not host and extent.id in constexpr_extents:
            continue

        start = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        namespace = "triton" if host else "tl"
        edits.append(
            (
                start,
                end,
                f"{namespace}.cdiv({ast.unparse(extent)}, {ast.unparse(divisor)})".encode(),
            )
        )

    data = source.encode()

    for start, end, value in sorted(edits, reverse=True):
        data = data[:start] + value + data[end:]
    return data.decode()


def _grid_stride_body(body: str, program_id: str) -> str:
    body = body.replace("tl.program_id(0)", program_id)

    for node in ast.walk(ast.parse(body)):
        if isinstance(node, ast.Return):
            raise ValueError("Triton grid-stride loops cannot wrap kernel returns.")

        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "tl"
            and node.attr in {"program_id", "num_programs"}
        ):
            raise ValueError(
                "Triton grid-stride loops require only tl.program_id(0) in the kernel body."
            )

    return body


@dataclass(frozen=True, kw_only=True)
class TritonTarget(EmitterTarget):
    backend: Target = Target.TRITON
    language: str = "python/triton"
    suffix: str = "triton.py"
    source_route: str = "ssa-unified-triton-emitter"
    vector_value_semantics: bool = True
    max_vector_numel: int | None = 1 << 20
    reduce_min_via_max: bool = False

    def program_id(self, axis: int = 0) -> str:
        return f"tl.program_id({axis})"

    def vector_reduce(self, operator: str, operand: str, axis: int) -> str:
        if operator == "min" and self.reduce_min_via_max:
            return f"_nt_reduce_min({operand}, {axis})"

        return f"tl.{operator}({operand}, axis={axis})"

    def dtype_sample(self, dtype: str) -> str:
        return f"tl.full((), 1, tl.{common.normalize_dtype(dtype)})"

    def parameter_sample(self, name, info):
        return name if info.ndim == 0 else f"tl.full((), 1, {name}.dtype.element_ty)"

    def value_dtype(self, value: str) -> str:
        return f"(_nt_cast_like(tl.full((), 1, tl.int32), {value})).dtype"

    def vector_element(self, value: str, index: str) -> str:
        return f"_nt_vector_element({value}, {index})"

    def reduction_identity(self, dtype: str, operator: str, shape: str) -> str:
        return f"_nt_reduction_identity({dtype}, {operator!r}, {shape})"

    def vector_splat(self, shape: str, value: str, dtype: str) -> str:
        match = re.fullmatch(
            r"([A-Za-z_][A-Za-z0-9_]*)(?:\.source)?\.dtype", dtype.strip()
        )
        dtype_expr = (
            f"{match.group(1)}.dtype.element_ty"
            if match is not None
            else f"tl.{common.normalize_dtype(dtype)}"
        )

        return f"tl.full({shape}, {value}, {dtype_expr})"

    def loop_initializer(self, shape: str, value: str, dtype: str) -> str:
        match = re.fullmatch(
            r"([A-Za-z_][A-Za-z0-9_]*)(?:\.source)?\.dtype", dtype.strip()
        )
        dtype_expr = (
            f"{match.group(1)}.dtype.element_ty"
            if match is not None
            else dtype
            if dtype.startswith("(") and dtype.endswith(".dtype")
            else f"tl.{common.normalize_dtype(dtype)}"
        )

        return f"tl.broadcast_to(tl.cast({value}, {dtype_expr}), {shape})"

    def literal(self, value: Any) -> str:
        if value == "nan" or (isinstance(value, float) and math.isnan(value)):
            return "float('nan')"

        if isinstance(value, float) and math.isinf(value):
            return "float('inf')" if value > 0 else "-float('inf')"

        if value == "inf":
            return "float('inf')"

        if value == "-inf":
            return "-float('inf')"
        return repr(value)

    def load(self, tensor, index, *, mask=None, other=0.0):
        mask_text = (
            "" if mask is None else f", mask={mask}, other={self.literal(other)}"
        )

        return f"tl.load({self.tensor_ref(tensor)} + {index}{mask_text})"

    def store(self, tensor, index, value, *, mask=None):
        mask_text = "" if mask is None else f", mask={mask}"

        return f"tl.store({self.tensor_ref(tensor)} + {index}, {value}{mask_text})"

    def cast(self, dtype, value):
        return f"{value}.to(tl.{common.normalize_dtype(dtype)})"

    def cast_like(self, value, reference):
        return f"_nt_cast_like({value}, {reference})"

    def render_block_dot(self, operation, args):
        precision = operation.attrs.get("input_precision")

        if precision is None:
            return super().render_block_dot(operation, args)

        if precision not in {"ieee", "tf32", "tf32x3"}:
            raise ValueError(f"Unknown dot input precision: {precision!r}.")

        return f"tl.dot({args[0]}, {args[1]}, input_precision={precision!r})"

    def coerce_dot_args(self, operation, args, context):
        metadata = _target_metadata(context.kernel)
        coercions = {}

        for source, destination in dict(
            metadata.get("triton_dot_operand_coercions", {})
        ).items():
            if (
                not isinstance(source, str)
                or not source.strip()
                or not isinstance(destination, str)
                or not destination.strip()
            ):
                raise ValueError(
                    "Triton dot operand coercion metadata requires dtype names."
                )

            source = common.normalize_dtype(source)
            destination = common.normalize_dtype(destination)

            if any(
                not dtype.isidentifier() or keyword.iskeyword(dtype)
                for dtype in (source, destination)
            ):
                raise ValueError(
                    "Triton dot operand coercion metadata requires valid dtype names."
                )

            existing = coercions.get(source)

            if existing is not None and existing != destination:
                raise ValueError(f"Conflicting Triton dot coercion for `{source}`.")

            coercions[source] = destination

        if not coercions:
            return args

        result = []

        for index, value in enumerate(args):
            operand = (
                operation.operands[index] if index < len(operation.operands) else None
            )
            type_ = context.value_types.get(operand) if operand is not None else None
            source_dtype = (
                common.normalize_dtype(type_.dtype)
                if type_ is not None and type_.dtype is not None
                else None
            )
            target_dtype = coercions.get(source_dtype)

            if target_dtype is not None:
                result.append(self.cast(target_dtype, value))
                continue

            if source_dtype is not None:
                result.append(value)
                continue

            if context.temp_counter is None:
                context.temp_counter = [0]

            occupied = {self.symbol(name) for name in context.parameter_names}

            while True:
                temporary = f"__nt_dot_arg_{context.temp_counter[0]}"
                context.temp_counter[0] += 1

                if temporary not in occupied:
                    break

            context.lines.append(f"{temporary} = {value}")
            runtime_value = temporary

            for runtime_source, runtime_target in reversed(sorted(coercions.items())):
                runtime_value = (
                    f"({temporary}.to(tl.{runtime_target}) "
                    f"if {temporary}.dtype == tl.{runtime_source} else {runtime_value})"
                )

            result.append(runtime_value)

        return tuple(result)

    def where(self, cond, yes, no):
        return f"tl.where({cond}, {yes}, {no})"

    def call(self, name, args):
        if name == "where":
            return self.where(args[0], args[1], args[2])

        if name == "atomic_add":
            return f"tl.atomic_add({args[0]}, {args[1]})"

        if name == "load" and args:
            return f"tl.load({args[0]})"

        if name == "block_dot" and len(args) == 2:
            return f"tl.dot({args[0]}, {args[1]})"

        if name == "expm1":
            return f"({self.call('exp', args)} - 1.0)"

        if name in {"exp", "exp2"}:
            return f"tl.{name}(_nt_exp_input({args[0]}))"

        functions = {
            "transpose": "tl.trans",
            "abs": "tl.abs",
            "acos": "tl.acos",
            "asin": "tl.asin",
            "atan": "tl.atan",
            "atan2": "tl.atan2",
            "_atan2_approx": "tl.atan2",
            "ceil": "tl.ceil",
            "cos": "tl.cos",
            "cosh": "tl.cosh",
            "erf": "tl.erf",
            "exp": "tl.exp",
            "exp2": "tl.exp2",
            "floor": "tl.floor",
            "log": "tl.log",
            "log1p": "tl.log",
            "log2": "tl.log2",
            "log10": "tl.log",
            "maximum": "tl.maximum",
            "max": "tl.maximum",
            "minimum": "tl.minimum",
            "min": "tl.minimum",
            "pow": "libdevice.pow",
            "rand": "tl.rand",
            "rsqrt": "tl.rsqrt",
            "sin": "tl.sin",
            "sinh": "tl.sinh",
            "sqrt": "tl.sqrt",
            "tan": "tl.tan",
            "tanh": "libdevice.tanh",
        }

        if name == "log1p":
            return f"tl.log(1.0 + {args[0]})"

        if name == "log10":
            return f"(tl.log({args[0]}) / 2.302585092994046)"

        if name == "dot" and len(args) == 2:
            return f"(({args[0]}) * ({args[1]}))"

        function = functions.get(name, name)

        return f"{function}({', '.join(args)})"

    def local_decl(self, type_: ssa.Type, name: str, expr: str) -> str:
        del type_

        return f"{name} = {expr}"

    def loop_header(self, var, lower, upper, step):
        return f"for {var} in range({lower}, {upper}, {step}):"

    def reduce_update(self, operator, acc, term):
        if operator == "sum":
            return f"{acc} + {term}"

        function = "tl.maximum" if operator == "max" else "tl.minimum"

        return self.cast_like(f"{function}({acc}, {term})", acc)

    def block_coords(self, axes: tuple[str, ...]) -> tuple[str, ...]:
        if not axes:
            return ()

        if len(axes) == 1:
            return (f"tl.arange(0, {axes[0]})",)

        rank = len(axes)
        coords = []

        for dim, axis in enumerate(axes):
            slices = ["None"] * rank
            slices[dim] = ":"
            coords.append(f"tl.arange(0, {axis})[{', '.join(slices)}]")
        return tuple(coords)

    def block_shape(self, axes: tuple[str, ...]) -> str:
        values = ", ".join(axes)

        if len(axes) == 1:
            values += ","
        return f"({values})"

    def render_view(self, operation, context, *, coords=None) -> str:
        subscript = str(operation.attrs.get("subscript", "")).strip()
        group = context.program.metadata.get("schedule", {}).get("row_group", {})

        if group.get("enabled") and "None" not in subscript and coords is not None:
            return common.emit_element(operation.operands[0], coords, context)

        if (
            group.get("enabled")
            and group.get("groups_per_tile", 1) > 1
            and "None" in subscript
        ):
            axes = common.value_axes(operation.results[0].name, context)
            coords = common.view_base_coords(
                operation,
                common.current_coords(axes, context) if coords is None else coords,
                context,
            )
            physical_axes = list(axes)
            parallel_axis = context.program.metadata["schedule"]["reduction"][
                "parallel_axes"
            ][0]

            if (
                len(axes) == len(context.output_axes)
                and axes[parallel_axis] == context.output_axes[parallel_axis]
            ):
                physical_axes[parallel_axis] = str(group["rows"])

            shape = self.block_shape(
                tuple(
                    axis
                    for axis, part in zip(
                        physical_axes, subscript.strip("()").split(",")
                    )
                    if part.strip() != "None"
                )
            )
            value = common.emit_element(
                operation.operands[0],
                tuple(f"({coord}).reshape({shape})" for coord in coords),
                context,
            )
        else:
            value = common.emit_value(operation.operands[0], context)

        if "None" not in subscript:
            return value

        if subscript.startswith("(") and subscript.endswith(")"):
            subscript = subscript[1:-1]
        return f"{value}[{subscript}]"

    def needs_block_init(self, name: str, value: ssa.Value, context) -> bool:
        if name.startswith("%"):
            operation = context.operations.get(name)

            if (
                operation is not None
                and operation.results
                and operation.results[0].type.kind == "scalar"
            ):
                return True

        if value.type.kind != "tensor" or not name.startswith("%"):
            return False

        return _uniform_initializer(name, context.operations)

    def schedule_context(self, context: ModuleRenderContext) -> ModuleRenderContext:
        program = context.kernel.ssa
        schedule = program.metadata.get("schedule", {}) if program is not None else {}
        transfer = schedule.get("layout_transfer")

        if (
            schedule.get("granularity") != "layout-transfer"
            or not isinstance(transfer, LayoutTransfer)
            or not transfer.schedulable
        ):
            return context

        uses_grid_stride_layout = (
            _target_metadata(context.kernel).get("triton_grid_limit") is not None
        )
        source_row_axis = "[:, None]" if uses_grid_stride_layout else "[None, :]"
        source_column_axis = "[None, :]" if uses_grid_stride_layout else "[:, None]"
        value_shape = (
            transfer.source.layout.application_shape
            if transfer.requires_tiling
            else transfer.destination.layout.application_shape
        )

        if len(value_shape) != 2:
            return context

        if not transfer.requires_tiling and not _legal_pre_tiled_block(
            value_shape,
            max_numel=self.max_vector_numel,
        ):
            return context

        rows, columns = (_render_index_expr(value) for value in value_shape)
        program_shape = tuple(
            _render_index_expr(value)
            for value in transfer.destination.layout.view_shape
        )
        private_meta: tuple[tuple[str, int], ...] = ()
        lines = ["transfer_program = tl.program_id(0)"]

        if transfer.requires_tiling:
            tile = dict(schedule.get("tile", {}))
            tile_m = int(tile.get("block_m", 16))
            tile_n = int(tile.get("block_n", 16))
            private_meta = (("TILE_M", tile_m), ("TILE_N", tile_n))
            lines.extend(
                (
                    f"transfer_tile_columns = ({columns} + TILE_N - 1) // TILE_N",
                    "transfer_tile_row = transfer_program // transfer_tile_columns",
                    "transfer_tile_column = transfer_program % transfer_tile_columns",
                    "destination_value_0 = transfer_tile_row * TILE_M + "
                    "tl.arange(0, TILE_M)[:, None]",
                    "destination_value_1 = transfer_tile_column * TILE_N + "
                    "tl.arange(0, TILE_N)[None, :]",
                    f"source_value_0 = transfer_tile_row * TILE_M + "
                    f"tl.arange(0, TILE_M){source_row_axis}",
                    f"source_value_1 = transfer_tile_column * TILE_N + "
                    f"tl.arange(0, TILE_N){source_column_axis}",
                )
            )
            grid_total = (
                f"(({rows} + _ninetoothed_tile_m - 1) // "
                f"_ninetoothed_tile_m) * (({columns} + "
                "_ninetoothed_tile_n - 1) // _ninetoothed_tile_n)"
            )
        else:
            lines.extend(
                (
                    f"destination_value_0 = tl.arange(0, {rows})[:, None]",
                    f"destination_value_1 = tl.arange(0, {columns})[None, :]",
                    f"source_value_0 = tl.arange(0, {rows}){source_row_axis}",
                    f"source_value_1 = tl.arange(0, {columns}){source_column_axis}",
                )
            )
            grid_total = common.product(program_shape)

        destination_flat = f"(destination_value_0 * ({columns}) + destination_value_1)"
        source_flat = f"(source_value_0 * ({columns}) + source_value_1)"
        source_replacements = {
            "outer_index": "transfer_program",
            "index": source_flat,
            "value_0": "source_value_0",
            "value_1": "source_value_1",
        }
        destination_replacements = {
            "outer_index": "transfer_program",
            "index": destination_flat,
            "value_0": "destination_value_0",
            "value_1": "destination_value_1",
        }
        source_index = _render_access_expression(
            transfer.source.access_map.linear_index, source_replacements
        )
        destination_index = _render_access_expression(
            transfer.destination.access_map.linear_index,
            destination_replacements,
        )
        source_predicate = _render_access_expression(
            transfer.source.access_map.predicate, source_replacements
        )
        destination_predicate = _render_access_expression(
            transfer.destination.access_map.predicate, destination_replacements
        )
        source_mask = (
            f"({source_predicate}) & (source_value_0 < ({rows})) & "
            f"(source_value_1 < ({columns}))"
        )
        destination_mask = (
            f"({destination_predicate}) & (destination_value_0 < ({rows})) & "
            f"(destination_value_1 < ({columns}))"
        )
        lines.append(
            f"transfer_value = {self.load(transfer.source_binding, source_index, mask=source_mask)}"
        )

        if not uses_grid_stride_layout:
            lines.append("transfer_value = tl.trans(transfer_value)")

        lines.append(
            self.store(
                transfer.destination_binding,
                destination_index,
                "transfer_value",
                mask=destination_mask,
            )
        )
        metadata = {
            "layout_transfer": serialize_layout_transfer(transfer)
            | {
                "block_shape": (
                    ("TILE_M", "TILE_N")
                    if transfer.requires_tiling
                    else tuple(value.render() for value in value_shape)
                ),
                "private_meta_parameters": tuple(name for name, _value in private_meta),
            }
        }

        return replace(
            context,
            total=common.product((rows, columns)),
            body="\n".join(lines),
            outer_axes=program_shape,
            grid_total=grid_total,
            axes=(rows, columns),
            vector_program=False,
            block_program=True,
            scalar_program=False,
            private_meta_parameters=private_meta,
            scheduled_metadata=metadata,
        )

    def render_module(self, context: ModuleRenderContext) -> str:
        kernel = context.kernel
        body = common.rewrite_index_math(context.body, c_style=False)
        target_metadata = _target_metadata(kernel)
        grid_limit = target_metadata.get("triton_grid_limit")
        persistent_programs = target_metadata.get("triton_persistent_programs")

        if persistent_programs is not None:
            persistent_programs = int(persistent_programs)

            if persistent_programs < 1:
                raise ValueError("Triton persistent programs must be positive.")

        group_size_m = kernel.compiler_options.get("backend_options", {}).get(
            "triton_group_size_m", target_metadata.get("triton_group_size_m", 8)
        )

        if type(group_size_m) is not int or group_size_m <= 0:
            raise ValueError("Triton group_size_m must be a positive integer.")

        schedule = kernel.ssa.metadata.get("schedule", {}) if kernel.ssa else {}
        swizzle = (
            schedule.get("granularity") == "blocked-linalg"
            and len(context.outer_axes) >= 2
            and group_size_m > 1
        )
        block_size = int(target_metadata.get("triton_block_size", 256))

        if block_size < 1 or block_size & (block_size - 1):
            raise ValueError("Triton block size must be a positive power of two.")

        if grid_limit is not None:
            grid_limit = int(grid_limit)

            if grid_limit < 1:
                raise ValueError("Triton grid limit must be positive.")

        runtime_params = set(kernel.metadata.get("runtime_shape_params", ()))
        private_meta = tuple(context.private_meta_parameters)
        positive_tiles = {
            name
            for name, domain in kernel.metadata.get("meta_domains", {}).items()
            if 0 < domain["lower"] <= domain["upper"] < 2**31
        } | {name for name, value in private_meta if 0 < value < 2**31}
        scalar_args = {
            tensor.name
            for tensor in kernel.tensors
            if tensor.attrs.get("source_ndim", tensor.ndim) == 0
        }
        scalar_shape_params = set(context.shape_params) - scalar_args
        positive_sizes = {name for name in scalar_shape_params if "_size_" in name}
        reserved_names = (
            *context.variables,
            *context.outputs,
            *context.shape_params,
        )
        body = optimize_body(
            body,
            index_names=scalar_shape_params
            | {self.index_name, "offsets", "BLOCK"}
            | positive_tiles,
            positive_tiles={"BLOCK", *positive_tiles},
            reserved_names=reserved_names,
            rewrite_2d_coordinates=(
                target_metadata.get(
                    "triton_rewrite_linalg_coordinates",
                    target_metadata.get("triton_rewrite_2d_coordinates", True),
                )
                if schedule.get("granularity") == "blocked-linalg"
                else target_metadata.get("triton_rewrite_2d_coordinates", True)
            ),
            simplify_cse_temporaries=target_metadata.get(
                "triton_simplify_cse_temporaries", True
            ),
            scalar_index_names=scalar_shape_params,
            positive_sizes=positive_sizes,
        )

        if target_metadata.get("triton_dot_accumulator", True):
            body = fuse_dot_accumulators(body)

        if target_metadata.get("triton_canonical_masks", True):
            # A flat launch can compute a signed linear index past the last
            # valid element. Retain its explicit lower memory bound.
            nonnegative_names = (
                {name for name in scalar_shape_params if "_stride_" not in name}
                | {"offsets", "BLOCK"}
                | positive_tiles
            )

            if context.block_program or context.vector_program:
                nonnegative_names.add(self.index_name)

            outer_grid_bounds = (
                tuple(
                    replace_symbols(
                        str(axis),
                        {
                            f"_ninetoothed_{name.lower()}": name
                            for name, _ in private_meta
                        },
                    )
                    for axis in context.outer_axes
                )
                if len(context.outer_axes) == 2 and context.block_program
                else ()
            )
            mask_bounds = (
                (("offsets", str(context.total)),)
                if context.vector_program and str(context.total) in positive_sizes
                else ()
            )
            body = canonicalize_masks_and_broadcast_loads(
                body,
                nonnegative_names=nonnegative_names,
                positive_tiles={"BLOCK", *positive_tiles},
                outer_grid_bounds=outer_grid_bounds,
                positive_sizes=positive_sizes,
                mask_bounds=mask_bounds,
            )
            body = cse_loads(body, reserved_names=reserved_names)

        params = ",\n    ".join(
            (
                *context.variables,
                *context.outputs,
                *[
                    axis if axis in runtime_params else f"{axis}: tl.constexpr"
                    for axis in context.shape_params
                ],
                *[f"{name}: tl.constexpr" for name, _value in private_meta],
                "BLOCK: tl.constexpr",
            )
        )
        public_launch_params = (
            *context.variables,
            *context.outputs,
            *context.shape_params,
        )
        kernel_args = ",\n        ".join(
            (*context.variables, *context.outputs, *context.shape_params)
        )
        private_kernel_args = "\n        ".join(
            f"{name}=_ninetoothed_{name.lower()}," for name, _value in private_meta
        )

        schedule = kernel.ssa.metadata.get("schedule", {}) if kernel.ssa else {}
        num_warps_value = kernel.compiler_options.get("num_warps") or schedule.get(
            "num_warps"
        )
        num_stages_value = kernel.compiler_options.get("num_stages") or schedule.get(
            "num_stages"
        )
        num_warps = (
            num_warps_value[0]
            if isinstance(num_warps_value, tuple)
            else num_warps_value or 4
        )
        num_stages = (
            num_stages_value[0]
            if isinstance(num_stages_value, tuple)
            else num_stages_value or 3
        )
        has_explicit_program_grid = bool(
            context.vector_program or context.block_program or context.scalar_program
        )
        uses_grid_stride_loop = (
            grid_limit is not None or persistent_programs is not None
        ) and not (
            schedule.get("granularity") == "blocked-linalg"
            and target_metadata.get("triton_grid_limit_exclude_linalg", False)
        )
        program_id = (
            "ninetoothed_program_id" if uses_grid_stride_loop else "tl.program_id(0)"
        )
        swizzle_setup = ""

        if swizzle:
            num_pid_m, num_pid_n = (
                replace_symbols(
                    str(axis),
                    {f"_ninetoothed_{name.lower()}": name for name, _ in private_meta},
                )
                for axis in context.outer_axes[-2:]
            )
            swizzle_setup = (
                f"nt_num_pid_m = tl.maximum({num_pid_m}, 1)\n"
                f"nt_num_pid_n = tl.maximum({num_pid_n}, 1)\n"
                "nt_pid_2d_total = nt_num_pid_m * nt_num_pid_n\n"
                f"nt_pid_2d = {program_id} % nt_pid_2d_total\n"
                "nt_batch = " + program_id + " // nt_pid_2d_total\n"
                f"nt_num_pid_in_group = {group_size_m} * nt_num_pid_n\n"
                "nt_group_id = nt_pid_2d // nt_num_pid_in_group\n"
                f"nt_first_pid_m = nt_group_id * {group_size_m}\n"
                f"nt_group_size_m = tl.minimum(nt_num_pid_m - nt_first_pid_m, {group_size_m})\n"
                "nt_pid_in_group = nt_pid_2d % nt_num_pid_in_group\n"
                "nt_pid_m = nt_first_pid_m + nt_pid_in_group % nt_group_size_m\n"
                "nt_pid_n = nt_pid_in_group // nt_group_size_m\n"
                "nt_swizzled_pid = nt_batch * nt_pid_2d_total + "
                "nt_pid_m * nt_num_pid_n + nt_pid_n\n"
            )
            body = body.replace("tl.program_id(0)", "nt_swizzled_pid")
            program_id = "nt_swizzled_pid"

        if context.block_program:
            block = "1"
            offsets = "0"
        elif context.scalar_program:
            block = "1"
            offsets = program_id
        elif context.vector_program:
            block = f"triton.next_power_of_2({context.total})"
            offsets = "tl.arange(0, BLOCK)"
        else:
            block = str(block_size)
            offsets = f"{program_id} * BLOCK + tl.arange(0, BLOCK)"

        launch_params = ", ".join(
            (
                *public_launch_params,
                *[
                    f"_ninetoothed_{name.lower()}={value}"
                    for name, value in private_meta
                ],
                f"_ninetoothed_num_warps={num_warps}",
                f"_ninetoothed_num_stages={num_stages}",
            )
        )
        launch_metadata = ""
        fallback = target_metadata.get("triton_ub_fallback_block_size")

        if (
            fallback is not None
            and not has_explicit_program_grid
            and "NINETOOTHED_TRITON_BLOCK_SIZE" not in os.environ
            and fallback < block_size
        ):
            if fallback < 1 or fallback & (fallback - 1):
                raise ValueError(
                    "Triton fallback block size must be a positive power of two."
                )

            # Only flat launches can resize BLOCK without changing the tile
            # contract. Recompute the grid from the selected size on retry.
            launch_params += ", _ninetoothed_retry_ub=False"
            block = f"{block} if not _ninetoothed_retry_ub else {fallback}"
            launch_metadata = (
                f"launch_{kernel.kernel_name}._ninetoothed_retry_ub = True\n"
            )

        launch_grid = f"({context.grid_total},)"
        launch_guard = ""

        mask = (
            "True"
            if context.block_program or context.scalar_program
            else f"offsets < ({context.total})"
        )

        if uses_grid_stride_loop:
            loop_program_id = "ninetoothed_program_id"
            logical_total = (
                context.grid_total
                if has_explicit_program_grid
                else f"triton.cdiv({context.grid_total}, block)"
            )
            kernel_grid_total = replace_symbols(
                context.grid_total,
                {f"_ninetoothed_{name.lower()}": name for name, _value in private_meta},
            )
            kernel_logical_total = (
                kernel_grid_total
                if has_explicit_program_grid
                else f"tl.cdiv({kernel_grid_total}, BLOCK)"
            )
            body = _grid_stride_body(body, loop_program_id)
            loop_swizzle = (
                common.indent_block(swizzle_setup, "    ") + "\n"
                if swizzle_setup
                else ""
            )

            kernel_body = (
                f"for {loop_program_id} in tl.range(tl.program_id(0), "
                f"{kernel_logical_total}, tl.num_programs(0)):\n"
                f"{loop_swizzle}"
                f"    offsets = {offsets}\n"
                f"    {self.index_name} = offsets\n"
                f"    mask = {mask}\n"
                f"{common.indent_block(body, '    ')}"
            )

            if grid_limit is not None:
                launch_guard = (
                    f"    if _ninetoothed_num_warps > {grid_limit}:\n"
                    '        raise ValueError("Triton num_warps cannot exceed the grid limit.")\n'
                )

            cap = (
                f"max(1, {grid_limit} // _ninetoothed_num_warps)"
                if grid_limit is not None
                else None
            )

            if persistent_programs is not None:
                cap = (
                    f"min({cap}, {persistent_programs})"
                    if cap
                    else str(persistent_programs)
                )

            launch_grid = f"(min({logical_total}, {cap}),)"
        elif not has_explicit_program_grid:
            program_count = f"triton.cdiv({context.grid_total}, block)"
            launch_grid = f"({program_count},)"

        if not uses_grid_stride_loop:
            kernel_body = (
                f"{swizzle_setup}offsets = {offsets}\n"
                f"{self.index_name} = offsets\n"
                f"mask = {mask}\n"
                f"{body}"
            )

        result = context.outputs[0] if context.outputs else "None"

        source = f'''"""Triton lowering generated by NineToothed from ssa.Program.

Kernel: {kernel.kernel_name}
Lowering IR: ssa.Program
"""

import triton
import triton.language as tl
from math import floor
from triton.language.extra import libdevice
{_RUNTIME_REDUCTION_IDENTITY if "_nt_reduction_identity(" in body else ""}
{_CAST_LIKE if "_nt_cast_like(" in body or "_nt_exp_input(" in body else ""}
{_NT_WHERE_LIKE if "_nt_where_like(" in body else ""}
{_EXP_INPUT if "_nt_exp_input(" in body else ""}
{_VECTOR_ELEMENT if "_nt_vector_element(" in body else ""}
{_NT_SELECT_NEG_INF if "_nt_select_neg_inf(" in body else ""}
{_NT_FMOD if "_nt_fmod(" in body else ""}
{_NT_COPYSIGN if "_nt_copysign(" in body else ""}
{_NT_NEARBYINT if "_nt_nearbyint(" in body else ""}
{_NT_ERF if "_nt_erf(" in body else ""}
{_NT_REDUCE_MIN if "_nt_reduce_min(" in body else ""}

@triton.jit
def {kernel.kernel_name}_kernel(
    {params},
):
{common.indent_block(kernel_body, "    ")}

def launch_{kernel.kernel_name}({launch_params}):
    block = {block}
{launch_guard}    grid = {launch_grid}
    {kernel.kernel_name}_kernel[grid](
        {kernel_args},
        {private_kernel_args}
        BLOCK=block,
        num_warps=_ninetoothed_num_warps,
        num_stages=_ninetoothed_num_stages,
    )
    return {result}
{launch_metadata}'''

        if target_metadata.get("triton_canonical_cdiv", False):
            kernel_source, launch_source = source.split(
                f"def launch_{kernel.kernel_name}", 1
            )

            return _canonicalize_ceil_divisions(
                kernel_source,
                positive_tiles=positive_tiles,
                constexpr_extents=set(context.shape_params) - runtime_params,
            ) + (
                _canonicalize_ceil_divisions(
                    f"def launch_{kernel.kernel_name}" + launch_source,
                    host=True,
                    positive_tiles=positive_tiles,
                )
            )
        return source


_NT_SELECT_NEG_INF = """
@triton.jit
def _nt_select_neg_inf(condition, value):
    if len(condition.shape) == 0:
        if value.dtype.is_floating():
            if condition:
                result = tl.full(value.shape, -float('inf'), value.dtype)
            else:
                result = value
            return result
    return tl.where(condition, -float('inf'), value)
"""

_NT_FMOD = """
@triton.jit
def _nt_normalize_mantissa(mantissa, exponent):
    # Shift the leading one to bit 23, including for subnormal operands.
    for i in tl.static_range(5):
        shift = 16 >> i
        small = mantissa < (1 << (24 - shift))
        mantissa = tl.where(small, mantissa << shift, mantissa)
        exponent = tl.where(small, exponent - shift, exponent)
    return mantissa, exponent


@triton.jit
def _nt_fmod(x, y):
    dtype = (x + y).dtype
    if dtype != tl.float32:
        return libdevice.fmod(x, y)
    else:
        # Materialize constexpr operands and broadcast both to the result shape.
        mask = tl.full((x + y).shape, True, tl.int1)
        xb = tl.where(mask, x, 0.0).to(dtype).to(tl.int32, bitcast=True)
        yb = tl.where(mask, y, 0.0).to(dtype).to(tl.int32, bitcast=True)
        ax = xb & 0x7fffffff
        ay = yb & 0x7fffffff
        ex = ax >> 23
        ey = ay >> 23
        mx = (ax & 0x7fffff) | tl.where(ex > 0, 0x800000, 0)
        my = (ay & 0x7fffff) | tl.where(ey > 0, 0x800000, 0)
        my, ey = _nt_normalize_mantissa(my, tl.maximum(ey, 1))
        # Binary long division. Before each subtraction mx < 2*my. The
        # intermediate fits in 25 bits even across the full exponent range.
        invalid = (ax >= 0x7f800000) | (ay > 0x7f800000) | (ay == 0)
        gap = tl.where((ax >= ay) & ~invalid, tl.maximum(ex, 1) - ey, 0)
        for i in range(tl.max(gap)):
            reduced = tl.where(mx >= my, mx - my, mx)
            mx = tl.where(i < gap, reduced << 1, mx)
        r = tl.where(mx >= my, mx - my, mx)
        m, e = _nt_normalize_mantissa(r, ey)
        normal = (m & 0x7fffff) | (tl.maximum(e, 0) << 23)
        subnormal = m >> tl.minimum(31, tl.maximum(0, 1 - e))
        bits = tl.where(e > 0, normal, subnormal)
        bits = tl.where(r == 0, 0, bits)
        bits = tl.where(ax < ay, ax, bits) | (xb ^ ax)
        return tl.where(invalid, 0x7fc00000, bits).to(tl.float32, bitcast=True)
"""

_NT_COPYSIGN = """
@triton.jit
def _nt_copysign(x, y):
    dtype = (x + y).dtype
    value = tl.where(tl.full((), True, tl.int1), x, tl.full((), 0, dtype)).to(dtype)
    sign_source = tl.where(tl.full((), True, tl.int1), y, tl.full((), 0, dtype)).to(dtype)
    if dtype == tl.float64:
        bits = value.to(tl.uint64, bitcast=True) & 0x7fffffffffffffff
        sign = sign_source.to(tl.uint64, bitcast=True) & 0x8000000000000000
        return (bits | sign).to(tl.float64, bitcast=True)
    elif dtype == tl.float32:
        bits = value.to(tl.uint32, bitcast=True) & 0x7fffffff
        sign = sign_source.to(tl.uint32, bitcast=True) & 0x80000000
        return (bits | sign).to(tl.float32, bitcast=True)
    elif dtype == tl.bfloat16:
        bits = value.to(tl.uint16, bitcast=True) & 0x7fff
        sign = sign_source.to(tl.uint16, bitcast=True) & 0x8000
        return (bits | sign).to(tl.bfloat16, bitcast=True)
    else:
        bits = value.to(tl.uint16, bitcast=True) & 0x7fff
        sign = sign_source.to(tl.uint16, bitcast=True) & 0x8000
        return (bits | sign).to(tl.float16, bitcast=True)
"""

_NT_WHERE_LIKE = """
@triton.jit
def _nt_where_like(condition, value, other):
    return tl.where(condition, value, tl.full((), other, value.dtype))
"""

_NT_NEARBYINT = """
@triton.jit
def _nt_nearbyint(x):
    if x.dtype == tl.float64:
        value = x
    else:
        value = x.to(tl.float32)
    floor_value = tl.floor(value)
    fraction = value - floor_value
    odd = (floor_value - 2.0 * tl.floor(floor_value * 0.5)) != 0.0
    rounded = tl.where((fraction > 0.5) | ((fraction == 0.5) & odd), floor_value + 1.0, floor_value)
    return tl.where((rounded == 0.0) & (value < 0.0), -0.0, rounded).to(x.dtype)
"""

_NT_ERF = """
@triton.jit
def _nt_erf(x):
    value = x.to(tl.float32)
    magnitude = tl.abs(value)
    t = 1.0 / (1.0 + 0.3275911 * magnitude)
    polynomial = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    approximation = 1.0 - polynomial * tl.exp(-magnitude * magnitude)
    square = magnitude * magnitude
    series = magnitude * (1.1283791670955126 * (1.0 + square * (-1.0 / 3.0 + square * (1.0 / 10.0 + square * (-1.0 / 42.0 + square / 216.0)))))
    result = tl.where(magnitude < 0.5, series, approximation)
    negative = (value.to(tl.uint32, bitcast=True) & 0x80000000) != 0
    return tl.where(negative, -result, result).to(x.dtype)
"""


def _render_index_expr(expression) -> str:
    return common.rewrite_index_math(expression.render(), c_style=False)


def _render_access_expression(expression, replacements) -> str:
    return common.rewrite_index_math(
        replace_symbols(expression.render(), replacements),
        c_style=False,
    )


TARGET = TritonTarget()


def emit(kernel: Kernel):
    target = TARGET

    if _target_metadata(kernel).get("triton_reduce_min_via_max", False):
        target = replace(TARGET, reduce_min_via_max=True)

    return common.emit(kernel, target)


__all__ = ["TARGET", "TritonTarget", "emit"]


_NT_REDUCE_MIN = """

@triton.jit
def _nt_reduce_min(value, axis: tl.constexpr):
    if value.dtype.is_floating():
        return -tl.max(-value, axis=axis)
    elif value.dtype == tl.int1:
        return tl.max(tl.where(value, 0, 1), axis=axis) == 0
    else:
        return ~tl.max(~value, axis=axis)
"""


_CAST_LIKE = """

@triton.jit
def _nt_cast_like(value, reference):
    tensor_reference = reference
    return value.to(tensor_reference.dtype)
"""


_EXP_INPUT = """

@triton.jit
def _nt_exp_input(value):
    tensor_value = _nt_cast_like(value, value)
    if tensor_value.dtype == tl.float16:
        return tensor_value.to(tl.float32)
    elif tensor_value.dtype == tl.bfloat16:
        return tensor_value.to(tl.float32)
    else:
        return tensor_value
"""


_VECTOR_ELEMENT = """

@triton.jit
def _nt_vector_element(value, index):
    width: tl.constexpr = value.dtype.primitive_bitwidth
    if width <= 8:
        bit_dtype = tl.uint8
    elif width == 16:
        bit_dtype = tl.uint16
    elif width == 32:
        bit_dtype = tl.uint32
    else:
        bit_dtype = tl.uint64
    if width == 1:
        bits = value.to(bit_dtype)
    else:
        bits = value.to(bit_dtype, bitcast=True)
    selected = tl.max(
        tl.where(tl.arange(0, value.shape[0]) == index, bits, tl.full(value.shape, 0, bit_dtype)),
        axis=0,
    ).to(bit_dtype)
    if value.dtype == tl.int1:
        return selected.to(value.dtype)
    return selected.to(value.dtype, bitcast=True)

"""


_RUNTIME_REDUCTION_IDENTITY = """

@triton.jit
def _nt_reduction_identity(dtype: tl.constexpr, operator: tl.constexpr, shape: tl.constexpr):
    dtype = dtype.value
    width: tl.constexpr = dtype.primitive_bitwidth
    if operator == "sum":
        if dtype.is_int():
            if width < 32:
                if dtype.is_int_signed():
                    return tl.full(shape, 0, tl.int32)
                return tl.full(shape, 0, tl.uint32)
        return tl.full(shape, 0, dtype)
    elif dtype == tl.float8e4nv:
        if operator == "max":
            return tl.full(shape, -448, dtype)
        else:
            return tl.full(shape, 448, dtype)
    elif dtype.is_floating():
        if operator == "max":
            return tl.full(shape, float("-inf"), dtype)
        else:
            return tl.full(shape, float("inf"), dtype)
    else:
        if width == 1:
            minimum, maximum = 0, 1
        elif dtype.is_int_signed():
            minimum, maximum = -(1 << (width - 1)), (1 << (width - 1)) - 1
        else:
            minimum, maximum = 0, (1 << width) - 1
        if operator == "max":
            return tl.full(shape, minimum, dtype)
        return tl.full(shape, maximum, dtype)
"""
