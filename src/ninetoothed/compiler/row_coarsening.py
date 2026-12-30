"""Coarsen unit-row reductions into multi-row block programs.

Row reductions are commonly arranged one row per tile, ``x.tile((1, w))``.
For a small static ``w`` that launches one tiny program per row, which wastes
most of each program on index and mask setup; on an RTX 5070 Laptop a
``(32768, 16)`` softmax runs 4-8x slower than with 64 rows per program.

When such a kernel was scheduled as a row-vector reduction (every reduction
runs along the row and every other operation is row-local), arranging the
same tensors as ``x.tile((rows, w))`` computes exactly the same values: each
row of the larger tile is processed independently and partial tiles are
masked.  This module recompiles the application under that arrangement with
the existing row-grouping pass, and keeps the result only when the backend
proves a block row-group schedule for it.  Anything else keeps the original
compilation, so the transformation never changes which kernels compile.

A row width given by a tensor size symbol, as in ``x.tile((1, -1))``, is only
known at launch.  Such a kernel keeps its compilation and records a width
specialization: the first launch with an eligible width compiles the same
request with that size bound to the value, which then coarsens like a static
width.  The specialized kernel only runs for that width, since its launch
contract checks the bound size; every other launch uses the original kernel.

Set ``NINETOOTHED_ROW_COARSENING=0`` to disable it.  A platform profile can
tune or disable it through ``metadata["triton_row_coarsening"]`` with the keys
``enabled``, ``target_elements`` and ``max_rows``; the environment variables
``NINETOOTHED_ROW_COARSENING_ELEMENTS`` and ``NINETOOTHED_ROW_COARSENING_MAX_ROWS``
override the two sizes, e.g. to sweep them on a new device.
"""

import os
from dataclasses import dataclass, replace
from typing import Any

from ninetoothed.backends.core import Target
from ninetoothed.naming import is_meta

ENVIRONMENT_VARIABLE = "NINETOOTHED_ROW_COARSENING"
ELEMENTS_VARIABLE = "NINETOOTHED_ROW_COARSENING_ELEMENTS"
MAX_ROWS_VARIABLE = "NINETOOTHED_ROW_COARSENING_MAX_ROWS"
PROFILE_KEY = "triton_row_coarsening"
GROUP_PASS = "ssa.group_reduction_rows"

#: Default elements per coarsened tile; 512-1024 was fastest for widths 8-64
#: on an RTX 5070 Laptop.
TARGET_ELEMENTS = 1024
MAX_ROWS = 64


def coarsen_row_reductions(compiler, request, compilation):
    """Return a coarsened compilation of ``request``, or ``None`` to keep it."""
    rows = coarsening_rows(request, compilation)

    if rows is None:
        return None

    from ninetoothed.compiler.driver import _compile_kernel
    from ninetoothed.compiler.passes import default_spec
    from ninetoothed.compiler.row_reductions import (
        LAUNCH_CHECKED_SIZES,
        _checked_coarsening_compile,
    )
    from ninetoothed.tensor import ROW_COARSENING

    token = ROW_COARSENING.set(rows)

    try:
        module = compiler.frontend(request)
    except Exception:  # noqa: BLE001 - an arrangement that cannot be widened
        return None
    finally:
        ROW_COARSENING.reset(token)

    if not _uniformly_coarsened(module, rows, _row_extent(compilation)):
        return None

    if any(
        op.opcode == "shape.dim" and not op.attrs.get("source", False)
        for op in module.program.blocks[0].operations
    ):
        # The application observes the logical tile shape.
        return None

    passes = default_spec(compilation.target.backend.value).passes
    insertion = passes.index("ssa.select_schedule") + 1
    pipeline = (*passes[:insertion], GROUP_PASS, *passes[insertion:])

    try:
        pass_options = dict(request.pass_options or {})
        pass_options[GROUP_PASS] = dict(pass_options.get(GROUP_PASS, {})) | {
            # The coarsened launch checks these and falls back when they fail.
            LAUNCH_CHECKED_SIZES: True
        }

        with _checked_coarsening_compile():
            coarsened = _compile_kernel(
                replace(request, pipeline=pipeline, pass_options=pass_options),
                module=module,
            )
    except Exception:  # noqa: BLE001 - keep the proven original schedule
        return None

    metadata = coarsened.artifact.metadata
    group = metadata.get("ssa_schedule", {}).get("row_group", {})

    if not (group.get("enabled") and metadata.get("program_mode", {}).get("block")):
        return None

    return replace(
        coarsened,
        uncoarsened=compilation,
        artifact=replace(
            coarsened.artifact,
            metadata=dict(metadata) | {"row_coarsening": {"rows": rows}},
        ),
    )


def coarsening_rows(request, compilation):
    """Return the rows per tile to coarsen ``compilation`` to, if eligible."""
    if not _unit_row_reduction(request, compilation):
        return None

    extent = _row_extent(compilation)

    if extent is None:
        return None

    return _rows_for_width(extent, coarsening_parameters(compilation.target))


@dataclass(frozen=True)
class RowWidthSpecialization:
    """Bind a launch-time row width to coarsen a symbolic-width reduction.

    ``request`` is the original Python request.  ``bindings`` are the shape
    bindings ``(symbol, public argument, dimension)`` of every row tensor's
    width; a launch is specialized only when they all hold one eligible value.
    """

    request: Any
    bindings: tuple[tuple[str, str, int], ...]
    meta_symbols: tuple[str, ...] = ()
    max_width: int | None = None


def row_width_specialization(request, compilation):
    """Return how to specialize a symbolic-width row reduction, or ``None``.

    The kernel must qualify for coarsening in every way except a static row
    width, and that width must be the size of a tensor argument.

    A width set by a power-of-two meta-parameter, as in ``x.tile((1, BLOCK))``
    with a per-row ``out.tile((1,))``, only launches when the row fits one
    tile: a narrower tile gives the input more tiles than the output and fails
    the launch-time domain check.  Binding the meta-parameter to the row's own
    width is then that same single-tile computation.  The row tensors' sizes
    are bound with it, so the specialized kernel's launch contract rejects any
    other width, and widths above the meta-parameter's upper bound, which no
    tuning candidate accepts, are not specialized.
    """
    if not _unit_row_reduction(request, compilation) or _row_extent(compilation):
        return None

    if coarsening_parameters(compilation.target) is None:
        return None

    shapes = {
        binding.name: binding
        for binding in compilation.launch_abi.kernel_args
        if binding.kind == "shape"
        and binding.source is not None
        and isinstance(binding.dim, int)
    }
    extent = str(
        compilation.artifact.metadata["ssa_schedule"]["reduction"].get("extent")
    )

    if is_meta(extent):
        return _meta_width_specialization(request, compilation, extent, shapes)

    symbols = [extent]

    for tensor in compilation.kernel.tensors:
        attrs = tensor.attrs
        shape = tuple(map(str, attrs.get("application_shape", ())))

        if (
            tuple(attrs.get("layout_operations") or ()) == ("tile",)
            and attrs.get("source_ndim") == 2
            and len(shape) == 2
            and not shape[1].isdigit()
            and shape[1] not in symbols
        ):
            symbols.append(shape[1])

    if any(symbol not in shapes for symbol in symbols):
        return None

    return RowWidthSpecialization(
        request=request,
        bindings=tuple(
            (symbol, shapes[symbol].source, shapes[symbol].dim) for symbol in symbols
        ),
    )


def _meta_width_specialization(request, compilation, extent, shapes):
    domain = dict(compilation.kernel.metadata.get("meta_domains", {})).get(extent)

    if (
        not domain
        or not domain.get("power_of_two")
        or isinstance(domain.get("upper"), bool)
        or not isinstance(domain.get("upper"), int)
    ):
        return None

    symbols = []
    has_single_tile_row = False

    for tensor in compilation.kernel.tensors:
        attrs = tensor.attrs
        shape = tuple(map(str, attrs.get("application_shape", ())))
        source = tuple(map(str, attrs.get("source_shape", ())))

        if tuple(attrs.get("layout_operations") or ()) != ("tile",):
            continue

        if extent in shape:
            # Only a 2-D row tensor tiled ``(1, extent)`` is understood.
            if (
                attrs.get("source_ndim") != 2
                or shape != ("1", extent)
                or len(source) != 2
                or source[1] not in shapes
            ):
                return None

            if source[1] not in symbols:
                symbols.append(source[1])
        elif (
            tensor.name in compilation.launch_abi.outputs
            and shape == ("1",)
            and attrs.get("source_ndim") == 1
        ):
            has_single_tile_row = True
        elif (
            tensor.name in compilation.launch_abi.outputs
            and shape == ("1", "1")
            and attrs.get("source_ndim") == 2
            and len(source) == 2
            and source[1] == "1"
        ):
            has_single_tile_row = True

    if not symbols or not has_single_tile_row:
        return None

    return RowWidthSpecialization(
        request=request,
        bindings=tuple(
            (symbol, shapes[symbol].source, shapes[symbol].dim) for symbol in symbols
        ),
        meta_symbols=(extent,),
        max_width=domain["upper"],
    )


def specialized_width(widths, parameters, max_width=None):
    """Return the common row width to specialize for, if it would coarsen.

    ``parameters`` are the ``coarsening_parameters`` of the target, and
    ``max_width`` an upper bound on the width, if any.
    """
    if not widths or any(width != widths[0] for width in widths):
        return None

    width = widths[0]

    if isinstance(width, bool) or not isinstance(width, int):
        return None

    if max_width is not None and width > max_width:
        return None

    return width if _rows_for_width(width, parameters) is not None else None


def compile_width_specialization(specialization, width):
    """Compile the request with its row width bound to ``width``.

    Return the compilation only if it was coarsened; it then carries its own
    uncoarsened fallback for the other launch-checked constraints.
    """
    from ninetoothed.compiler.driver import DEFAULT_COMPILER

    request = specialization.request
    values = (
        dict(request.specialization_values or {})
        | {symbol: width for symbol, _source, _dim in specialization.bindings}
        | dict.fromkeys(specialization.meta_symbols, width)
    )
    compilation = DEFAULT_COMPILER.compile(
        replace(request, specialization_values=values)
    )

    if "row_coarsening" not in compilation.artifact.metadata:
        return None

    return compilation


def _unit_row_reduction(request, compilation):
    if os.environ.get(ENVIRONMENT_VARIABLE, "1") == "0":
        return False

    if (
        request.frontend is not None
        or request.arrangement is None
        or request.application is None
        or request.caller != "torch"
        or request.pipeline is not None
        or compilation.target.backend != Target.TRITON
    ):
        return False

    metadata = compilation.artifact.metadata

    if not metadata.get("program_mode", {}).get("vector"):
        return False

    reduction = metadata.get("ssa_schedule", {}).get("reduction", {})

    return reduction.get("mode") == "row-vector" and tuple(
        map(str, reduction.get("parallel_shape", ()))
    ) == ("1",)


def _rows_for_width(extent, parameters):
    if parameters is None or extent < 1 or extent & (extent - 1):
        return None

    target_elements, max_rows = parameters
    rows = min(max_rows, target_elements // extent)

    return rows if rows >= 2 else None


def _row_extent(compilation):
    reduction = compilation.artifact.metadata.get("ssa_schedule", {}).get(
        "reduction", {}
    )

    try:
        return int(str(reduction.get("extent")))
    except ValueError:
        return None


def coarsening_parameters(target):
    """Return ``(target_elements, max_rows)`` for ``target``, or ``None`` if off."""
    platform = getattr(target, "platform", None)
    settings = dict(getattr(platform, "metadata", {}).get(PROFILE_KEY, {}))

    if not settings.get("enabled", True):
        return None

    target_elements = _positive_power_of_two(
        os.environ.get(ELEMENTS_VARIABLE, settings.get("target_elements")),
        TARGET_ELEMENTS,
        "target_elements",
    )
    max_rows = _positive_power_of_two(
        os.environ.get(MAX_ROWS_VARIABLE, settings.get("max_rows")),
        MAX_ROWS,
        "max_rows",
    )

    return target_elements, max_rows


def _positive_power_of_two(value, default, name):
    if value is None:
        return default

    message = f"Row coarsening `{name}` must be a positive power of two."

    if type(value) is not int and not isinstance(value, str):
        raise ValueError(message)

    try:
        number = int(value)
    except ValueError as exc:
        raise ValueError(message) from exc

    if number < 1 or number & (number - 1):
        raise ValueError(message)

    return number


_COARSENABLE_LAYOUT_OPS = frozenset(
    {"tile", "expand", "unsqueeze", "squeeze", "flatten", "permute"}
)


def _uniformly_coarsened(module, rows, extent):
    """Require every arranged tensor to move to the same ``rows``-row tiles.

    Coarsening is only equivalent when all row tensors move to ``rows``-row
    tiles together; a tensor arranged with unsupported layout ops or
    multi-level tiling would split the program domains. Two broadcast forms of
    a per-column vector are row independent and allowed:
    ``v[None, :].expand((n, -1)).tile((1, w))``, which the coarsened
    arrangement widens like a row tensor, and ``v.tile((w,)).expand((m, -1))``,
    whose single tile is shared by all rows.
    """
    arranged = 0

    for tensor in module.tensors:
        attrs = tensor.attrs

        if not attrs.get("source_ndim", tensor.ndim):
            continue

        shape = tuple(map(str, attrs.get("application_shape", ())))
        operations = tuple(attrs.get("layout_operations") or ())

        if attrs.get("custom_tiling", True):
            return False

        if operations in {("tile",), ("expand", "tile", "unsqueeze")} or (
            "tile" in operations
            and "flatten" in operations
            and set(operations) <= _COARSENABLE_LAYOUT_OPS
        ):
            if len(shape) not in (1, 2) or shape[0] != str(rows):
                return False

            if operations == ("expand", "tile", "unsqueeze") and (
                attrs.get("source_ndim") != 1 or len(shape) != 2
            ):
                return False

            arranged += 1
        elif operations not in {("expand", "tile"), ("tile", "expand")} or (
            attrs.get("source_ndim") != 1 or shape != (str(extent),)
        ):
            return False

    return arranged > 0
