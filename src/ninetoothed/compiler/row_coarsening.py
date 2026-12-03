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

Set ``NINETOOTHED_ROW_COARSENING=0`` to disable it.  A platform profile can
tune or disable it through ``metadata["triton_row_coarsening"]`` with the keys
``enabled``, ``target_elements`` and ``max_rows``; the environment variables
``NINETOOTHED_ROW_COARSENING_ELEMENTS`` and ``NINETOOTHED_ROW_COARSENING_MAX_ROWS``
override the two sizes, e.g. to sweep them on a new device.
"""

import os
from dataclasses import replace

from ninetoothed.backends.core import Target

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
    if os.environ.get(ENVIRONMENT_VARIABLE, "1") == "0":
        return None

    if (
        request.frontend is not None
        or request.arrangement is None
        or request.application is None
        or request.caller != "torch"
        or request.pipeline is not None
        or compilation.target.backend != Target.TRITON
    ):
        return None

    metadata = compilation.artifact.metadata

    if not metadata.get("program_mode", {}).get("vector"):
        return None

    reduction = metadata.get("ssa_schedule", {}).get("reduction", {})

    if reduction.get("mode") != "row-vector" or tuple(
        map(str, reduction.get("parallel_shape", ()))
    ) != ("1",):
        return None

    extent = _row_extent(compilation)

    if extent is None:
        return None

    if extent < 1 or extent & (extent - 1):
        return None

    parameters = coarsening_parameters(compilation.target)

    if parameters is None:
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


def _uniformly_coarsened(module, rows, extent):
    """Require every arranged tensor to move to the same ``rows``-row tiles.

    Coarsening is only equivalent when all row tensors move to ``rows``-row
    tiles together; a tensor arranged any other way (a permutation, a slice,
    a multi-level tile) would keep one-row tiles and split the program
    domains.  Two broadcast forms of a per-column vector are row independent
    and allowed: ``v[None, :].expand((n, -1)).tile((1, w))``, which the
    coarsened arrangement widens like a row tensor, and
    ``v.tile((w,)).expand((m, -1))``, whose single tile is shared by all rows.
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

        if operations in {("tile",), ("expand", "tile", "unsqueeze")}:
            if len(shape) not in (1, 2) or shape[0] != str(rows):
                return False

            if operations != ("tile",) and (
                attrs.get("source_ndim") != 1 or len(shape) != 2
            ):
                return False

            arranged += 1
        elif operations not in {("expand", "tile"), ("tile", "expand")} or (
            attrs.get("source_ndim") != 1 or shape != (str(extent),)
        ):
            return False

    return arranged > 0
