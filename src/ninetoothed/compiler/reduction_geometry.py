"""Prove compatible source-bound domains for arranged reductions."""

import re
from functools import cache

from ninetoothed.compiler.effects import (
    broadcast_view_parts,
    is_pointwise_expression,
)


def reduction_inputs_share_domain(
    operations, value_types, tensors, *, size_constraints=None, allow_padded_other=False
):
    """Prove matching source-bound domains for regular, single-level tiles.

    Every tensor's domain is written with its own size symbols, so ``x`` and
    ``residual`` tiled alike never compare equal.  When ``size_constraints``
    is a list, a plain-tiled reduction input is compared under the size
    symbols of the first such input the proof reaches, and the
    ``((size,), (reference,))`` equalities that this relies on are appended
    to it.  Only a caller that checks them at every launch, with a fallback
    for launches that violate them, may pass the list; tensors the proof
    never reaches, such as the outputs, are left out. ``allow_padded_other``
    is reserved for checked row coarsening: row-axis reductions cannot mix
    padding lanes with valid rows, and the terminal store masks padding rows.
    """
    inputs = {tensor.name: tensor for tensor in tensors}
    producers = {value.name: op for op in operations for value in op.results}
    sizes = (
        _renameable_sizes(tensors, value_types) if size_constraints is not None else {}
    )
    reference = []
    assumed = []

    def rename(name, text):
        if name not in sizes:
            return text

        if not reference:
            reference.append(sizes[name])

        mapping = {
            size: expected
            for size, expected in zip(sizes[name], reference[0])
            if size != expected
        }

        if len(sizes[name]) != len(reference[0]) or not mapping:
            return text

        assumed.extend(((size,), (expected,)) for size, expected in mapping.items())
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, mapping)) + r")\b")

        return pattern.sub(lambda match: mapping[match.group(1)], text)

    @cache
    def domains(name):
        if name in inputs:
            tensor = inputs[name]
            attrs = {**value_types[name].attrs, **tensor.attrs}

            if attrs.get("source_ndim", tensor.ndim) == 0:
                return frozenset()

            if (
                not allow_padded_other
                and attrs.get("other") is not None
                and tuple(map(str, attrs.get("source_shape", ())))
                != tuple(map(str, attrs.get("application_shape", tensor.shape)))
            ):
                return None

            layout = tensor.layout

            if layout is None and not attrs:
                return frozenset({(tuple(map(str, tensor.shape)), "True")})

            allowed_ops = (
                {"tile", "expand", "unsqueeze", "squeeze", "flatten", "permute"}
                if allow_padded_other
                else {"tile", "expand", "unsqueeze", "squeeze"}
            )

            if (
                layout is None
                or len(layout.levels) != 1
                or len(layout.value_accesses) != 1
                or tensor.jagged_dim is not None
                or attrs.get("custom_tiling", True)
                or attrs.get("layout_operations") is None
                or set(attrs["layout_operations"]) - allowed_ops
            ):
                return None

            app_shape = tuple(
                rename(name, dim.render()) for dim in layout.application_shape
            )

            if allow_padded_other and "flatten" in attrs["layout_operations"]:
                return frozenset({(app_shape, "<flattened>")})

            return frozenset(
                {
                    (
                        app_shape,
                        rename(name, layout.value_accesses[0].predicate.render()),
                    )
                }
            )

        op = producers.get(name)

        if op is None:
            type_ = value_types.get(name)

            if type_ is not None and type_.kind == "tensor":
                return (
                    None
                    if type_.attrs
                    else frozenset({(tuple(map(str, type_.shape)), "True")})
                )
            return None if name.startswith("%") else frozenset()

        if op.opcode.startswith(("dtype.", "shape.", "reduce.")) or (
            allow_padded_other and op.opcode == "index.offset"
        ):
            return frozenset()

        dependencies = tuple(domains(operand) for operand in op.operands)
        parts = broadcast_view_parts(op)

        if op.opcode in {"tensor.zeros", "tensor.full"} and all(
            dependency == frozenset() for dependency in dependencies
        ):
            return frozenset()

        if (
            parts is not None
            and dependencies
            and all(dependency == frozenset() for dependency in dependencies)
        ):
            return frozenset()

        if not is_pointwise_expression(op) and not (
            parts is not None and all(part == ":" for part in parts)
        ):
            return None

        result = frozenset()

        for operand, dependency in zip(op.operands, dependencies):
            if dependency is None or (
                dependency and value_types[operand].shape != value_types[name].shape
            ):
                return None

            result |= dependency

        return result if len(result) <= 1 else None

    shared = all(
        domains(op.operands[0]) is not None
        for op in operations
        if op.opcode.startswith("reduce.")
    )

    if shared and size_constraints is not None:
        size_constraints.extend(dict.fromkeys(assumed))

    return shared


def _renameable_sizes(tensors, value_types):
    """Return the source size symbols of every plain-tiled tensor."""
    sizes = {}

    for tensor in tensors:
        type_ = value_types.get(tensor.name)
        attrs = {**(type_.attrs if type_ is not None else {}), **tensor.attrs}
        shape = tuple(map(str, attrs.get("source_shape", ())))

        if (
            tuple(attrs.get("layout_operations") or ()) == ("tile",)
            and not attrs.get("custom_tiling", True)
            and shape
            and all(re.fullmatch(r"[A-Za-z_]\w*", size) for size in shape)
        ):
            sizes[tensor.name] = shape

    return sizes
