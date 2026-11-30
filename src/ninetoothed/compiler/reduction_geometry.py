"""Prove compatible source-bound domains for arranged reductions."""

import re
from functools import cache

from ninetoothed.compiler.effects import (
    broadcast_view_parts,
    is_pointwise_expression,
)


def reduction_inputs_share_domain(
    operations, value_types, tensors, *, size_constraints=None
):
    """Prove matching source-bound domains for regular, single-level tiles.

    Every tensor's domain is written with its own size symbols, so ``x`` and
    ``residual`` tiled alike never compare equal.  When ``size_constraints``
    is a list, tensors arranged by a plain ``tile`` and of the same source
    rank are compared under the first such tensor's size symbols, and the
    ``((size,), (reference,))`` equalities that makes the proof rely on are
    appended to it for a launch-time validator to check.
    """
    inputs = {tensor.name: tensor for tensor in tensors}
    producers = {value.name: op for op in operations for value in op.results}
    renamings = (
        _size_renamings(tensors, value_types, size_constraints)
        if size_constraints is not None
        else {}
    )

    @cache
    def domains(name):
        if name in inputs:
            tensor = inputs[name]
            attrs = {**value_types[name].attrs, **tensor.attrs}

            if attrs.get("source_ndim", tensor.ndim) == 0:
                return frozenset()

            if attrs.get("other") is not None and tuple(
                map(str, attrs.get("source_shape", ()))
            ) != tuple(map(str, attrs.get("application_shape", tensor.shape))):
                return None

            layout = tensor.layout

            if layout is None and not attrs:
                return frozenset({(tuple(map(str, tensor.shape)), "True")})

            if (
                layout is None
                or len(layout.levels) != 1
                or len(layout.value_accesses) != 1
                or tensor.jagged_dim is not None
                or attrs.get("custom_tiling", True)
                or attrs.get("layout_operations") is None
                or set(attrs["layout_operations"])
                - {"tile", "expand", "unsqueeze", "squeeze"}
            ):
                return None

            rename = renamings.get(name, lambda text: text)

            return frozenset(
                {
                    (
                        tuple(rename(dim.render()) for dim in layout.application_shape),
                        rename(layout.value_accesses[0].predicate.render()),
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

        if op.opcode.startswith(("dtype.", "shape.", "reduce.")):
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

    return all(
        domains(op.operands[0]) is not None
        for op in operations
        if op.opcode.startswith("reduce.")
    )


def _size_renamings(tensors, value_types, size_constraints):
    """Rename plain-tiled tensors' size symbols to the first one's, recording why."""
    reference = None
    renamings = {}

    for tensor in tensors:
        type_ = value_types.get(tensor.name)
        attrs = {**(type_.attrs if type_ is not None else {}), **tensor.attrs}
        sizes = tuple(map(str, attrs.get("source_shape", ())))

        if (
            tuple(attrs.get("layout_operations") or ()) != ("tile",)
            or attrs.get("custom_tiling", True)
            or not sizes
            or not all(re.fullmatch(r"[A-Za-z_]\w*", size) for size in sizes)
        ):
            continue

        if reference is None:
            reference = sizes
            continue

        if len(sizes) != len(reference) or sizes == reference:
            continue

        mapping = dict(zip(sizes, reference))
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, mapping)) + r")\b")
        renamings[tensor.name] = lambda text, mapping=mapping, pattern=pattern: (
            pattern.sub(lambda match: mapping[match.group(1)], text)
        )
        size_constraints.extend(
            ((size,), (expected,))
            for size, expected in mapping.items()
            if size != expected
        )

    return renamings
