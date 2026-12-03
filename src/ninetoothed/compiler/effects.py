"""Effect boundary shared by legality analyses and optional transforms."""

from typing import NamedTuple

_POINTWISE_CALLS = frozenset(
    {
        "abs",
        "ceil",
        "cos",
        "erf",
        "exp",
        "exp2",
        "expm1",
        "floor",
        "log",
        "log2",
        "log1p",
        "pow",
        "reciprocal",
        "round",
        "rsqrt",
        "sigmoid",
        "sin",
        "sqrt",
        "tanh",
        "trunc",
    }
)


def broadcast_view_parts(operation):
    """Recognize full slices and inserted singleton axes without reindexing."""
    if operation.opcode != "tensor.view":
        return None

    parts = tuple(
        part.strip()
        for part in str(operation.attrs.get("subscript", "")).strip("()").split(",")
        if part.strip()
    )

    return parts if parts and all(part in {":", "None"} for part in parts) else None


def is_pointwise_expression(operation):
    """Identify value operations whose coordinates follow ordinary broadcasting."""
    return not operation.regions and (
        operation.opcode.startswith(("arith.", "cmp."))
        or (operation.opcode.startswith("math.") and operation.opcode != "math.rand")
        or operation.opcode in {"tensor.cast", "select.where"}
        or operation.opcode.startswith("call.")
        and operation.opcode[5:] in _POINTWISE_CALLS
    )


class _ReadValue(NamedTuple):
    roots: frozenset[str] = frozenset()
    dependent: bool = False
    pointer: bool = False


def tensor_read_pressure(program):
    """Count backing tensors read and detect dependent addresses inside loops.

    Tensor operands are implicit loads when consumed as values. Views and
    pointer construction only carry an address until the value is read.
    """
    reads = set()
    loop_indexed_loads = False
    empty = _ReadValue()
    inputs = {
        value.name: _ReadValue(
            frozenset({value.name}) if value.type.kind == "tensor" else frozenset(),
            pointer=value.type.kind == "pointer",
        )
        for value in program.inputs
    }

    def visit(block, values, in_loop=False):
        def read(operands, *, dereference=False):
            nonlocal loop_indexed_loads
            dependent = False
            for roots, indexed, pointer in operands:
                dependent |= indexed
                if dereference or not pointer:
                    reads.update(roots)
                    loop_indexed_loads |= (
                        in_loop and indexed and (dereference or bool(roots))
                    )
                    dependent |= dereference or bool(roots)
            return dependent

        for op in block.operations:
            code = op.opcode
            operands = tuple(values.get(name, empty) for name in op.operands)
            sources = list(operands)
            result = empty

            if code in {"tensor.view", "tensor.extract", "mem.data_ptr"}:
                base = operands[0]
                result = _ReadValue(
                    base.roots,
                    read(operands[1:]) or base.dependent,
                    code == "mem.data_ptr",
                )
            elif code == "index.offset":
                result = _ReadValue(dependent=operands[0].dependent)
            elif code.startswith(("shape.", "dtype.")) or code == "tensor.stride":
                pass
            elif code == "mem.load":
                result = _ReadValue(dependent=read(operands, dereference=True))
            elif code == "mem.store":
                indices = op.attrs.get("indices", ())
                indices = (indices,) if isinstance(indices, str) else indices
                read((operands[0], *(values.get(name, empty) for name in indices)))
            elif code == "scf.yield":
                return tuple(
                    _ReadValue(
                        operand.roots if operand.pointer else frozenset(),
                        read((operand,)),
                        operand.pointer,
                    )
                    for operand in operands
                )
            else:
                dependent = read(operands)
                for region in op.regions:
                    local = dict(values)
                    if code == "scf.for":
                        induction, *carried = region.args
                        local[induction.name] = _ReadValue(
                            dependent=any(
                                value.roots or value.dependent for value in operands[:3]
                            )
                        )
                        for arg, initial in zip(carried, operands[3:]):
                            local[arg.name] = _ReadValue(
                                initial.roots if initial.pointer else frozenset(),
                                True,
                                initial.pointer,
                            )
                    yielded = visit(region, local, in_loop or code == "scf.for")
                    dependent |= any(value.dependent for value in yielded)
                    sources.extend(yielded)
                result = _ReadValue(dependent=dependent)

            for value in op.results:
                if value.type.kind == "pointer" and code != "mem.data_ptr":
                    roots = frozenset().union(
                        *(source.roots for source in sources if source.pointer)
                    )
                    values[value.name] = _ReadValue(roots, result.dependent, True)
                else:
                    values[value.name] = result

        return ()

    for block in program.blocks:
        visit(block, dict(inputs))

    return len(reads), loop_indexed_loads


def pure_expression(operation):
    """Whitelist deterministic expressions; unknown operations are barriers."""
    return not operation.regions and (
        operation.opcode.startswith(("arith.", "cmp.", "reduce."))
        or (operation.opcode.startswith("math.") and operation.opcode != "math.rand")
        or operation.opcode
        in {
            "dtype.constant",
            "dtype.of",
            "dtype.select",
            "select.where",
            "shape.dim",
            "tensor.stride",
            "tensor.cast",
            "tensor.extract",
            "tensor.view",
            "tensor.zeros",
            "tensor.full",
            "index.offset",
        }
    )
