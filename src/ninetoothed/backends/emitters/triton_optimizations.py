"""Conservative optimizations for emitted Triton kernel bodies."""

import ast
import operator as operators
from dataclasses import dataclass, field
from itertools import accumulate


def optimize_body(
    body,
    *,
    index_names,
    positive_tiles,
    reserved_names,
    rewrite_2d_coordinates=True,
    simplify_cse_temporaries=False,
    scalar_index_names=frozenset(),
    positive_sizes=frozenset(),
):
    """Simplify integer indices, then reuse arithmetic and reads in basic blocks."""
    for _ in range(4):
        simplifier = _IndexSimplifier(
            index_names,
            positive_tiles,
            rewrite_2d_coordinates=rewrite_2d_coordinates,
            scalar_index_names=scalar_index_names,
            positive_sizes=positive_sizes,
        )
        simplifier.visit(ast.parse(body))

        if not simplifier.edits:
            break

        body = _apply_edits(body, simplifier.edits)

    body, temporaries = _integer_cse(body, simplifier, reserved_names)

    if simplify_cse_temporaries and temporaries:
        for _ in range(4):
            simplifier = _IndexSimplifier(
                set(index_names) | temporaries,
                positive_tiles,
                rewrite_2d_coordinates=rewrite_2d_coordinates,
                scalar_index_names=scalar_index_names,
                positive_sizes=positive_sizes,
            )
            simplifier.scalar_temporaries = temporaries
            simplifier.visit(ast.parse(body))

            if not simplifier.edits:
                break

            body = _apply_edits(body, simplifier.edits)

    return cse_loads(body, reserved_names=reserved_names)


def cse_loads(body, *, reserved_names):
    """Deduplicate identical pure loads within straight-line basic blocks."""
    tree = ast.parse(body)
    groups = []
    _collect_loads(tree.body, groups)
    names = set(reserved_names) | {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    }
    edits = []
    next_id = 0

    for group in groups:
        if len(group.uses) < 2:
            continue

        name = f"_nt_load_{next_id}"

        while name in names:
            next_id += 1
            name = f"_nt_load_{next_id}"

        next_id += 1
        load = group.uses[0]
        start = (group.statement.lineno, group.statement.col_offset)
        indent = " " * start[1]
        edits.append((start, start, f"{name} = {ast.unparse(load)}\n{indent}"))
        edits.extend(_edit(use, name) for use in group.uses)

    return _apply_edits(body, edits)


def fuse_dot_accumulators(body: str) -> str:
    """Fold a sole FP32 accumulator add into the preceding block dot."""
    tree = ast.parse(body)
    edits = []

    def fp32_dtype(node):
        if isinstance(node, ast.Attribute) and node.attr == "float32":
            return isinstance(node.value, ast.Name) and node.value.id == "tl"

        return (
            isinstance(node, ast.Attribute)
            and node.attr == "dtype"
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_nt_cast_like"
            and len(node.value.args) == 2
            and fp32_value(node.value.args[1])
        )

    def fp32_value(node):
        if not isinstance(node, ast.Call):
            return False

        intrinsic = _tl_intrinsic(node.func)

        if intrinsic == "broadcast_to" and node.args:
            return fp32_value(node.args[0])

        if intrinsic == "cast" and len(node.args) == 2:
            return fp32_dtype(node.args[1])

        if intrinsic == "full" and len(node.args) == 3:
            return fp32_dtype(node.args[2])

        return (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "to"
            and len(node.args) == 1
            and fp32_dtype(node.args[0])
        )

    def visit(statements):
        initialized = {}

        for statement in statements:
            if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
                target = statement.targets[0]

                if isinstance(target, ast.Name):
                    initialized[target.id] = fp32_value(statement.value)

            if not isinstance(statement, ast.For):
                if isinstance(statement, (ast.If, ast.While)):
                    for node in ast.walk(statement):
                        if isinstance(node, ast.Name) and isinstance(
                            node.ctx, ast.Store
                        ):
                            initialized.pop(node.id, None)

                    visit(statement.body)
                    visit(statement.orelse)

                continue

            for position, (first, second) in enumerate(
                zip(statement.body, statement.body[1:])
            ):
                if not (
                    isinstance(first, ast.Assign)
                    and isinstance(second, ast.Assign)
                    and len(first.targets) == len(second.targets) == 1
                    and isinstance(first.targets[0], ast.Name)
                    and isinstance(first.value, ast.Call)
                    and _tl_intrinsic(first.value.func) == "dot"
                    and len(first.value.args) == 2
                    and all(
                        kw.arg == "input_precision"
                        and isinstance(kw.value, ast.Constant)
                        for kw in first.value.keywords
                    )
                    and isinstance(second.value, ast.BinOp)
                    and isinstance(second.value.op, ast.Add)
                ):
                    continue

                dot_name = first.targets[0].id
                pair = (second.value.left, second.value.right)
                accumulator = next(
                    (
                        value.id
                        for value, dot in (pair, pair[::-1])
                        if isinstance(value, ast.Name)
                        and isinstance(dot, ast.Name)
                        and dot.id == dot_name
                        and initialized.get(value.id, False)
                    ),
                    None,
                )

                if (
                    accumulator is None
                    or sum(
                        isinstance(node, ast.Name)
                        and isinstance(node.ctx, ast.Load)
                        and node.id == dot_name
                        for item in statement.body
                        for node in ast.walk(item)
                    )
                    != 1
                ):
                    continue

                # A loop-carried accumulator may be narrowed or replaced before
                # the dot on this or a later iteration. Only its matched update
                # may write it in this loop.
                writes = [
                    (index, node)
                    for index, item in enumerate(statement.body)
                    for node in ast.walk(item)
                    if isinstance(node, ast.Name)
                    and isinstance(node.ctx, ast.Store)
                    and node.id == accumulator
                ]
                allowed = {position + 1}

                if len(writes) == 1 and writes[0][0] > position + 1:
                    update_index = writes[0][0]
                    update = statement.body[update_index]
                    fp32_names = {second.targets[0].id}

                    for item in statement.body[position + 2 : update_index]:
                        if (
                            isinstance(item, ast.Assign)
                            and len(item.targets) == 1
                            and isinstance(item.targets[0], ast.Name)
                        ):
                            target_id = item.targets[0].id

                            if (
                                isinstance(item.value, ast.Name)
                                and item.value.id in fp32_names
                            ) or fp32_value(item.value):
                                fp32_names.add(target_id)
                            else:
                                fp32_names.discard(target_id)
                        else:
                            for node in ast.walk(item):
                                if isinstance(node, ast.Name) and isinstance(
                                    node.ctx, ast.Store
                                ):
                                    fp32_names.discard(node.id)

                    if (
                        update_index == len(statement.body) - 1
                        and isinstance(update, ast.Assign)
                        and len(update.targets) == 1
                        and isinstance(update.targets[0], ast.Name)
                        and update.targets[0].id == accumulator
                        and isinstance(update.value, ast.Name)
                        and update.value.id in fp32_names
                    ):
                        allowed.add(update_index)

                if any(index not in allowed for index, _ in writes):
                    continue

                if any(
                    isinstance(node, ast.Attribute) and node.attr in {"int8", "uint8"}
                    for arg in first.value.args
                    for node in ast.walk(arg)
                ):
                    continue

                fused = ast.Call(
                    func=first.value.func,
                    args=[*first.value.args, ast.Name(id=accumulator, ctx=ast.Load())],
                    keywords=first.value.keywords,
                )
                edits.append(_edit(first.value, ast.unparse(fused)))
                edits.append(_edit(second.value, dot_name))

            visit(statement.body)

            for node in ast.walk(statement):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                    initialized.pop(node.id, None)

    visit(tree.body)

    return _apply_edits(body, edits)


def _edit(node, replacement):
    return (
        (node.lineno, node.col_offset),
        (node.end_lineno, node.end_col_offset),
        replacement,
    )


def _apply_edits(source, edits):
    if not edits:
        return source

    data = source.encode()
    starts = tuple(accumulate(map(len, data.splitlines(keepends=True)), initial=0))
    pieces = []
    cursor = 0

    for (line, column), (end_line, end_column), replacement in sorted(edits):
        start = starts[line - 1] + column
        pieces.extend((data[cursor:start], replacement.encode()))
        cursor = starts[end_line - 1] + end_column

    return b"".join((*pieces, data[cursor:])).decode()


def _same(left, right):
    return ast.dump(left) == ast.dump(right)


def _integer(node, value):
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value == value
    )


def _binary(node, operator):
    return isinstance(node, ast.BinOp) and isinstance(node.op, operator)


def _tl_intrinsic(node):
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "tl"
    ):
        return node.attr
    return None


def _shape_atoms(node, scalar_names=frozenset()):
    """Identify vector operands whose broadcast axes an expression must retain."""
    atoms = set()

    def collect(part):
        if (
            isinstance(part, ast.Subscript)
            and _arange_stop(part, scalar_names) is not None
        ):
            atoms.add(ast.dump(part))
        elif isinstance(part, ast.Call) and _tl_intrinsic(part.func) == "arange":
            atoms.add(ast.dump(part))
        elif isinstance(part, ast.Name) and part.id not in scalar_names | {"tl"}:
            atoms.add(ast.dump(part))
        elif isinstance(part, ast.Call):
            for arg in part.args:
                collect(arg)

            for keyword in part.keywords:
                collect(keyword.value)
        else:
            for child in ast.iter_child_nodes(part):
                collect(child)

    collect(node)

    return atoms


def _arange_stop(node, positive_tiles=frozenset()):
    """Return a proven positive stop of a simple zero-based arange."""
    while isinstance(node, ast.Subscript):
        if not _pure_axis_slice(node.slice):
            return None

        node = node.value

    if (
        isinstance(node, ast.Call)
        and _tl_intrinsic(node.func) == "arange"
        and not node.keywords
        and len(node.args) == 2
        and _integer(node.args[0], 0)
    ):
        stop = node.args[1]

        if (
            isinstance(stop, ast.Constant)
            and type(stop.value) is int
            and stop.value > 0
        ) or (isinstance(stop, ast.Name) and stop.id in positive_tiles):
            return stop
    return None


def _pure_axis_slice(node):
    if isinstance(node, ast.Tuple):
        return all(_pure_axis_slice(part) for part in node.elts)
    return (isinstance(node, ast.Constant) and node.value is None) or (
        isinstance(node, ast.Slice)
        and node.lower is None
        and node.upper is None
        and node.step is None
    )


class _IndexSimplifier(ast.NodeTransformer):
    def __init__(
        self,
        index_names,
        positive_tiles,
        *,
        rewrite_2d_coordinates=True,
        scalar_index_names=frozenset(),
        positive_sizes=frozenset(),
    ):
        self.index_names = index_names
        self.positive_tiles = positive_tiles
        self.scalar_index_names = frozenset(scalar_index_names)
        self.positive_sizes = frozenset(positive_sizes)
        self.rewrite_2d_coordinates = rewrite_2d_coordinates
        self.loop_indices = set()
        self.scalar_temporaries = set()
        self.edits = []

    def visit_For(self, node):
        if (
            isinstance(node.target, ast.Name)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and node.iter.func.id == "range"
        ):
            name = node.target.id
            already_bound = name in self.loop_indices
            self.loop_indices.add(name)
            self.generic_visit(node)

            if not already_bound:
                self.loop_indices.remove(name)

            return node

        return self.generic_visit(node)

    def _shape_atoms(self, node):
        return _shape_atoms(node, self.positive_tiles | self.scalar_index_names)

    def _is_scalar_index(self, node):
        if isinstance(node, ast.Constant):
            return type(node.value) is int

        if isinstance(node, ast.Name):
            return (
                node.id
                in self.positive_tiles
                | self.scalar_index_names
                | self.loop_indices
                | self.scalar_temporaries
            )

        if isinstance(node, ast.Call):
            return (
                _tl_intrinsic(node.func) in {"program_id", "num_programs"}
                and not node.keywords
                and all(self._is_scalar_index(arg) for arg in node.args)
            )

        if isinstance(node, ast.UnaryOp):
            return isinstance(node.op, (ast.UAdd, ast.USub)) and self._is_scalar_index(
                node.operand
            )

        if isinstance(node, ast.BinOp):
            return (
                isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod))
                and self._is_scalar_index(node.left)
                and self._is_scalar_index(node.right)
            )
        return False

    def _tile_coordinate(self, node):
        if not self.rewrite_2d_coordinates:
            return None

        if not (
            _binary(node, (ast.FloorDiv, ast.Mod)) and self._positive_tile(node.right)
        ):
            return None

        divisor = node.right

        numerator = node.left

        if not _binary(numerator, ast.Add):
            return None

        for product, lane in (
            (numerator.left, numerator.right),
            (numerator.right, numerator.left),
        ):
            if not _binary(product, ast.Mult):
                continue

            for factor, tile in (
                (product.left, product.right),
                (product.right, product.left),
            ):
                if _same(tile, divisor) and (
                    (_integer(lane, 0) and self._index(factor))
                    or (
                        self._nonnegative_index(factor)
                        and self._lane_within_tile(lane, divisor)
                    )
                ):
                    return factor if isinstance(node.op, ast.FloorDiv) else lane
        return None

    def _lane_within_tile(self, lane, divisor):
        stop = _arange_stop(lane, self.positive_tiles)

        return stop is not None and (
            (
                isinstance(stop, ast.Constant)
                and isinstance(divisor, ast.Constant)
                and stop.value <= divisor.value
            )
            or (isinstance(stop, ast.Name) and _same(stop, divisor))
        )

    def _rewrite_coordinates(self, node):
        """Rewrite coordinates only when the enclosing expression keeps every axis."""
        if not self.rewrite_2d_coordinates:
            return node

        required = self._shape_atoms(node)

        class Rewriter(ast.NodeTransformer):
            def visit_Call(self, call):
                return call

            def visit_BinOp(self, part):
                replacement = self_outer._tile_coordinate(part)

                if replacement is not None:
                    return replacement
                return self.generic_visit(part)

        self_outer = self
        candidate = Rewriter().visit(
            ast.fix_missing_locations(ast.parse(ast.unparse(node), mode="eval").body)
        )

        if self._shape_atoms(candidate) == required and not _same(candidate, node):
            return candidate
        return node

    def _nonnegative_index(self, node):
        if isinstance(node, ast.Name):
            return node.id in self.index_names | self.loop_indices

        if isinstance(node, ast.Constant):
            return type(node.value) is int and node.value >= 0

        if isinstance(node, ast.BinOp):
            return isinstance(node.op, (ast.Add, ast.Mult, ast.FloorDiv, ast.Mod)) and (
                self._nonnegative_index(node.left)
                and self._nonnegative_index(node.right)
            )

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._nonnegative_index(node.operand)

        if isinstance(node, ast.Subscript):
            return self._nonnegative_index(node.value) and all(
                isinstance(part, (ast.Constant, ast.Slice, ast.Tuple))
                for part in ast.walk(node.slice)
                if isinstance(part, ast.expr) or isinstance(part, ast.Slice)
            )
        return (
            isinstance(node, ast.Call)
            and _tl_intrinsic(node.func) in {"arange", "program_id", "cdiv"}
            and not node.keywords
            and all(self._nonnegative_index(arg) for arg in node.args)
        )

    def _index(self, node):
        if isinstance(node, ast.Name):
            return node.id in self.index_names | self.loop_indices

        if isinstance(node, ast.Constant):
            return type(node.value) is int

        if isinstance(node, ast.BinOp):
            return isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
            ) and (self._index(node.left) and self._index(node.right))

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return self._index(node.operand)

        if isinstance(node, ast.Subscript):
            return self._index(node.value) and all(
                isinstance(part, (ast.Constant, ast.Slice, ast.Tuple))
                for part in ast.walk(node.slice)
                if isinstance(part, ast.expr) or isinstance(part, ast.Slice)
            )
        return (
            isinstance(node, ast.Call)
            and _tl_intrinsic(node.func) in {"arange", "program_id", "cdiv"}
            and not node.keywords
            and all(self._index(arg) for arg in node.args)
        )

    def _positive_divisor(self, node):
        if self._positive_tile(node):
            return True
        return isinstance(node, ast.Name) and node.id in self.positive_sizes

    def _positive_tile(self, node):
        """Require a positive scalar divisor that cannot widen an integer index."""
        if isinstance(node, ast.Name):
            return node.id in self.positive_tiles
        return (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and 0 < node.value < 2**31
        )

    def _roundtrip(self, node):
        for product, mod in ((node.left, node.right), (node.right, node.left)):
            if not (_binary(product, ast.Mult) and _binary(mod, ast.Mod)):
                continue

            if not (self._positive_tile(mod.right) and self._index(mod.left)):
                continue

            for div, factor in (
                (product.left, product.right),
                (product.right, product.left),
            ):
                if (
                    _binary(div, ast.FloorDiv)
                    and _same(div.left, mod.left)
                    and (_same(div.right, mod.right) and _same(factor, mod.right))
                ):
                    return mod.left
        return None

    def _nonnegative_guard(self, node):
        return (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.GtE)
            and _integer(node.comparators[0], 0)
            and self._index(node.left)
        )

    def _implied_bound(self, node, nonnegative):
        """Use a same-shape nonnegative guard to prove tile-local bounds."""
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            return False

        coordinate = node.left

        if not (
            _binary(coordinate, (ast.Mod, ast.FloorDiv))
            and self._positive_tile(coordinate.right)
            and ast.dump(coordinate.left) in nonnegative
        ):
            return False
        return self._nonnegative_guard(node) or (
            isinstance(coordinate.op, ast.Mod)
            and isinstance(node.ops[0], ast.Lt)
            and _same(node.comparators[0], coordinate.right)
        )

    def _tile_upper_bound(self, clause, clauses, nonnegative):
        if not isinstance(clause, ast.Compare) or len(clause.ops) != 1:
            return False

        if not isinstance(clause.ops[0], ast.Lt):
            return False

        coordinate = clause.left
        upper = clause.comparators[0]

        if not (
            _binary(coordinate, ast.FloorDiv)
            and self._positive_tile(coordinate.right)
            and ast.dump(coordinate.left) in nonnegative
            and _binary(upper, ast.Add)
            and _integer(upper.right, 1)
            and _binary(upper.left, ast.FloorDiv)
            and _same(upper.left.right, coordinate.right)
            and _binary(upper.left.left, ast.Sub)
            and _integer(upper.left.left.right, 1)
        ):
            return False

        size = upper.left.left.left

        return any(
            isinstance(guard, ast.Compare)
            and len(guard.ops) == 1
            and isinstance(guard.ops[0], ast.Lt)
            and _same(guard.left, coordinate.left)
            and _same(guard.comparators[0], size)
            for guard in clauses
        )

    def _linear(self, node):
        """Cancel scalar tile names and constants, retaining every vector term."""
        if not isinstance(node.op, (ast.Add, ast.Sub)) or not self._index(node):
            return node

        terms = []

        def collect(part, sign):
            if _binary(part, ast.Add):
                collect(part.left, sign)
                collect(part.right, sign)
            elif _binary(part, ast.Sub):
                collect(part.left, sign)
                collect(part.right, -sign)
            else:
                terms.append((sign, part))

        collect(node, 1)
        constant = sum(
            sign * part.value
            for sign, part in terms
            if isinstance(part, ast.Constant) and type(part.value) is int
        )
        scalar_counts = {}
        cancellable = self.positive_tiles | self.scalar_index_names

        for sign, part in terms:
            if isinstance(part, ast.Name) and part.id in cancellable:
                scalar_counts[part.id] = scalar_counts.get(part.id, 0) + sign

        kept = []

        for sign, part in terms:
            if isinstance(part, ast.Constant) and type(part.value) is int:
                continue

            if isinstance(part, ast.Name) and part.id in scalar_counts:
                count = scalar_counts[part.id]

                if count == 0 or count * sign < 0:
                    continue

                scalar_counts[part.id] -= sign

            kept.append((sign, part))

        if constant:
            kept.append((1 if constant > 0 else -1, ast.Constant(abs(constant))))

        if not kept:
            # A vector expression can never be replaced with a scalar zero.
            return (
                node
                if any(not isinstance(part, ast.Constant) for _, part in terms)
                else ast.Constant(0)
            )

        sign, first = kept[0]
        result = first if sign > 0 else ast.UnaryOp(op=ast.USub(), operand=first)

        for sign, part in kept[1:]:
            result = ast.BinOp(
                left=result, op=ast.Add() if sign > 0 else ast.Sub(), right=part
            )
        return result if ast.dump(result) != ast.dump(node) else node

    def _mask(self, node):
        if _same(node.left, node.right) and _pure_expression(
            node.left, allow_load=False
        ):
            return node.left

        clauses = tuple(_conjuncts(node))

        if not all(
            (
                isinstance(clause, ast.Compare)
                or isinstance(clause, ast.Name)
                and clause.id == "mask"
            )
            and _pure_expression(clause, allow_load=False)
            for clause in clauses
        ):
            return node

        nonnegative = {
            ast.dump(clause.left)
            for clause in clauses
            if self._nonnegative_guard(clause)
        }
        required_atoms = self._shape_atoms(node)
        kept = list(clauses)
        seen = set()

        for clause in clauses:
            key = ast.dump(clause)
            removable = key in seen or (
                self._implied_bound(clause, nonnegative)
                or self._tile_upper_bound(clause, clauses, nonnegative)
                or self._true_bound(clause)
            )
            seen.add(key)

            if removable:
                remaining = kept.copy()
                remaining.remove(clause)

                if (
                    remaining
                    and set().union(*(self._shape_atoms(part) for part in remaining))
                    >= required_atoms
                ):
                    kept = remaining

        if len(kept) == len(clauses):
            return node

        result, *rest = kept

        for clause in rest:
            result = ast.BinOp(left=result, op=ast.BitAnd(), right=clause)
        return result

    def _true_bound(self, clause):
        if not isinstance(clause, ast.Compare) or len(clause.ops) != 1:
            return False

        left, right = clause.left, clause.comparators[0]
        op = clause.ops[0]

        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            if type(left.value) is int and type(right.value) is int:
                operations = {
                    ast.Lt: operators.lt,
                    ast.LtE: operators.le,
                    ast.Gt: operators.gt,
                    ast.GtE: operators.ge,
                    ast.Eq: operators.eq,
                }
                operation = operations.get(type(op))

                return operation is not None and operation(left.value, right.value)

        if isinstance(op, ast.GtE) and _integer(right, 0):
            return (
                isinstance(left, ast.Call)
                and _tl_intrinsic(left.func) == "program_id"
                and not left.keywords
            ) or _arange_stop(left, self.positive_tiles) is not None

        bound = _arange_stop(left, self.positive_tiles)

        return (
            bound is not None
            and isinstance(op, ast.Lt)
            and (
                isinstance(bound, ast.Constant)
                and isinstance(right, ast.Constant)
                and type(right.value) is int
                and right.value >= bound.value
                or isinstance(bound, ast.Name)
                and _same(bound, right)
            )
        )

    def visit_BinOp(self, node):
        first_edit = len(self.edits)
        replacement = (
            self._rewrite_coordinates(node)
            if isinstance(node.op, (ast.Add, ast.BitAnd))
            else None
        )

        if replacement is node:
            replacement = (
                self._roundtrip(node) if isinstance(node.op, ast.Add) else None
            )

        if replacement is not None:
            replacement = self.visit(replacement)
        else:
            self.generic_visit(node)
            replacement = (
                self._roundtrip(node) if isinstance(node.op, ast.Add) else None
            )
            replacement = replacement or self._simplify(node)

        if replacement is node and isinstance(node.op, (ast.Add, ast.BitAnd)):
            replacement = self._rewrite_coordinates(node)

        if replacement is not node:
            self.edits[first_edit:] = [_edit(node, f"({ast.unparse(replacement)})")]
        return replacement

    def _simplify(self, node):
        if isinstance(node.op, ast.BitAnd):
            return self._mask(node)

        if isinstance(node.op, (ast.Add, ast.Sub)):
            linear = self._linear(node)

            if linear is not node:
                return linear

        if (
            isinstance(node.left, ast.Constant)
            and type(node.left.value) is int
            and isinstance(node.right, ast.Constant)
            and type(node.right.value) is int
        ):
            operations = {
                ast.Add: operators.add,
                ast.Sub: operators.sub,
                ast.Mult: operators.mul,
                ast.FloorDiv: operators.floordiv,
                ast.Mod: operators.mod,
            }
            operation = operations.get(type(node.op))

            if operation is not None and (
                not isinstance(node.op, (ast.FloorDiv, ast.Mod)) or node.right.value
            ):
                value = operation(node.left.value, node.right.value)

                if abs(value) < 2**62:
                    return ast.Constant(value)

        coordinate = self._tile_coordinate(node)

        if coordinate is not None and self._shape_atoms(
            coordinate
        ) == self._shape_atoms(node):
            return coordinate

        if _binary(node, (ast.FloorDiv, ast.Mod)) and self._positive_tile(node.right):
            stop = _arange_stop(node.left, self.positive_tiles)

            if stop is not None and (
                _same(stop, node.right)
                or (
                    isinstance(stop, ast.Constant)
                    and isinstance(node.right, ast.Constant)
                    and stop.value <= node.right.value
                )
            ):
                if isinstance(node.op, ast.Mod):
                    return node.left

                # Keep the full lane shape even if the quotient is always zero.
                return ast.BinOp(left=node.left, op=ast.Mult(), right=ast.Constant(0))

        for operator, identity in ((ast.Add, 0), (ast.Mult, 1), (ast.FloorDiv, 1)):
            if isinstance(node.op, operator):
                if _integer(node.right, identity) and self._index(node.left):
                    return node.left

                if (
                    operator is not ast.FloorDiv
                    and _integer(node.left, identity)
                    and self._index(node.right)
                ):
                    return node.right

        if (
            _binary(node, ast.Mod)
            and _integer(node.right, 1)
            and self._index(node.left)
        ):
            return (
                ast.Constant(0)
                if self._is_scalar_index(node.left)
                else ast.BinOp(left=node.left, op=ast.Mult(), right=ast.Constant(0))
            )

        if isinstance(node.op, ast.Mult):
            if _integer(node.left, 0) and self._is_scalar_index(node.right):
                return ast.Constant(0)

            if _integer(node.right, 0) and self._is_scalar_index(node.left):
                return ast.Constant(0)

        if (
            _binary(node, ast.FloorDiv)
            and self._positive_divisor(node.right)
            and _binary(node.left, ast.Sub)
            and _integer(node.left.right, 1)
            and _same(node.left.left, node.right)
        ):
            return ast.Constant(0)

        if (
            _binary(node, (ast.FloorDiv, ast.Mod))
            and _binary(node.left, ast.Mod)
            and _same(node.left.right, node.right)
            and self._positive_divisor(node.right)
            and self._nonnegative_index(node.left.left)
        ):
            if isinstance(node.op, ast.Mod):
                return node.left
            return (
                ast.Constant(0)
                if self._is_scalar_index(node.left.left)
                else ast.BinOp(
                    left=node.left.left, op=ast.Mult(), right=ast.Constant(0)
                )
            )

        if (
            _binary(node, (ast.FloorDiv, ast.Mod))
            and _integer(node.left, 0)
            and self._positive_divisor(node.right)
        ):
            return ast.Constant(0)
        return node

    def visit_UnaryOp(self, node):
        first_edit = len(self.edits)
        self.generic_visit(node)

        if (
            isinstance(node.op, (ast.UAdd, ast.USub))
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is int
        ):
            value = (
                node.operand.value
                if isinstance(node.op, ast.UAdd)
                else -node.operand.value
            )

            if abs(value) < 2**62:
                self.edits[first_edit:] = [_edit(node, str(value))]

                return ast.Constant(value)
        return node


def _conjuncts(node):
    if _binary(node, ast.BitAnd):
        yield from _conjuncts(node.left)
        yield from _conjuncts(node.right)
    else:
        yield node


def _integer_cse(body, classifier, reserved_names):
    """Share pure integer arithmetic without moving it across writes or branches."""
    tree = ast.parse(body)
    scalar_temporaries = set()
    groups = []

    def scan(statements):
        active = {}

        for statement in statements:
            if isinstance(statement, (ast.If, ast.For, ast.While)):
                active.clear()
                scan(statement.body)
                scan(statement.orelse)
                continue

            if (
                not isinstance(statement, ast.Assign)
                or not all(isinstance(target, ast.Name) for target in statement.targets)
                or not _pure_expression(statement.value, allow_load=True)
            ):
                active.clear()
                continue

            for node in ast.walk(statement.value):
                kind = None

                if (
                    _binary(node, (ast.FloorDiv, ast.Mod))
                    and classifier._index(node.left)
                    and classifier._positive_tile(node.right)
                ):
                    kind = "mod" if isinstance(node.op, ast.Mod) else "div"
                    key = ("div", ast.dump(node.left), ast.dump(node.right))
                    expression = node
                elif (
                    _binary(node, ast.Add)
                    and _integer(node.right, 1)
                    and _binary(node.left, ast.FloorDiv)
                    and _binary(node.left.left, ast.Sub)
                    and _integer(node.left.left.right, 1)
                    and classifier._index(node.left.left.left)
                    and classifier._positive_tile(node.left.right)
                ):
                    kind = "tile"
                    key = ("tile", ast.dump(node))
                    expression = node
                else:
                    continue

                if key not in active:
                    dependencies = frozenset(
                        part.id
                        for part in ast.walk(expression)
                        if isinstance(part, ast.Name)
                    )
                    group = _IntegerGroup(statement, expression, dependencies)
                    active[key] = group
                    groups.append(group)

                active[key].uses.append((node, kind))

            writes = {target.id for target in statement.targets}
            active = {
                key: group
                for key, group in active.items()
                if group.dependencies.isdisjoint(writes)
            }

    scan(tree.body)
    names = set(reserved_names) | {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
    }
    edits = []
    occupied = []
    next_id = 0

    # Larger tile-count expressions take precedence over their nested division.
    for group in sorted(groups, key=lambda item: -len(ast.unparse(item.expression))):
        divisions = [node for node, kind in group.uses if kind == "div"]

        if not (len(group.uses) > 1 and (divisions or group.uses[0][1] == "tile")):
            continue

        uses = [
            (node, kind)
            for node, kind in group.uses
            if not any(_inside(node, used) or _inside(used, node) for used in occupied)
        ]

        if len(uses) < 2:
            continue

        name = f"_nt_div_{next_id}"

        while name in names:
            next_id += 1
            name = f"_nt_div_{next_id}"

        names.add(name)
        next_id += 1
        first = min(uses, key=lambda item: (item[0].lineno, item[0].col_offset))[0]
        statement = next(
            statement
            for statement in ast.walk(tree)
            if isinstance(statement, ast.Assign)
            and statement.lineno == first.lineno
            and statement.col_offset <= first.col_offset
        )
        position = (statement.lineno, statement.col_offset)
        indent = " " * statement.col_offset
        expression = group.expression

        if group.uses[0][1] != "tile":
            expression = ast.BinOp(
                left=expression.left, op=ast.FloorDiv(), right=expression.right
            )

        # A shared division may be vector-valued. Only our own proven scalar
        # temporaries can safely lose broadcast axes during simplification.
        if classifier._is_scalar_index(expression):
            scalar_temporaries.add(name)

        edits.append(
            (position, position, f"{name} = {ast.unparse(expression)}\n{indent}")
        )

        for node, kind in uses:
            replacement = name

            if kind == "mod":
                replacement = f"(({ast.unparse(node.left)}) - ({name}) * ({ast.unparse(node.right)}))"

            edits.append(_edit(node, replacement))
            occupied.append(node)

    return _apply_edits(body, edits), scalar_temporaries


def _inside(inner, outer):
    return (outer.lineno, outer.col_offset) <= (inner.lineno, inner.col_offset) and (
        inner.end_lineno,
        inner.end_col_offset,
    ) <= (outer.end_lineno, outer.end_col_offset)


@dataclass
class _IntegerGroup:
    statement: ast.stmt
    expression: ast.expr
    dependencies: frozenset[str]
    uses: list[tuple[ast.expr, str]] = field(default_factory=list)


_PURE_INTRINSICS = frozenset(
    {
        "abs",
        "arange",
        "cast",
        "cdiv",
        "full",
        "exp",
        "exp2",
        "log",
        "log2",
        "sqrt",
        "rsqrt",
        "sigmoid",
        "sin",
        "cos",
        "erf",
        "floor",
        "ceil",
        "sum",
        "max",
        "min",
        "dot",
        "maximum",
        "minimum",
        "num_programs",
        "program_id",
        "where",
    }
)

_PURE_HELPERS = frozenset(
    {"_nt_exp_input", "_nt_cast_like", "_nt_reduction_identity", "_nt_reduce_min"}
)
_PURE_MATH = frozenset(
    {
        "abs",
        "acos",
        "asin",
        "atan",
        "atan2",
        "ceil",
        "cos",
        "cosh",
        "erf",
        "exp",
        "exp2",
        "expm1",
        "floor",
        "fma",
        "log",
        "log2",
        "log1p",
        "pow",
        "round",
        "rsqrt",
        "sin",
        "sinh",
        "sqrt",
        "tanh",
    }
)


def _pure_call(node):
    if isinstance(node, ast.Name):
        return node.id in _PURE_HELPERS

    if isinstance(node, ast.Attribute) and node.attr == "to":
        return True

    if _tl_intrinsic(node) in _PURE_INTRINSICS:
        return True

    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
        parent = node.value

        if isinstance(parent.value, ast.Name):
            if parent.value.id == "tl" and parent.attr == "math":
                return node.attr in _PURE_MATH
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "libdevice"
        and node.attr in _PURE_MATH
    )


def _is_plain_load(node):
    # The surrounding purity walk checks every address and mask, including
    # nested loads. Any volatile load or unsupported call makes it a barrier.
    return len(node.args) == 1 and all(
        keyword.arg in {"mask", "other"} for keyword in node.keywords
    )


def _pure_expression(expression, *, allow_load):
    for node in ast.walk(expression):
        if isinstance(node, ast.Call):
            intrinsic = _tl_intrinsic(node.func)
            constant_conversion = (
                isinstance(node.func, ast.Name)
                and node.func.id in {"float", "int"}
                and not node.keywords
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and type(node.args[0].value) in {str, int, float}
            )

            if (
                not constant_conversion
                and not _pure_call(node.func)
                and not (intrinsic == "load" and allow_load and _is_plain_load(node))
            ):
                return False
        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                return False
        elif isinstance(node, ast.expr) and not isinstance(
            node,
            (
                ast.Attribute,
                ast.BinOp,
                ast.Constant,
                ast.Name,
                ast.Slice,
                ast.Subscript,
                ast.Tuple,
                ast.UnaryOp,
            ),
        ):
            return False

    return True


@dataclass
class _LoadGroup:
    statement: ast.stmt
    dependencies: frozenset[str]
    uses: list[ast.Call] = field(default_factory=list)


def _plain_store(statement):
    """Accept only an isolated store with side-effect-free arguments."""
    if not isinstance(statement, ast.Expr):
        return False

    call = statement.value

    return (
        isinstance(call, ast.Call)
        and _tl_intrinsic(call.func) == "store"
        and len(call.args) == 2
        and all(keyword.arg == "mask" for keyword in call.keywords)
        and all(_pure_expression(arg, allow_load=True) for arg in call.args)
        and all(
            _pure_expression(keyword.value, allow_load=True)
            for keyword in call.keywords
        )
    )


def _collect_loads(statements, groups):
    """Start fresh at every effect or control-flow boundary, irrespective of aliasing."""
    available = {}

    for statement in statements:
        if isinstance(statement, (ast.If, ast.For, ast.While)):
            available.clear()
            _collect_loads(statement.body, groups)
            _collect_loads(statement.orelse, groups)
            continue

        # A scatter may read its index in both the address and the bounds.
        # Share reads inside that store only. Even a plain store is a barrier.
        store = _plain_store(statement)

        if store:
            available.clear()
        elif (
            not isinstance(statement, ast.Assign)
            or not all(isinstance(target, ast.Name) for target in statement.targets)
            or not _pure_expression(statement.value, allow_load=True)
        ):
            available.clear()
            continue

        for node in ast.walk(statement.value):
            if not isinstance(node, ast.Call) or _tl_intrinsic(node.func) != "load":
                continue

            # Extract leaf loads first. Editing an enclosing gather in the
            # same pass would overlap and invalidate the source positions.
            if any(
                part is not node
                and isinstance(part, ast.Call)
                and _tl_intrinsic(part.func) == "load"
                for part in ast.walk(node)
            ):
                continue

            key = ast.dump(node)

            if key not in available:
                dependencies = frozenset(
                    part.id for part in ast.walk(node) if isinstance(part, ast.Name)
                )
                available[key] = _LoadGroup(statement, dependencies)
                groups.append(available[key])

            available[key].uses.append(node)

        if store:
            available.clear()
            continue

        writes = {target.id for target in statement.targets}
        available = {
            key: group
            for key, group in available.items()
            if group.dependencies.isdisjoint(writes)
        }


def canonicalize_masks_and_broadcast_loads(
    body: str,
    *,
    nonnegative_names,
    positive_tiles,
    outer_grid_bounds=(),
    positive_sizes=frozenset(),
    mask_bounds=(),
) -> str:
    """Drop proven-redundant mask clauses and hoist 1-D broadcast loads."""
    tree = ast.parse(body)
    edits = []
    nonneg_base = set(nonnegative_names) | set(positive_tiles) | set(positive_sizes)
    assigned_anywhere = {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    }
    pos_tiles = frozenset(positive_tiles) - assigned_anywhere
    pos_sizes_set = frozenset(positive_sizes) - assigned_anywhere
    parsed_mask_bounds = tuple(
        (
            ast.parse(lhs, mode="eval").body,
            ast.parse(rhs, mode="eval").body,
        )
        for lhs, rhs in mask_bounds
    )
    outer_bounds = tuple(
        ast.parse(expr, mode="eval").body for expr in outer_grid_bounds
    )

    def _broadcast_axes(node):
        axes = set()

        for part in ast.walk(node):
            if isinstance(part, ast.Subscript) and isinstance(part.slice, ast.Tuple):
                if len(part.slice.elts) != 2:
                    return None

                first, second = part.slice.elts

                if (
                    isinstance(first, ast.Slice)
                    and isinstance(second, ast.Constant)
                    and second.value is None
                ):
                    axes.add(0)
                elif (
                    isinstance(second, ast.Slice)
                    and isinstance(first, ast.Constant)
                    and first.value is None
                ):
                    axes.add(1)
                elif any(
                    isinstance(item, ast.Slice)
                    or isinstance(item, ast.Constant)
                    and item.value is None
                    for item in part.slice.elts
                ):
                    return None
        return frozenset(axes)

    def _is_positive_tile(node):
        if isinstance(node, ast.Name):
            return node.id in pos_tiles
        return (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and 0 < node.value < 2**31
        )

    def _cdiv_pair(node, cdiv_defs):
        if isinstance(node, ast.Name) and node.id in cdiv_defs:
            return cdiv_defs[node.id]

        if (
            isinstance(node, ast.Call)
            and _tl_intrinsic(node.func) == "cdiv"
            and len(node.args) == 2
            and _is_positive_tile(node.args[1])
        ):
            return node.args[0], node.args[1]

        if (
            _binary(node, ast.Add)
            and _integer(node.right, 1)
            and _binary(node.left, ast.FloorDiv)
            and _is_positive_tile(node.left.right)
        ):
            tile = node.left.right
            numerator = node.left.left

            if _binary(numerator, ast.Sub) and _integer(numerator.right, 1):
                inner = numerator.left

                if (
                    _binary(inner, ast.Add)
                    and _same(inner.right, tile)
                    and _binary(inner.left, ast.Sub)
                    and _integer(inner.left.right, 1)
                    and _binary(inner.left.left, ast.Sub)
                    and _binary(inner.left.left.right, ast.Sub)
                    and _same(inner.left.left.right.left, tile)
                    and _integer(inner.left.left.right.right, 1)
                ):
                    return inner.left.left.left, tile
                return inner, tile
        return None

    def _is_nonneg(node, extra_nonneg, cdiv_defs=None):
        if (pair := _cdiv_pair(node, cdiv_defs or {})) is not None:
            return _is_nonneg(pair[0], extra_nonneg, cdiv_defs)

        if isinstance(node, ast.Constant):
            return type(node.value) is int and node.value >= 0

        if isinstance(node, ast.Name):
            return node.id in extra_nonneg

        if isinstance(node, ast.BinOp):
            return (
                isinstance(node.op, (ast.Add, ast.Mult, ast.FloorDiv, ast.Mod))
                and _is_nonneg(node.left, extra_nonneg, cdiv_defs)
                and _is_nonneg(node.right, extra_nonneg, cdiv_defs)
            )

        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _is_nonneg(node.operand, extra_nonneg, cdiv_defs)

        if isinstance(node, ast.Subscript):
            return _is_nonneg(node.value, extra_nonneg, cdiv_defs) and all(
                isinstance(part, (ast.Constant, ast.Slice, ast.Tuple))
                for part in ast.walk(node.slice)
                if isinstance(part, ast.expr) or isinstance(part, ast.Slice)
            )
        return (
            isinstance(node, ast.Call)
            and _tl_intrinsic(node.func) in {"arange", "program_id", "cdiv"}
            and not node.keywords
            and all(_is_nonneg(arg, extra_nonneg, cdiv_defs) for arg in node.args)
        )

    def _is_pos_divisor(node, cdiv_defs):
        if _is_positive_tile(node):
            return True

        if isinstance(node, ast.Name) and node.id in pos_sizes_set:
            return True
        return _cdiv_pair(node, cdiv_defs) is not None

    def _flatten_and(node):
        if _binary(node, ast.BitAnd):
            return _flatten_and(node.left) + _flatten_and(node.right)
        return [node]

    def _rebuild_and(items):
        if not items:
            return ast.Constant(value=True)

        result = items[0]

        for item in items[1:]:
            result = ast.BinOp(left=result, op=ast.BitAnd(), right=item)
        return result

    def _lane_within(lane, divisor):
        stop = _arange_stop(lane, pos_tiles)

        return stop is not None and (
            (
                isinstance(stop, ast.Constant)
                and isinstance(divisor, ast.Constant)
                and stop.value <= divisor.value
            )
            or (isinstance(stop, ast.Name) and _same(stop, divisor))
        )

    def _simplify_broadcast_mod(node, extra_nonneg, cdiv_defs):
        class ModRewriter(ast.NodeTransformer):
            def visit_BinOp(self, part):
                self.generic_visit(part)

                if not (
                    _binary(part, ast.Mod)
                    and _is_positive_tile(part.right)
                    and _binary(part.left, ast.Add)
                ):
                    return part

                divisor = part.right

                for product, lane in (
                    (part.left.left, part.left.right),
                    (part.left.right, part.left.left),
                ):
                    if not _binary(product, ast.Mult):
                        continue

                    for factor, tile in (
                        (product.left, product.right),
                        (product.right, product.left),
                    ):
                        if (
                            _same(tile, divisor)
                            and _is_nonneg(factor, extra_nonneg, cdiv_defs)
                            and _lane_within(lane, divisor)
                        ):
                            return lane
                return part

        return ModRewriter().visit(node)

    def _extract_tiled_bound(clause, extra_nonneg, cdiv_defs):
        """Match ``factor * tile + lane < size`` with nonnegative factor and lane."""
        if not (
            isinstance(clause, ast.Compare)
            and len(clause.ops) == 1
            and isinstance(clause.ops[0], ast.Lt)
            and _binary(clause.left, ast.Add)
        ):
            return None

        for product, lane in (
            (clause.left.left, clause.left.right),
            (clause.left.right, clause.left.left),
        ):
            if not _binary(product, ast.Mult):
                continue

            for factor, tile in (
                (product.left, product.right),
                (product.right, product.left),
            ):
                if (
                    _is_positive_tile(tile)
                    and _is_nonneg(factor, extra_nonneg, cdiv_defs)
                    and _lane_within(lane, tile)
                ):
                    return factor, tile, clause.comparators[0]
        return None

    def _is_zero_lt_one(clause):
        return (
            isinstance(clause, ast.Compare)
            and len(clause.ops) == 1
            and isinstance(clause.ops[0], ast.Lt)
            and _integer(clause.comparators[0], 1)
            and _binary(clause.left, ast.Mult)
            and (_integer(clause.left.left, 0) or _integer(clause.left.right, 0))
        )

    def _is_mod_lt_divisor(clause, extra_nonneg, cdiv_defs):
        return (
            isinstance(clause, ast.Compare)
            and len(clause.ops) == 1
            and isinstance(clause.ops[0], ast.Lt)
            and _binary(clause.left, ast.Mod)
            and _is_nonneg(clause.left.left, extra_nonneg, cdiv_defs)
            and _is_pos_divisor(clause.left.right, cdiv_defs)
            and _same(clause.left.right, clause.comparators[0])
        )

    def _is_positive_cdiv_guard(clause, extra_nonneg, cdiv_defs, sub1_defs, pos_sizes):
        """Match ``0 < ((x - x + x) // d + 1)`` where ``x >= 0`` for any positive size."""
        if not (
            isinstance(clause, ast.Compare)
            and len(clause.ops) == 1
            and isinstance(clause.ops[0], ast.Lt)
            and _integer(clause.left, 0)
            and _binary(clause.comparators[0], ast.Add)
            and _integer(clause.comparators[0].right, 1)
            and _binary(clause.comparators[0].left, ast.FloorDiv)
        ):
            return False

        numerator = clause.comparators[0].left.left
        divisor = clause.comparators[0].left.right

        if not _is_pos_divisor(divisor, cdiv_defs):
            return False

        if (
            _binary(numerator, ast.Add)
            and _binary(numerator.left, ast.Sub)
            and _same(numerator.left.left, numerator.left.right)
            and _same(numerator.left.left, numerator.right)
        ):
            numerator = numerator.right

        if _is_nonneg(numerator, extra_nonneg, cdiv_defs):
            return True

        if isinstance(numerator, ast.Name) and numerator.id in sub1_defs:
            size = sub1_defs[numerator.id]

            return any(_same(size, candidate) for candidate in pos_sizes)
        return False

    def _is_outer_grid_bound(clause, cdiv_defs):
        """Match ``tl.program_id(0) // inner < outer`` when grid is ``outer * inner``."""
        if len(outer_bounds) != 2:
            return False

        if not (
            isinstance(clause, ast.Compare)
            and len(clause.ops) == 1
            and isinstance(clause.ops[0], ast.Lt)
            and _binary(clause.left, ast.FloorDiv)
            and isinstance(clause.left.left, ast.Call)
            and _tl_intrinsic(clause.left.left.func) == "program_id"
            and _is_pos_divisor(clause.left.right, cdiv_defs)
        ):
            return False

        inner_pair = _cdiv_pair(clause.left.right, cdiv_defs)
        grid_pair = _cdiv_pair(outer_bounds[1], cdiv_defs)

        if not (
            _same(clause.left.right, outer_bounds[1])
            or inner_pair is not None
            and grid_pair is not None
            and all(_same(left, right) for left, right in zip(inner_pair, grid_pair))
        ):
            return False

        outer_pair = _cdiv_pair(outer_bounds[0], cdiv_defs)
        upper_pair = _cdiv_pair(clause.comparators[0], cdiv_defs)

        if outer_pair is not None and upper_pair is not None:
            return _same(outer_pair[0], upper_pair[0]) and _same(
                outer_pair[1], upper_pair[1]
            )
        return _same(outer_bounds[0], clause.comparators[0])

    def _rewrite_bounded_div_mod(node, bounded_pairs, *, preserve_shape=True):
        # Nested loads evaluate under their own masks. A bound from an
        # enclosing gather or scatter does not constrain those addresses.
        if not bounded_pairs or not _pure_expression(node, allow_load=False):
            return node

        scalar_names = (
            pos_tiles | pos_sizes_set | nonneg_base - {"offsets", "index", "__nt_index"}
        )
        required = _shape_atoms(node, scalar_names) if preserve_shape else None

        class BoundedRewriter(ast.NodeTransformer):
            def visit_BinOp(self, part):
                self.generic_visit(part)

                if _binary(part, (ast.FloorDiv, ast.Mod)):
                    for lhs, rhs in bounded_pairs:
                        if _same(part.left, lhs) and _same(part.right, rhs):
                            if isinstance(part.op, ast.Mod):
                                return ast.parse(ast.unparse(lhs), mode="eval").body
                            return ast.Constant(0)

                if _binary(part, ast.Add):
                    if _integer(part.left, 0):
                        return part.right

                    if _integer(part.right, 0):
                        return part.left

                if _binary(part, ast.Mult):
                    if _integer(part.left, 0) or _integer(part.right, 0):
                        return ast.Constant(0)
                return part

        candidate = BoundedRewriter().visit(
            ast.fix_missing_locations(ast.parse(ast.unparse(node), mode="eval").body)
        )

        if not preserve_shape or _shape_atoms(candidate, scalar_names) == required:
            return candidate
        return node

    def _transform_call(node, extra_nonneg, cdiv_defs, sub1_defs):
        intrinsic = _tl_intrinsic(node.func)

        if intrinsic not in {"load", "store", "where"}:
            return node

        if intrinsic == "where":
            if len(node.args) != 3 or node.keywords:
                return node

            mask_expr = node.args[0]
            clauses = _flatten_and(mask_expr)

            if len(clauses) < 2:
                return node

            mask_kw = None
        else:
            mask_kw = next((kw for kw in node.keywords if kw.arg == "mask"), None)

            if mask_kw is None:
                return node

            mask_expr = mask_kw.value
            clauses = _flatten_and(mask_expr)

        if intrinsic == "load" and node.args:
            node.args[0] = _simplify_broadcast_mod(
                node.args[0], extra_nonneg, cdiv_defs
            )

        original_axes = _broadcast_axes(mask_expr)

        if original_axes is None:
            return node

        # Collect proven `0 <= a < d` bounds from mask clauses and `mask` itself:
        # `(a // d) < 1` with `a >= 0, d >= 1` is equivalent to `a < d` and
        # implies `a // d == 0` and `a % d == a` on every unmasked lane.
        bounded_pairs = []
        rewritten_clauses = []

        for clause in clauses:
            if isinstance(clause, ast.Name) and clause.id == "mask":
                bounded_pairs.extend(parsed_mask_bounds)
                rewritten_clauses.append(clause)
                continue

            if (
                isinstance(clause, ast.Compare)
                and len(clause.ops) == 1
                and isinstance(clause.ops[0], ast.Lt)
                and _integer(clause.comparators[0], 1)
                and _binary(clause.left, ast.FloorDiv)
                and _is_nonneg(clause.left.left, extra_nonneg, cdiv_defs)
                and _is_pos_divisor(clause.left.right, cdiv_defs)
            ):
                lhs, rhs = clause.left.left, clause.left.right
                bounded_pairs.append((lhs, rhs))
                rewritten_clauses.append(
                    ast.Compare(
                        left=lhs,
                        ops=[ast.Lt()],
                        comparators=[rhs],
                    )
                )
                continue

            if (
                isinstance(clause, ast.Compare)
                and len(clause.ops) == 1
                and isinstance(clause.ops[0], ast.Lt)
                and _is_nonneg(clause.left, extra_nonneg, cdiv_defs)
                and _is_pos_divisor(clause.comparators[0], cdiv_defs)
            ):
                bounded_pairs.append((clause.left, clause.comparators[0]))

            rewritten_clauses.append(clause)

        if bounded_pairs:
            if intrinsic in {"load", "store"} and node.args:
                node.args[0] = _rewrite_bounded_div_mod(node.args[0], bounded_pairs)

            candidate_clauses = [
                _rewrite_bounded_div_mod(c, bounded_pairs, preserve_shape=False)
                for c in rewritten_clauses
            ]

            if _broadcast_axes(_rebuild_and(candidate_clauses)) == original_axes:
                clauses = candidate_clauses
            else:
                clauses = rewritten_clauses
        else:
            clauses = rewritten_clauses

        # Deduplicate identical mask clauses exposed by rewriting.
        seen_clauses = set()
        deduped_clauses = []

        for c in clauses:
            key = ast.dump(c)

            if key not in seen_clauses:
                seen_clauses.add(key)
                deduped_clauses.append(c)

        clauses = deduped_clauses

        tiled_bounds = [
            bound
            for clause in clauses
            if (bound := _extract_tiled_bound(clause, extra_nonneg, cdiv_defs))
            is not None
        ]
        pos_sizes = [size for _, _, size in tiled_bounds]

        reduced = []

        for clause in clauses:
            if (
                isinstance(clause, ast.Compare)
                and len(clause.ops) == 1
                and isinstance(clause.ops[0], ast.GtE)
                and _integer(clause.comparators[0], 0)
                and _is_nonneg(clause.left, extra_nonneg, cdiv_defs)
            ):
                continue

            if _is_zero_lt_one(clause):
                continue

            if _is_mod_lt_divisor(clause, extra_nonneg, cdiv_defs):
                continue

            if _is_positive_cdiv_guard(
                clause, extra_nonneg, cdiv_defs, sub1_defs, pos_sizes
            ):
                continue

            if _is_outer_grid_bound(clause, cdiv_defs):
                continue

            if (
                isinstance(clause, ast.Compare)
                and len(clause.ops) == 1
                and isinstance(clause.ops[0], ast.Lt)
                and (pair := _cdiv_pair(clause.comparators[0], cdiv_defs)) is not None
                and any(
                    _same(clause.left, factor)
                    and _same(pair[1], tile)
                    and _same(pair[0], size)
                    for factor, tile, size in tiled_bounds
                )
            ):
                continue

            reduced.append(clause)

        if intrinsic == "where":
            if reduced and _broadcast_axes(_rebuild_and(reduced)) == original_axes:
                node.args[0] = _rebuild_and(reduced)

            return node

        if intrinsic == "store":
            if reduced and _broadcast_axes(_rebuild_and(reduced)) == original_axes:
                mask_kw.value = _rebuild_and(reduced)

            return node

        ptr_axes = _broadcast_axes(node.args[0]) if node.args else frozenset()
        other_kw = next((kw for kw in node.keywords if kw.arg == "other"), None)

        if (
            not ptr_axes
            or other_kw is None
            or not isinstance(other_kw.value, ast.Constant)
            or not isinstance(other_kw.value.value, (int, float, bool))
        ):
            if reduced and _broadcast_axes(_rebuild_and(reduced)) == original_axes:
                mask_kw.value = _rebuild_and(reduced)
            return node

        keep = []
        hoist = []

        for clause in reduced:
            clause_axes = _broadcast_axes(clause)

            if (
                clause_axes
                and ptr_axes is not None
                and clause_axes.isdisjoint(ptr_axes)
            ):
                hoist.append(clause)
            else:
                keep.append(clause)

        if not keep or _broadcast_axes(_rebuild_and(keep + hoist)) != original_axes:
            if reduced and _broadcast_axes(_rebuild_and(reduced)) == original_axes:
                mask_kw.value = _rebuild_and(reduced)
            return node

        mask_kw.value = _rebuild_and(keep)

        if not hoist:
            return node

        return ast.Call(
            func=ast.Name(id="_nt_where_like", ctx=ast.Load()),
            args=[_rebuild_and(hoist), node, other_kw.value],
            keywords=[],
        )

    def _assigned(statements):
        return {
            node.id
            for statement in statements
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
        }

    def _invalidate(names, nonneg, cdiv, sub1):
        nonneg.difference_update(names)

        for facts in (cdiv, sub1):
            for name, value in tuple(facts.items()):
                values = value if isinstance(value, tuple) else (value,)

                if name in names or any(
                    isinstance(node, ast.Name) and node.id in names
                    for item in values
                    for node in ast.walk(item)
                ):
                    facts.pop(name, None)

    def _visit_block(statements, extra_nonneg, cdiv_defs, sub1_defs):
        local_nonneg = set(extra_nonneg)
        local_cdiv = dict(cdiv_defs)
        local_sub1 = dict(sub1_defs)

        for statement in statements:
            if isinstance(statement, ast.For):
                assigned = _assigned(statement.body + statement.orelse) | {
                    node.id
                    for node in ast.walk(statement.target)
                    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
                }
                _invalidate(assigned, local_nonneg, local_cdiv, local_sub1)
                loop_nonneg = set(local_nonneg)

                if (
                    isinstance(statement.target, ast.Name)
                    and isinstance(statement.iter, ast.Call)
                    and (
                        (
                            isinstance(statement.iter.func, ast.Name)
                            and statement.iter.func.id == "range"
                        )
                        or _tl_intrinsic(statement.iter.func) == "range"
                    )
                    and statement.iter.args
                    and (
                        len(statement.iter.args) == 1
                        or _is_nonneg(statement.iter.args[0], local_nonneg)
                    )
                ):
                    loop_nonneg.add(statement.target.id)

                _visit_block(statement.body, loop_nonneg, local_cdiv, local_sub1)
                _visit_block(statement.orelse, local_nonneg, local_cdiv, local_sub1)
                _invalidate(assigned, local_nonneg, local_cdiv, local_sub1)
                continue

            if isinstance(statement, (ast.If, ast.While)):
                assigned = _assigned(statement.body + statement.orelse)

                if isinstance(statement, ast.While):
                    _invalidate(assigned, local_nonneg, local_cdiv, local_sub1)

                _visit_block(statement.body, local_nonneg, local_cdiv, local_sub1)
                _visit_block(statement.orelse, local_nonneg, local_cdiv, local_sub1)
                _invalidate(assigned, local_nonneg, local_cdiv, local_sub1)
                continue

            class CallRewriter(ast.NodeTransformer):
                def visit_Call(self, call):
                    if _tl_intrinsic(call.func) not in {"load", "store", "where"}:
                        return self.generic_visit(call)

                    start = len(edits)
                    original = ast.dump(call)
                    self.generic_visit(call)
                    result = _transform_call(call, local_nonneg, local_cdiv, local_sub1)

                    if ast.dump(result) != original:
                        # The replacement includes all changed nested calls.
                        del edits[start:]
                        edits.append(_edit(call, ast.unparse(result)))

                    return result

            CallRewriter().visit(statement)

            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                target_id = statement.targets[0].id
                _invalidate({target_id}, local_nonneg, local_cdiv, local_sub1)
                pair = _cdiv_pair(statement.value, local_cdiv)

                if pair is not None:
                    local_cdiv[target_id] = pair
                    local_nonneg.add(target_id)
                    local_sub1.pop(target_id, None)
                elif (
                    _binary(statement.value, ast.FloorDiv)
                    and _is_positive_tile(statement.value.right)
                    and _binary(statement.value.left, ast.Sub)
                    and _integer(statement.value.left.right, 1)
                ):
                    local_sub1[target_id] = statement.value.left.left
                    local_cdiv.pop(target_id, None)
                    local_nonneg.discard(target_id)
                elif _is_nonneg(statement.value, local_nonneg, local_cdiv):
                    local_nonneg.add(target_id)
                    local_sub1.pop(target_id, None)
                else:
                    local_cdiv.pop(target_id, None)
                    local_nonneg.discard(target_id)
                    local_sub1.pop(target_id, None)

    _visit_block(tree.body, nonneg_base, {}, {})

    return _apply_edits(body, edits)
