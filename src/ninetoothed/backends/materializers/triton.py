"""Triton artifact materialization."""

import ctypes
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import types
from dataclasses import dataclass, replace
from pathlib import Path

from ninetoothed.backends.core import BuiltArtifact, Target
from ninetoothed.backends.emitters.expressions import replace_symbols
from ninetoothed.backends.materializers.base import Materializer
from ninetoothed.backends.toolchain import find_nvcc
from ninetoothed.compiler.cache import (
    TRITON_CACHE_DIR,
    artifact_directory,
    atomic_write_bytes,
    cache_lock,
    compilation_cache_key,
    read_manifest,
    write_manifest,
    write_source,
)
from ninetoothed.compiler.layout_runtime import (
    build_layout_transfer_validator,
    memory_spans_overlap,
    tensor_memory_span,
)
from ninetoothed.dtype import normalize_dtype
from ninetoothed.targets import runtime_device_types

_TRITON_AOT_LAUNCHER_SCHEMA = 2
_TRITON_MODULE_PATTERN = re.compile(
    r"^CUmodule ([A-Za-z_][A-Za-z0-9_]*)_mod = NULL;$", re.MULTILINE
)
_TRITON_FUNCTION_PATTERN = re.compile(
    r"^CUfunction ([A-Za-z_][A-Za-z0-9_]*)_func = NULL;$", re.MULTILINE
)
_TRITON_LOADER_PATTERN = re.compile(
    r"^void load_([A-Za-z_][A-Za-z0-9_]*)\(\) \{$", re.MULTILINE
)


class _RowProgramDomainMismatch(ValueError):
    """A launch requires a different row reduction schedule."""


class TritonMaterializer(Materializer):
    target = Target.TRITON

    def jit_materialize(self, compilation, *, output_dir=None):
        del output_dir

        return _materialize(compilation)

    def aot_build(self, compilation, *, output_dir: str | Path):
        return _aot_materialize(
            getattr(compilation, "uncoarsened", None) or compilation,
            output_dir=output_dir,
        )

    def load_built_artifact(self, built: BuiltArtifact):
        if built.binary_path is None and built.abi.get("named_layout") is not None:
            from ninetoothed.compiler.runtime import (
                _launch_abi_from_dict,
                _runtime_specs,
                _runtime_wrapper,
                _verified_runtime_launch,
                import_python_module,
            )

            source = write_source(
                built.source.kernel_name,
                built.source.primary_source,
                "triton.py",
                cache_key=built.cache_key,
            )
            module = import_python_module(source)

            return _verified_runtime_launch(
                _runtime_wrapper(
                    getattr(module, built.source.entrypoint),
                    _launch_abi_from_dict(built.abi),
                    flatten_tensors=False,
                    specs=_runtime_specs(built.source),
                )
            )

        if built.binary_path is None:
            raise ValueError("Triton built artifact does not contain an AOT binary.")

        from ninetoothed.compiler.runtime import (
            _launch_abi_from_dict,
            _runtime_specs,
        )

        _, function, enter, leave = _load_aot_exports(
            built.binary_path,
            built.source.kernel_name,
        )
        specs = _runtime_specs(built.source)

        abi = _launch_abi_from_dict(built.abi)

        return _aot_wrapper(
            function,
            enter,
            leave,
            abi,
            specs,
            validate_bindings=build_layout_transfer_validator(
                built.source.metadata,
                abi,
            ),
        )


def _ensure_c_compiler() -> None:
    if os.environ.get("CC"):
        return

    candidates = (
        shutil.which("cc"),
        shutil.which("gcc"),
        "/usr/bin/cc",
        "/usr/bin/gcc",
    )

    for candidate in candidates:
        if candidate is not None and Path(candidate).is_file():
            os.environ["CC"] = candidate

            return


def _with_ub_fallback(launch, make_fallback):
    """Retry only pre-launch UB allocation failures, once per JIT handle."""
    fallback = None
    lock = threading.Lock()

    def invoke(*args, **kwargs):
        nonlocal fallback

        if fallback is not None:
            return fallback(*args, **kwargs)

        try:
            return launch(*args, **kwargs)
        except Exception as exc:
            # MLIRCompilationError is specific to the Ascend Triton fork.
            # Never replay a device execution error or a general MLIR failure.
            if type(exc).__name__ != "MLIRCompilationError":
                raise

            if "error: ub overflow," not in str(exc):
                raise

            with lock:
                if fallback is None:
                    fallback = make_fallback()

            return fallback(*args, **kwargs)

    return invoke


def _materialize(compilation, *, retry_ub=False):
    from ninetoothed.compiler.runtime import (
        Handle,
        _runtime_wrapper,
        _verified_runtime_launch,
        import_python_module,
    )

    _ensure_c_compiler()
    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(TRITON_CACHE_DIR))
    module = import_python_module(source)
    launch = getattr(module, artifact.entrypoint)

    if retry_ub:
        launch = functools.partial(launch, _ninetoothed_retry_ub=True)

    kernel = getattr(module, f"{artifact.kernel_name}_kernel", None)
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    validate_bindings = _runtime_binding_validator(compilation)
    candidate_launches = tuple(
        _candidate_launch(compilation, launch, kernel, candidate, validate_bindings)
        for candidate in candidates
    )
    tuner = None

    if len(candidate_launches) > 1:
        from ninetoothed.auto_tuner import AutoTuner

        class TritonAutoTuner(AutoTuner):
            @staticmethod
            def _make_arg_key(args, kwargs):
                return _triton_specialization_key(compilation, args, kwargs)

        tuner = TritonAutoTuner(
            candidate_launches,
            tuple((cache_key, candidate["id"]) for candidate in candidates),
            cache_namespace=f"jit_{cache_key}",
            validator=_runtime_validator(compilation, validate_bindings),
        )
        wrapped = tuner
    elif candidate_launches:
        wrapped = _verified_runtime_launch(
            candidate_launches[0], abi=compilation.launch_abi
        )
    else:
        wrapped = _verified_runtime_launch(
            _runtime_wrapper(
                launch,
                compilation.launch_abi,
                flatten_tensors=False,
                specs=compilation.kernel.tensors,
                device_types=runtime_device_types(compilation),
                prepare_invocation=_triton_prepare_invocation(launch, kernel),
                validate_bindings=validate_bindings,
            ),
            abi=compilation.launch_abi,
        )

    if (
        not retry_ub
        and tuner is None
        and getattr(launch, "_ninetoothed_retry_ub", False)
    ):
        wrapped = _with_ub_fallback(
            wrapped, lambda: _materialize(compilation, retry_ub=True)
        )

    handle = Handle(compilation, kernel, wrapped, source)
    handle._tuner = tuner
    handle._selected_tuning_candidate = candidates[0] if len(candidates) == 1 else None

    if tuner is not None:
        by_launch = dict(zip(candidate_launches, candidates))
        handle._launch = _tuned_runtime_launch(
            tuner,
            by_launch,
            handle,
            compilation,
            validate_bindings,
        )

    uncoarsened = getattr(compilation, "uncoarsened", None)

    if uncoarsened is not None:
        coarsened_launch = handle._launch
        fallback = None
        fallback_lock = threading.Lock()

        def launch_with_fallback(*args, **kwargs):
            nonlocal fallback

            try:
                return coarsened_launch(*args, **kwargs)
            except _RowProgramDomainMismatch:
                with fallback_lock:
                    if fallback is None:
                        fallback = _materialize(uncoarsened)

                return fallback(*args, **kwargs)

        handle._launch = launch_with_fallback

    specialization = getattr(compilation, "row_width_specialization", None)

    if specialization is not None:
        handle._launch = _row_width_dispatch(
            handle._launch, compilation, specialization
        )

    return handle


_UNCOMPILED = object()


def _row_width_dispatch(launch, compilation, specialization):
    """Route launches with an eligible row width to a coarsened specialization.

    The width is read from the public arguments on every call.  The first
    launch with a width that would coarsen compiles the request with that
    width bound; that kernel checks the bound size at launch, so it only ever
    runs for this width.  Any other width, a failed or uncoarsened
    specialization, or an argument without a shape uses ``launch`` unchanged.
    """
    from ninetoothed.compiler.row_coarsening import (
        coarsening_parameters,
        compile_width_specialization,
        specialized_width,
    )
    from ninetoothed.compiler.runtime import materialize

    parameters = coarsening_parameters(compilation.target)
    positions = {
        name: index for index, name in enumerate(compilation.launch_abi.public_args)
    }
    reads = tuple(
        (positions.get(source), source, dim)
        for _symbol, source, dim in specialization.bindings
    )
    variants = {}
    lock = threading.Lock()

    def widths(args, kwargs):
        result = []

        for position, source, dim in reads:
            if position is not None and position < len(args):
                value = args[position]
            else:
                value = kwargs.get(source)

            shape = getattr(value, "shape", None)

            if shape is None or not -len(shape) <= dim < len(shape):
                return None

            result.append(int(shape[dim]))

        return result

    def specialized(width):
        variant = variants.get(width, _UNCOMPILED)

        if variant is not _UNCOMPILED:
            return variant

        with lock:
            variant = variants.get(width, _UNCOMPILED)

            if variant is _UNCOMPILED:
                try:
                    coarsened = compile_width_specialization(specialization, width)
                    variant = None if coarsened is None else materialize(coarsened)
                except Exception:  # noqa: BLE001 - keep the original kernel
                    variant = None

                variants[width] = variant

        return variant

    def launch_with_width(*args, **kwargs):
        observed = widths(args, kwargs)
        width = (
            None
            if observed is None
            else specialized_width(observed, parameters, specialization.max_width)
        )
        variant = None if width is None else specialized(width)

        if variant is None:
            return launch(*args, **kwargs)

        return variant(*args, **kwargs)

    launch_with_width.row_width_variants = variants

    return launch_with_width


def _candidate_launch(compilation, launch, kernel, candidate, validate_bindings):
    from ninetoothed.compiler.runtime import _runtime_wrapper

    bindings = {binding.name: binding for binding in compilation.launch_abi.kernel_args}
    meta_values = {
        str(bindings[name].source): value
        for name, value in dict(candidate.get("meta_parameters", {})).items()
    }
    private_meta = {
        f"_ninetoothed_{name.lower()}": value
        for name, value in dict(candidate.get("private_meta_parameters", {})).items()
    }
    function = functools.partial(
        launch,
        **private_meta,
        _ninetoothed_num_warps=int(candidate["num_warps"]),
        _ninetoothed_num_stages=int(candidate["num_stages"]),
    )

    return _runtime_wrapper(
        function,
        compilation.launch_abi,
        # Triton consumes storage pointers and the ABI supplies the strides.
        flatten_tensors=False,
        specs=compilation.kernel.tensors,
        device_types=runtime_device_types(compilation),
        binding_overrides=meta_values,
        prepare_invocation=_triton_prepare_invocation(function, kernel),
        validate_bindings=validate_bindings,
    )


@functools.lru_cache(maxsize=256)
def _invocation_code(source):
    """Compile a direct-invocation trampoline once per distinct source."""
    return compile(source, "<ninetoothed-triton-invocation>", "exec")


class _CapturingKernel:
    """Stand-in for a Triton kernel that records ``kernel[grid](...)`` calls.

    Captured calls live in a thread-local list, so concurrent dry launches of
    the same handle from different threads do not see each other's calls.
    """

    __slots__ = ("_kernel", "_local")

    def __init__(self, kernel):
        self._kernel = kernel
        self._local = threading.local()

    def begin(self):
        calls = []
        self._local.calls = calls

        return calls

    def end(self):
        self._local.calls = None

    def __getitem__(self, grid):
        bound_kernel = self._kernel[grid]
        calls = self._local.calls

        def capture(*args, **kwargs):
            calls.append((bound_kernel, grid, args, kwargs))

        return capture


def _triton_prepare_invocation(function, kernel):
    from ninetoothed.compiler.runtime import _is_cacheable_runtime_literal

    if kernel is None:
        return None

    target = getattr(function, "func", function)

    if not isinstance(target, types.FunctionType):
        return None

    kernel_names = tuple(
        name
        for name in target.__code__.co_names
        if target.__globals__.get(name) is kernel
    )

    if len(kernel_names) != 1:
        return None

    kernel_name = kernel_names[0]
    partial_args = getattr(function, "args", ())
    partial_keywords = getattr(function, "keywords", None) or {}

    @dataclass(frozen=True)
    class ValueRef:
        index: int

        def resolve(self, values, _args, _kwargs):
            return values[self.index]

    @dataclass(frozen=True)
    class CallRef:
        kind: str
        key: object

        def resolve(self, _values, args, kwargs):
            return args[self.key] if self.kind == "positional" else kwargs[self.key]

    @dataclass(frozen=True)
    class Literal:
        value: object

        def resolve(self, _values, _args, _kwargs):
            return self.value

    @dataclass(frozen=True)
    class BoundCall:
        function: object
        args: tuple
        kwargs: tuple

        def invoke(self, values, args, kwargs):
            self.function(
                *(value.resolve(values, args, kwargs) for value in self.args),
                **{
                    name: value.resolve(values, args, kwargs)
                    for name, value in self.kwargs
                },
            )

    @dataclass(frozen=True)
    class InvocationPlan:
        call: object
        requires_values: bool

        def __call__(self, values, args, kwargs):
            if self.requires_values:
                self.call.invoke(values, args, kwargs)
            else:
                self.call(args, kwargs)

    def plan_value(value, values, static_values, call_sources):
        for index, candidate in enumerate(values):
            if value is candidate:
                if call_sources is not None and call_sources[index] is not None:
                    return CallRef(*call_sources[index])

                return (
                    Literal(static_values[index])
                    if static_values is not None
                    else ValueRef(index)
                )

        if hasattr(value, "data_ptr") or (
            hasattr(value, "shape") and hasattr(value, "dtype")
        ):
            return None

        if _is_cacheable_runtime_literal(value):
            return Literal(value)

        return None

    _TRITON_LAUNCH_OPTIONS = frozenset(
        {"num_warps", "num_stages", "num_ctas", "maxnreg", "enable_warp_specialization"}
    )

    def _ordered_kernel_args(grid, args, kwargs):
        if os.environ.get("NINETOOTHED_DIRECT_TRITON_LAUNCH", "1") == "0":
            return None, None

        if (
            not isinstance(grid, tuple)
            or not 1 <= len(grid) <= 3
            or not all(type(dim) is int and dim > 0 for dim in grid)
        ):
            return None, None

        arg_names = getattr(kernel, "arg_names", None)

        if not isinstance(arg_names, (list, tuple)) or len(args) > len(arg_names):
            return None, None

        ordered = list(args)
        kw_map = {}

        for name, value in kwargs:
            if name in _TRITON_LAUNCH_OPTIONS:
                continue

            kw_map[name] = value

        for name in arg_names[len(args) :]:
            if name not in kw_map:
                return None, None

            ordered.append(kw_map.pop(name))

        if kw_map or len(ordered) != len(arg_names):
            return None, None

        grid_3d = (
            grid[0],
            grid[1] if len(grid) > 1 else 1,
            grid[2] if len(grid) > 2 else 1,
        )

        return grid_3d, tuple(ordered)

    def build_direct_invocation(
        function, grid, args, kwargs, *, allow_fast_runner=True
    ):
        namespace = {"_function": function}
        expressions = []

        def expression(value):
            if isinstance(value, CallRef):
                container = "_args" if value.kind == "positional" else "_kwargs"

                return f"{container}[{value.key!r}]"

            name = f"_value_{len(namespace)}"
            namespace[name] = value.value

            return name

        expressions.extend(expression(value) for value in args)
        expressions.extend(f"{name}={expression(value)}" for name, value in kwargs)
        orig_call = "_function(" + ", ".join(expressions) + ")"
        grid_3d, ordered = (
            _ordered_kernel_args(grid, args, kwargs)
            if allow_fast_runner
            else (None, None)
        )

        if grid_3d is None:
            source = f"def invoke(_args, _kwargs):\n    {orig_call}"
            exec(_invocation_code(source), namespace)

            return namespace["invoke"]

        fast_exprs = [expression(value) for value in ordered]
        tensor_exprs = [
            expression(value) for value in ordered if isinstance(value, CallRef)
        ]

        def _make_direct_runner(compiled):
            runner = compiled[grid_3d]
            src = getattr(compiled, "src", None)
            signature = getattr(src, "signature", None)
            fn = getattr(src, "fn", None)
            arg_names = getattr(fn, "arg_names", None)

            if (
                isinstance(signature, dict)
                and isinstance(arg_names, (list, tuple))
                and len(arg_names) == len(fast_exprs)
                and len(signature) < len(fast_exprs)
            ):
                keep = tuple(
                    index
                    for index, name in enumerate(arg_names)
                    if name in signature or index in signature
                )

                if len(keep) != len(signature):
                    return None

                def _filtered_runner(*call_args):
                    return runner(*(call_args[index] for index in keep))

                return _filtered_runner

            return runner

        namespace["_kernel"] = kernel
        namespace["_make_direct_runner"] = _make_direct_runner
        namespace["_runner"] = [None]

        if tensor_exprs:
            align_check = (
                "(("
                + " | ".join(f"{expr}.data_ptr()" for expr in tensor_exprs)
                + ") & 15) == 0"
            )
            source = (
                "def invoke(_args, _kwargs):\n"
                f"    if {align_check}:\n"
                "        _r = _runner[0]\n"
                "        if _r is not None:\n"
                f"            _r({', '.join(fast_exprs)})\n"
                "            return\n"
                f"        _c = {orig_call}\n"
                "        if (\n"
                "            _c is not None\n"
                "            and _c.__class__.__name__ == 'CompiledKernel'\n"
                "            and not getattr(_kernel, 'used_global_vals', None)\n"
                "        ):\n"
                "            try:\n"
                "                _runner[0] = _make_direct_runner(_c)\n"
                "            except Exception:\n"
                "                pass\n"
                "        return\n"
                f"    {orig_call}\n"
            )
        else:
            source = (
                "def invoke(_args, _kwargs):\n"
                "    _r = _runner[0]\n"
                "    if _r is not None:\n"
                f"        _r({', '.join(fast_exprs)})\n"
                "        return\n"
                f"    _c = {orig_call}\n"
                "    if (\n"
                "        _c is not None\n"
                "        and _c.__class__.__name__ == 'CompiledKernel'\n"
                "        and not getattr(_kernel, 'used_global_vals', None)\n"
                "    ):\n"
                "        try:\n"
                "            _runner[0] = _make_direct_runner(_c)\n"
                "        except Exception:\n"
                "            pass\n"
            )

        exec(_invocation_code(source), namespace)

        return namespace["invoke"]

    # The dry launch only swaps the kernel global for a capturing proxy, so
    # build that function once instead of copying the module globals and
    # defining a proxy class on every prepared launch.  A per-launch class is
    # a reference cycle (class <-> methods) that pins the launch's tensors
    # until the cyclic GC runs, which exhausts device memory in tight loops.
    proxy = _CapturingKernel(kernel)
    globals_copy = dict(target.__globals__)
    globals_copy[kernel_name] = proxy
    dry_launch = types.FunctionType(
        target.__code__,
        globals_copy,
        target.__name__,
        target.__defaults__,
        target.__closure__,
    )
    dry_launch.__kwdefaults__ = target.__kwdefaults__

    def prepare(values, static_values=None, call_sources=None):
        calls = proxy.begin()

        try:
            dry_launch(*partial_args, *values, **partial_keywords)
        finally:
            proxy.end()

        if len(calls) != 1:
            return None

        bound_kernel, grid, args, kwargs = calls[0]
        planned_args = tuple(
            plan_value(value, values, static_values, call_sources) for value in args
        )
        planned_kwargs = tuple(
            (
                name,
                plan_value(value, values, static_values, call_sources),
            )
            for name, value in kwargs.items()
        )

        if any(value is None for value in planned_args) or any(
            value is None for _name, value in planned_kwargs
        ):
            return None

        planned_call = BoundCall(bound_kernel, planned_args, planned_kwargs)

        requires_values = any(
            isinstance(value, ValueRef) for value in planned_args
        ) or any(isinstance(value, ValueRef) for _name, value in planned_kwargs)

        if requires_values:
            return InvocationPlan(planned_call, True)

        direct_call = build_direct_invocation(
            planned_call.function,
            grid,
            planned_call.args,
            planned_call.kwargs,
            allow_fast_runner=all(
                callable(getattr(val, "data_ptr", None))
                for val, src in zip(values, call_sources or ())
                if src is not None
            ),
        )

        return InvocationPlan(direct_call, False)

    return prepare


def _runtime_alias_signature(abi, public):
    from ninetoothed.compiler.runtime import _binding_value

    output_names = set(abi.outputs)
    physical_tensors = {}
    aliases = []

    for binding in abi.kernel_args:
        if binding.source not in public or binding.kind not in {
            "tensor",
            "scalar",
            "constexpr",
            "jagged_values",
            "jagged_offsets",
        }:
            continue

        value = _binding_value(binding, public)

        if binding.kind in {"scalar", "constexpr"} and not all(
            hasattr(value, attribute) for attribute in ("data_ptr", "shape", "stride")
        ):
            continue

        identity = (binding.source, binding.kind)
        access = binding.access or (
            "read"
            if binding.kind in {"scalar", "constexpr", "jagged_offsets"}
            else "read_write"
            if binding.source in output_names
            else "read"
        )
        previous = physical_tensors.get(identity)

        if previous is not None and previous[2] != access:
            access = "read_write"

        physical_tensors[identity] = (
            *identity,
            access,
            value,
            tensor_memory_span(value),
        )

    writers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"write", "read_write"}
    )
    readers = tuple(
        tensor
        for tensor in physical_tensors.values()
        if tensor[2] in {"read", "read_write"}
    )

    for writer_name, writer_kind, _access, writer, writer_span in writers:
        for reader_name, reader_kind, _access, reader, reader_span in readers:
            overlaps = writer is reader

            if not overlaps:
                overlaps = memory_spans_overlap(writer_span, reader_span)

            if overlaps:
                aliases.append((writer_name, writer_kind, reader_name, reader_kind))

    return tuple(aliases)


def _tuned_runtime_launch(
    tuner,
    candidates_by_launch,
    handle,
    compilation,
    validate_bindings=None,
):
    from ninetoothed.compiler.runtime import (
        _arm_prepared_runtime_launch,
        _empty_launch,
        _first_output,
        _public_values,
        _remember_structural_launch,
        _remember_verified_runtime_call,
        _runtime_call_identity,
        _structural_call_key,
        _structural_scalar_sources,
        _structural_template,
    )

    active_identity = None
    active = None
    prepared_calls = {}
    structural_launches = {}
    structural_scalar_sources = _structural_scalar_sources(compilation.launch_abi)

    def evict(identity, token):
        nonlocal active, active_identity
        cached = prepared_calls.get(identity)

        if cached is not None and cached[2].cache_token is token:
            prepared_calls.pop(identity, None)

        if active is not None and active[2].cache_token is token:
            active = None
            active_identity = None

    def activate(identity, entry):
        nonlocal active, active_identity
        active_identity = identity
        active = entry
        record(entry[1])

    def record(selected):
        handle._selected_tuning_candidate = candidates_by_launch[selected]

    def remember(identity, selection_key, selected, prepared):
        token = object()

        def collected(_reference):
            evict(identity, token)

        prepared = _arm_prepared_runtime_launch(prepared, collected, token)

        if prepared is None:
            return None

        entry = (selection_key, selected, prepared)
        _remember_verified_runtime_call(prepared_calls, identity, entry)
        activate(identity, entry)

        return prepared

    def remember_best_effort(
        identity, selection_key, selected, prepared, structural_key=None
    ):
        if structural_key is not None:
            template = _structural_template(prepared)

            if template is not None:
                _remember_structural_launch(
                    structural_launches, structural_key, (selected, template)
                )

        try:
            return remember(identity, selection_key, selected, prepared)
        except TypeError:
            return None

    def launch(*args, **kwargs):
        active_snapshot = active
        active_identity_snapshot = active_identity
        identity = _runtime_call_identity(args, kwargs)

        if (
            active_snapshot is not None
            and identity == active_identity_snapshot
            and active_snapshot[2].matches(
                args,
                kwargs,
                identity_verified=True,
            )
        ):
            return active_snapshot[1]._ninetoothed_invoke_prepared(
                active_snapshot[2],
                args,
                kwargs,
            )

        cached = prepared_calls.pop(identity, None)

        if cached is not None and cached[2].matches(
            args,
            kwargs,
            identity_verified=True,
        ):
            prepared_calls[identity] = cached
            activate(identity, cached)

            return cached[1]._ninetoothed_invoke_prepared(cached[2], args, kwargs)

        structural_key = _structural_call_key(
            compilation.launch_abi, structural_scalar_sources, args, kwargs
        )
        structural = (
            structural_launches.get(structural_key)
            if structural_key is not None
            else None
        )

        if structural is not None:
            selected, template = structural
            record(selected)

            return selected._ninetoothed_invoke_prepared(template, args, kwargs)

        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if _empty_launch(compilation.launch_abi, public):
            if validate_bindings is not None:
                validate_bindings(public)

            return _first_output(compilation.launch_abi, public)

        key = tuner._make_arg_key(args, kwargs)
        alias_signature = _runtime_alias_signature(compilation.launch_abi, public)
        selection_key = (key, alias_signature)
        selected = next(
            (
                entry[1]
                for entry in reversed(tuple(prepared_calls.values()))
                if entry[0] == selection_key
            ),
            None,
        )

        if selected is None and cached is not None and cached[0] == selection_key:
            selected = cached[1]

        if selected is None and alias_signature:
            selected = tuner._funcs[0]

            try:
                prepared = selected._ninetoothed_prepare(
                    args,
                    kwargs,
                    public=public,
                )
            except Exception:  # noqa: BLE001
                result = selected(*args, **kwargs)
            else:
                result = selected._ninetoothed_invoke_prepared(
                    prepared,
                    args,
                    kwargs,
                )
                remember_best_effort(
                    identity,
                    selection_key,
                    selected,
                    prepared,
                    structural_key,
                )

            record(selected)

            return result

        if selected is None:
            result = tuner(*args, **kwargs)
            selected = tuner._best_func[key]
            record(selected)

            try:
                prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
            except Exception:  # noqa: BLE001
                return result

            remember_best_effort(
                identity, selection_key, selected, prepared, structural_key
            )

            return result

        try:
            prepared = selected._ninetoothed_prepare(args, kwargs, public=public)
        except Exception:  # noqa: BLE001
            result = selected(*args, **kwargs)
            record(selected)

            return result

        result = selected._ninetoothed_invoke_prepared(
            prepared,
            args,
            kwargs,
        )
        record(selected)
        remember_best_effort(
            identity, selection_key, selected, prepared, structural_key
        )

        return result

    return launch


def _triton_specialization_key(compilation, args, kwargs):
    from ninetoothed.auto_tuner import AutoTuner

    public = dict(zip(compilation.launch_abi.public_args, args))
    public.update(kwargs)
    scalar_values = []

    for binding in compilation.launch_abi.kernel_args:
        if (
            binding.kind not in {"scalar", "constexpr", "meta"}
            or binding.source not in public
        ):
            continue

        value = public[binding.source]
        shape = getattr(value, "shape", None)

        if shape is not None and not tuple(shape) and hasattr(value, "item"):
            value = value.item()

        scalar_values.append((binding.source, type(value).__name__, repr(value)))

    base = AutoTuner._make_arg_key(args, kwargs)

    return f"{base}, specialization={tuple(scalar_values)!r}"


def _runtime_validator(compilation, validate_bindings):
    from ninetoothed.compiler.runtime import _public_values

    def validate(args, kwargs):
        public = _public_values(
            compilation.launch_abi,
            args,
            kwargs,
            specs=compilation.kernel.tensors,
            device_types=runtime_device_types(compilation),
        )

        if validate_bindings is not None:
            validate_bindings(public)

    return validate


def _runtime_binding_validator(compilation):
    validators = tuple(
        validator
        for validator in (
            _runtime_vector_validator(compilation),
            build_layout_transfer_validator(
                getattr(compilation.artifact, "metadata", {}),
                compilation.launch_abi,
            ),
        )
        if validator is not None
    )

    if not validators:
        return None

    def validate(public):
        for validator in validators:
            validator(public)

    return validate


def _runtime_vector_validator(compilation):
    metadata = getattr(compilation.artifact, "metadata", {})
    limit = metadata.get("vector_numel_limit")
    schedule = metadata.get("ssa_schedule", {})
    reduction = schedule.get("reduction", {})

    if reduction.get("mode") != "row-vector":
        return None

    import sympy

    extent_expression = sympy.sympify(str(reduction["extent"]))
    program_constraints = tuple(
        (
            tuple(sympy.sympify(str(value)) for value in actual),
            tuple(sympy.sympify(str(value)) for value in expected),
        )
        for actual, expected in (
            *reduction.get("program_constraints", ()),
            *(
                schedule.get("row_group", {}).get("program_constraints", ())
                if schedule.get("row_group", {}).get("enabled")
                else ()
            ),
        )
    )
    expressions = (
        extent_expression,
        *(
            expression
            for constraint in program_constraints
            for shape in constraint
            for expression in shape
        ),
    )
    bindings = {binding.name: binding for binding in compilation.launch_abi.kernel_args}

    try:
        symbols = tuple(
            (symbol, bindings[str(symbol)])
            for symbol in sorted(
                set().union(*(expression.free_symbols for expression in expressions)),
                key=str,
            )
        )
    except KeyError as exc:
        raise ValueError(
            f"Triton reduction extent references unknown symbol `{exc.args[0]}`."
        ) from exc

    from ninetoothed.compiler.runtime import _binding_value

    row_sources = (
        tuple(
            spec.name
            for spec in compilation.kernel.tensors
            if spec.attrs.get("source_ndim", spec.ndim)
            # Broadcast per-column vectors have no rows of their own.
            and tuple(spec.attrs.get("layout_operations") or ()) == ("tile",)
        )
        if getattr(compilation, "uncoarsened", None) is not None
        else ()
    )
    last_values = None

    def validate(public):
        nonlocal last_values
        values = tuple(_binding_value(binding, public) for _symbol, binding in symbols)
        rows = tuple(public[name].shape[0] for name in row_sources)
        validation_key = (values, rows)

        if validation_key == last_values:
            return

        # Coarsening must preserve the original flat program order. Equal
        # tile counts can otherwise hide different physical row counts.
        if rows and rows.count(rows[0]) != len(rows):
            raise _RowProgramDomainMismatch("Triton row-coarsening row counts differ.")

        substitutions = {
            symbol: value for (symbol, _binding), value in zip(symbols, values)
        }

        def resolve(expression):
            resolved = expression.subs(substitutions)

            if resolved.free_symbols:
                names = ", ".join(sorted(map(str, resolved.free_symbols)))
                raise ValueError(f"Unresolved Triton row-vector symbols: {names}.")
            return int(resolved)

        extent = resolve(extent_expression)

        if limit is not None and extent > limit:
            block = 1 << (extent - 1).bit_length()
            raise ValueError(
                f"Triton row-vector reduction extent {extent} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )

        for actual, expected in program_constraints:
            actual_total = 1
            expected_total = 1

            for expression in actual:
                actual_total *= resolve(expression)

            for expression in expected:
                expected_total *= resolve(expression)

            if actual_total != expected_total:
                raise _RowProgramDomainMismatch(
                    "Triton row-vector reduction operand and output program "
                    "domains do not match; separate kernels are required."
                )

        last_values = validation_key

    return validate


def _aot_materialize(compilation, *, output_dir):
    from ninetoothed.compiler.runtime import Handle, _publish_library

    compilation = _select_aot_candidate(compilation)
    artifact = compilation.artifact
    cache_key = compilation_cache_key(compilation)
    source = write_source(
        artifact.kernel_name,
        artifact.primary_source,
        "triton.py",
        cache_key=cache_key,
    )
    cache_library = artifact_directory(cache_key) / f"{artifact.kernel_name}.triton.so"

    with cache_lock(cache_library):
        _ensure_aot_library(compilation, source, cache_library)

        write_manifest(
            cache_library.with_suffix(".manifest.json"),
            _triton_aot_manifest(compilation, cache_key, source, cache_library),
        )

    library_path = _publish_library(
        cache_library,
        output_dir,
        f"{artifact.kernel_name}.triton.so",
    )
    _, function, enter, leave = _load_aot_exports(
        library_path,
        artifact.kernel_name,
    )
    wrapped = _aot_wrapper(
        function,
        enter,
        leave,
        compilation.launch_abi,
        compilation.kernel.tensors,
        validate_bindings=build_layout_transfer_validator(
            getattr(artifact, "metadata", {}),
            compilation.launch_abi,
        ),
    )
    handle = Handle(compilation, function, wrapped, source, library_path)
    write_manifest(
        handle._built_artifact.manifest_path,
        _triton_aot_manifest(compilation, cache_key, source, library_path),
    )

    return handle


def _select_aot_candidate(compilation):
    launch_plan = getattr(compilation, "launch_plan", None)

    if launch_plan is None:
        return compilation

    candidates = tuple(launch_plan.tuning_candidates)

    if len(candidates) <= 1:
        return compilation

    metadata = getattr(compilation.artifact, "metadata", {})

    if not metadata.get("layout_transfer"):
        raise ValueError(
            "Triton AOT accepts one launch configuration; use build() to "
            "benchmark and package multiple explicit configurations."
        )

    return replace(
        compilation,
        launch_plan=replace(
            compilation.launch_plan,
            tuning_candidates=(candidates[0],),
        ),
    )


def _ensure_aot_library(compilation, source: Path, library: Path) -> None:
    manifest = read_manifest(library.with_suffix(".manifest.json"))
    schema = None if manifest is None else manifest.get("triton_aot_launcher_schema")

    if (
        not library.is_file()
        or schema != _TRITON_AOT_LAUNCHER_SCHEMA
        or _cpp_source_bundle(library) is None
    ):
        _compile_aot_library(compilation, source, library)


def _triton_aot_manifest(compilation, cache_key, source, library):
    from ninetoothed.compiler.runtime import _built_manifest

    return dict(_built_manifest(compilation, cache_key, source, library)) | {
        "triton_aot_launcher_schema": _TRITON_AOT_LAUNCHER_SCHEMA,
    }


def _load_aot_exports(library_path, kernel_name):
    library = ctypes.CDLL(str(library_path))
    function = getattr(library, f"{kernel_name}_kernel_default")

    try:
        enter = library.ninetoothed_triton_enter
        leave = library.ninetoothed_triton_leave
    except AttributeError as exc:
        raise RuntimeError(
            "Triton AOT artifact is missing the CUDA context guard exports; "
            "rebuild the artifact with the current NineToothed version."
        ) from exc

    function.restype = ctypes.c_int
    enter.argtypes = []
    enter.restype = ctypes.c_int
    leave.argtypes = []
    leave.restype = None

    return library, function, enter, leave


def _compile_aot_library(compilation, source: Path, library: Path) -> None:
    _ensure_c_compiler()
    artifact = compilation.artifact
    kernel_name = f"{artifact.kernel_name}_kernel"
    signature = _compile_signature(compilation)
    grid = _compile_grid(compilation)
    num_warps, num_stages = _compile_schedule(compilation)
    library.parent.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    TRITON_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    environment["TRITON_CACHE_DIR"] = str(TRITON_CACHE_DIR)

    with tempfile.TemporaryDirectory(dir=library.parent) as temporary_dir:
        temporary = Path(temporary_dir)
        compiled = temporary / "compiled"
        linked = temporary / "linked"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "triton.tools.compile",
                str(source),
                "--kernel-name",
                kernel_name,
                "--signature",
                signature,
                "--grid",
                grid,
                "--num-warps",
                str(num_warps),
                "--num-stages",
                str(num_stages),
                "--out-name",
                kernel_name,
                "--out-path",
                str(compiled),
            ],
            check=True,
            env=environment,
        )
        headers = tuple(temporary.glob("compiled.*.h"))
        sources = tuple(temporary.glob("compiled.*.c"))

        if not headers or not sources:
            raise RuntimeError("Triton AOT compiler did not produce C artifacts.")

        kernel_names = _triton_aot_kernel_names(sources)
        context_guard = temporary / "ninetoothed_triton_context_guard.cu"
        context_guard.write_text(
            _triton_context_guard_source(kernel_names),
            encoding="utf-8",
        )

        subprocess.run(
            [
                sys.executable,
                "-m",
                "triton.tools.link",
                *(str(path) for path in headers),
                "--out",
                str(linked),
            ],
            check=True,
            env=environment,
        )
        output = temporary / library.name
        subprocess.run(
            [
                find_nvcc(),
                "-shared",
                "-std=c++17",
                "-Xcompiler",
                "-fPIC",
                "-Xcompiler",
                "-pthread",
                "-O3",
                *(str(path) for path in sources),
                str(linked.with_suffix(".c")),
                str(context_guard),
                "-lcuda",
                "-Xlinker",
                "-z",
                "-Xlinker",
                "defs",
                "-o",
                str(output),
            ],
            check=True,
        )
        os.replace(output, library)
        _write_cpp_sources(compilation, sources, linked, context_guard, library)


def _write_cpp_sources(compilation, sources, linked, context_guard, library):
    name = compilation.artifact.kernel_name
    enter = f"{name}_triton_enter"
    leave = f"{name}_triton_leave"
    files = {
        f"{name}.triton.{path.stem}.cpp": (
            '#include <cstdlib>\n#include <cuda.h>\nextern "C" {\n'
            + path.read_text(encoding="utf-8")
            + "\n}\n"
        )
        for path in (*sources, linked.with_suffix(".c"))
    }
    guard = context_guard.read_text(encoding="utf-8")
    guard = guard.replace("ninetoothed_triton_enter", enter)
    guard = guard.replace("ninetoothed_triton_leave", leave)
    files[f"{name}.triton.launch.cpp"] = guard
    write_manifest(library.with_suffix(".sources.json"), files)


def _cpp_source_bundle(library):
    sources = read_manifest(library.with_suffix(".sources.json"))

    if not sources or not all(
        Path(name).name == name and isinstance(source, str)
        for name, source in sources.items()
    ):
        return None

    if not all(
        any(name.endswith(suffix) for name in sources)
        for suffix in (".triton.launch.cpp", ".triton.linked.cpp")
    ):
        return None
    return sources


def publish_cpp_sources(compilation, output_dir):
    """Publish standalone sources for a concrete Triton build variant."""
    from ninetoothed.backends.materializers.cpp import wrapper_source, write_header

    name = compilation.artifact.kernel_name
    library = (
        artifact_directory(compilation_cache_key(compilation)) / f"{name}.triton.so"
    )
    output_dir = Path(output_dir)
    sources = _cpp_source_bundle(library)

    if sources is None:
        raise RuntimeError("Triton AOT artifact is missing its C++ sources.")

    sources = dict(sources)
    sources[f"{name}.triton.launch.cpp"] += wrapper_source(
        compilation, f"{name}_triton_enter", f"{name}_triton_leave"
    )
    write_header(output_dir)

    for filename, source in sources.items():
        atomic_write_bytes(output_dir / filename, source.encode("utf-8"))


def _triton_aot_kernel_names(sources: tuple[Path, ...]) -> tuple[str, ...]:
    """Return low-level kernels with matching module, function, and loader symbols."""
    if not sources:
        raise ValueError("Unsupported Triton AOT source format: no C sources found.")

    kernel_names = []

    for source in sources:
        text = source.read_text(encoding="utf-8")
        modules = _TRITON_MODULE_PATTERN.findall(text)
        functions = _TRITON_FUNCTION_PATTERN.findall(text)
        loaders = _TRITON_LOADER_PATTERN.findall(text)
        module_names = set(modules)

        if (
            not modules
            or len(modules) != len(module_names)
            or len(functions) != len(set(functions))
            or len(loaders) != len(set(loaders))
            or module_names != set(functions)
            or module_names != set(loaders)
        ):
            raise ValueError(
                f"Unsupported Triton AOT source format in `{source}`: expected "
                "one matching `CUmodule`, `CUfunction`, and `load_*` symbol per "
                "low-level kernel."
            )

        kernel_names.extend(modules)

    if len(kernel_names) != len(set(kernel_names)):
        raise ValueError(
            "Unsupported Triton AOT source format: duplicate low-level kernel symbols."
        )
    return tuple(kernel_names)


def _triton_context_guard_source(kernel_names: tuple[str, ...]) -> str:
    """Generate the CUDA-context guard linked beside Triton's AOT launchers."""
    declarations = "\n".join(
        (
            f'extern "C" CUmodule {name}_mod;\n'
            f'extern "C" CUfunction {name}_func;\n'
            f'extern "C" void load_{name}(void);'
        )
        for name in kernel_names
    )
    resets_and_loads = "\n".join(
        (
            f"        {name}_mod = nullptr;\n"
            f"        {name}_func = nullptr;\n"
            f"        load_{name}();\n"
            f"        if ({name}_mod == nullptr || {name}_func == nullptr) {{\n"
            "            launch_mutex.unlock();\n"
            "            return CUDA_ERROR_INVALID_HANDLE;\n"
            "        }"
        )
        for name in kernel_names
    )
    stores = "\n".join(
        (
            f"        state.modules[{index}] = {name}_mod;\n"
            f"        state.functions[{index}] = {name}_func;"
        )
        for index, name in enumerate(kernel_names)
    )
    restores = "\n".join(
        (
            f"        {name}_mod = found->second.modules[{index}];\n"
            f"        {name}_func = found->second.functions[{index}];"
        )
        for index, name in enumerate(kernel_names)
    )

    return f"""#include <array>
#include <cuda.h>
#include <mutex>
#include <unordered_map>

{declarations}

namespace {{
struct State {{
    std::array<CUmodule, {len(kernel_names)}> modules{{}};
    std::array<CUfunction, {len(kernel_names)}> functions{{}};
}};

std::mutex launch_mutex;
std::unordered_map<CUcontext, State> context_states;
}}

extern "C" CUresult ninetoothed_triton_enter(void) {{
    launch_mutex.lock();

    CUcontext context = nullptr;
    CUresult result = cuCtxGetCurrent(&context);

    if (result != CUDA_SUCCESS) {{
        launch_mutex.unlock();
        return result;
    }}

    if (context == nullptr) {{
        launch_mutex.unlock();
        return CUDA_ERROR_INVALID_CONTEXT;
    }}

    try {{
        auto found = context_states.find(context);

        if (found == context_states.end()) {{
{resets_and_loads}

            State state{{}};
{stores}
            context_states.emplace(context, state);
        }} else {{
{restores}
        }}
    }} catch (...) {{
        launch_mutex.unlock();
        return CUDA_ERROR_OUT_OF_MEMORY;
    }}

    return CUDA_SUCCESS;
}}

extern "C" void ninetoothed_triton_leave(void) {{
    launch_mutex.unlock();
}}
"""


def _compile_signature(compilation) -> str:
    specs = {spec.name: spec for spec in compilation.kernel.tensors}
    values = []

    for binding in compilation.launch_abi.kernel_args:
        if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
            values.append(f"*{_triton_dtype(specs[binding.source].dtype)}")
        elif binding.kind == "scalar":
            values.append(_triton_scalar_dtype(specs[binding.source].dtype))
        elif binding.kind in {"constexpr", "meta"}:
            if binding.value is None:
                raise ValueError(f"Triton AOT requires a value for `{binding.name}`.")

            values.append(str(binding.value))
        else:
            values.append("i64")

    private_meta = _private_meta_values(compilation)
    values.extend(
        str(private_meta[name])
        for name in dict(compilation.artifact.metadata.get("layout_transfer", {})).get(
            "private_meta_parameters", ()
        )
    )
    values.append(str(_compile_block(compilation)))

    return ",".join(values)


def _triton_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))
    aliases = {
        "float16": "fp16",
        "bfloat16": "bf16",
        "float32": "fp32",
        "float64": "fp64",
        "bool": "i1",
    }

    if name in aliases:
        return aliases[name]

    if name.startswith(("int", "uint")):
        prefix = "i" if name.startswith("int") else "u"

        return prefix + "".join(character for character in name if character.isdigit())

    raise TypeError(f"Unsupported Triton AOT dtype: {dtype!r}.")


def _triton_scalar_dtype(dtype) -> str:
    name = normalize_dtype(str(dtype))

    if name in {
        "float16",
        "bfloat16",
        "float32",
        "float64",
    }:
        return "fp64"
    return _triton_dtype(dtype)


def _compile_block(compilation) -> int:
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))
    reduction = dict(
        compilation.artifact.metadata.get("ssa_schedule", {}).get("reduction", {})
    )

    if mode.get("block") or mode.get("scalar"):
        return 1

    if mode.get("vector"):
        total = (
            _constant_reduction_extent(compilation, reduction)
            if reduction.get("mode") == "row-vector"
            else _constant_grid_total(compilation)
        )
        block = 1 << max(0, (total - 1).bit_length())
        limit = compilation.artifact.metadata.get("vector_numel_limit")

        if limit is not None and block > limit:
            raise ValueError(
                f"Triton row-vector reduction extent {total} requires "
                f"BLOCK={block}, exceeding the backend tensor numel limit "
                f"{limit}; hierarchical reduction is not implemented."
            )
        return block
    return 256


def _constant_reduction_extent(compilation, reduction) -> int:
    expression = replace_symbols(
        str(reduction["extent"]),
        {
            binding.name: str(binding.value)
            for binding in compilation.launch_abi.kernel_args
            if binding.kind in {"meta", "constexpr"} and binding.value is not None
        },
    )

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT row-vector reductions require a statically "
            "specialized reduction extent."
        ) from exc


def _constant_grid_total(compilation) -> int:
    expression = _specialized_grid_total(compilation)

    try:
        import sympy

        value = sympy.sympify(expression)

        if value.free_symbols:
            raise ValueError
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Triton AOT vector programs require a statically specialized domain."
        ) from exc


def _compile_grid(compilation) -> str:
    total = _specialized_grid_total(compilation).replace("//", "/")
    mode = dict(compilation.artifact.metadata.get("program_mode", {}))

    if not any(mode.get(name) for name in ("block", "scalar", "vector")):
        block = _compile_block(compilation)
        total = f"((({total}) + {block - 1}) / {block})"
    return f"{total},1,1"


def _specialized_grid_total(compilation) -> str:
    expression = compilation.launch_plan.grid[0].render()
    replacements = {
        binding.name: str(binding.value)
        for binding in compilation.launch_abi.kernel_args
        if binding.kind in {"meta", "constexpr"} and binding.value is not None
    }
    replacements.update(
        {
            f"_ninetoothed_{name.lower()}": str(value)
            for name, value in _private_meta_values(compilation).items()
        }
    )

    return replace_symbols(expression, replacements)


def _private_meta_values(compilation) -> dict[str, int]:
    candidates = tuple(compilation.launch_plan.tuning_candidates)

    if not candidates:
        return {}

    return {
        str(name): int(value)
        for name, value in dict(
            candidates[0].get("private_meta_parameters", {})
        ).items()
    }


def _compile_schedule(compilation) -> tuple[int, int]:
    schedule = dict(compilation.artifact.metadata.get("ssa_schedule", {}))
    candidates = tuple(compilation.launch_plan.tuning_candidates)
    selected = dict(candidates[0]) if candidates else {}
    warps = (
        compilation.request.num_warps
        or selected.get("num_warps")
        or schedule.get("num_warps")
        or 4
    )
    stages = (
        compilation.request.num_stages
        or selected.get("num_stages")
        or schedule.get("num_stages")
        or 3
    )

    if isinstance(warps, tuple):
        warps = warps[0]

    if isinstance(stages, tuple):
        stages = stages[0]
    return int(warps), int(stages)


def _aot_wrapper(
    function,
    enter,
    leave,
    abi,
    tensor_specs,
    *,
    validate_bindings=None,
):
    from ninetoothed.compiler.runtime import (
        KernelLaunchError,
        _bound_values,
        _empty_launch,
        _first_output,
        _public_values,
    )

    specs = {spec.name: spec for spec in tensor_specs}
    runtime_bindings = tuple(
        binding
        for binding in abi.kernel_args
        if binding.kind not in {"constexpr", "meta"}
    )
    function.argtypes = [
        ctypes.c_void_p,
        *(_triton_aot_ctype(binding, specs) for binding in runtime_bindings),
    ]

    def launch(*args, **kwargs):
        import torch

        public = _public_values(abi, args, kwargs, specs=tensor_specs)
        _validate_aot_constants(abi, public)

        if validate_bindings is not None:
            validate_bindings(public)

        if _empty_launch(abi, public):
            return _first_output(abi, public)

        runtime_abi = replace(
            abi,
            kernel_args=runtime_bindings,
        )
        values, keepalive = _bound_values(
            runtime_abi,
            public,
            scalar_mode="cuda",
            specs=specs,
            cuda_scalar=_triton_aot_scalar,
        )
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        enter_result = enter()

        if enter_result != 0:
            raise KernelLaunchError(enter_result)

        try:
            result = function(stream, *values)
        finally:
            leave()

        del keepalive

        if result != 0:
            raise KernelLaunchError(result)
        return _first_output(abi, public)

    return launch


def _triton_aot_scalar(value, dtype):
    name = normalize_dtype(str(dtype))

    if hasattr(value, "item"):
        value = value.item()

    if name in {"float16", "bfloat16", "float32", "float64"}:
        return ctypes.c_double(float(value))

    ctype = {
        "bool": ctypes.c_int8,
        "int8": ctypes.c_int8,
        "uint8": ctypes.c_uint8,
        "int16": ctypes.c_int16,
        "uint16": ctypes.c_uint16,
        "int32": ctypes.c_int32,
        "uint32": ctypes.c_uint32,
        "int64": ctypes.c_int64,
        "uint64": ctypes.c_uint64,
    }.get(name)

    if ctype is None:
        raise TypeError(f"Unsupported Triton AOT scalar dtype: {dtype!r}.")
    return ctype(value)


def _triton_aot_ctype(binding, specs):
    if binding.kind in {"tensor", "jagged_values", "jagged_offsets"}:
        return ctypes.c_void_p

    if binding.kind == "scalar":
        name = normalize_dtype(str(specs[binding.source].dtype))

        if name in {"float16", "bfloat16", "float32", "float64"}:
            return ctypes.c_double

        ctype = {
            "bool": ctypes.c_int8,
            "int8": ctypes.c_int8,
            "uint8": ctypes.c_uint8,
            "int16": ctypes.c_int16,
            "uint16": ctypes.c_uint16,
            "int32": ctypes.c_int32,
            "uint32": ctypes.c_uint32,
            "int64": ctypes.c_int64,
            "uint64": ctypes.c_uint64,
        }.get(name)

        if ctype is None:
            raise TypeError(f"Unsupported Triton AOT scalar dtype: {name!r}.")
        return ctype
    return ctypes.c_int64


def _validate_aot_constants(abi, public) -> None:
    for binding in abi.kernel_args:
        if binding.kind not in {"constexpr", "meta"} or binding.value is None:
            continue

        if binding.source not in public:
            continue

        actual = public[binding.source]

        if hasattr(actual, "item"):
            actual = actual.item()

        if actual != binding.value:
            raise ValueError(
                f"Kernel argument `{binding.source}` is specialized to "
                f"{binding.value!r}, but received {actual!r}."
            )


__all__ = ["TritonMaterializer"]
