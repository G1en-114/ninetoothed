import math
import os
import statistics
import threading

from ninetoothed.compiler.cache import (
    CACHE_DIR,
    cache_lock,
    read_manifest,
    stable_digest,
    write_manifest,
)


class AutoTuner:
    """Select a runtime candidate using an injectable benchmark strategy."""

    def __init__(
        self,
        funcs,
        keys,
        *,
        benchmark=None,
        cache_namespace=None,
        validator=None,
    ):
        self._funcs = tuple(funcs)
        self._keys = tuple(keys)

        if not self._funcs or len(self._funcs) != len(self._keys):
            raise ValueError("AutoTuner requires one key for every candidate.")

        self._benchmark = _default_benchmark if benchmark is None else benchmark
        self._refine_rounds = _refine_rounds()
        self._validator = validator
        self._lock = threading.Lock()
        self._key_ids = tuple(_candidate_id(key) for key in self._keys)
        self._func_to_key = {func: key for func, key in zip(self._funcs, self._key_ids)}
        namespace = cache_namespace or _default_cache_namespace()
        self._cache_dir = _AUTO_TUNING_CACHE_DIR / stable_digest(
            {
                "schema": 3,
                "namespace": namespace,
                "candidate_ids": self._key_ids,
                "refine_rounds": self._refine_rounds,
                "refine_tolerance": REFINE_TOLERANCE,
                "tie_tolerance": TIE_TOLERANCE,
            }
        )
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_path = self._cache_dir / "selection.json"

        manifest = read_manifest(self._cache_path) or {}
        self._selection_timings = dict(manifest.get("timings", {}))
        self._candidate_timings = {key: {} for key in self._key_ids}

        self._best_func = {}

    def __call__(self, *args, **kwargs):
        if self._validator is not None:
            self._validator(args, kwargs)

        arg_key = type(self)._make_arg_key(args, kwargs)

        with self._lock:
            best_func = self._best_func.get(arg_key)

            if best_func is None:
                timings = self._get_timings(arg_key, args, kwargs)

                if all(math.isinf(timing) for timing in timings):
                    raise RuntimeError(self._all_candidates_failed_message(arg_key))

                best_func = self._funcs[_select(timings)]
                result = best_func(*args, **kwargs)
                self._best_func[arg_key] = best_func

                return result

        return best_func(*args, **kwargs)

    @staticmethod
    def argument_key(args, kwargs=None):
        """Return the shared shape/stride/dtype/device signature."""
        return AutoTuner._make_arg_key(args, {} if kwargs is None else kwargs)

    def _get_timings(self, arg_key, args, kwargs):
        update_lock = self._cache_path.with_suffix(".update")

        with cache_lock(update_lock):
            manifest = read_manifest(self._cache_path) or {}
            self._selection_timings |= dict(manifest.get("timings", {}))

            if arg_key in self._selection_timings:
                cached = self._selection_timings[arg_key]

                if not all(math.isinf(timing) for timing in cached):
                    return cached

                del self._selection_timings[arg_key]

            timings = [
                self._get_timing(func, arg_key, args, kwargs) for func in self._funcs
            ]
            timings = self._refine_timings(timings, args, kwargs)
            self._selection_timings[arg_key] = timings
            write_manifest(
                self._cache_path,
                {"schema": 3, "timings": self._selection_timings},
            )

        return timings

    def _refine_timings(self, timings, args, kwargs):
        """Re-measure near-best candidates before trusting a single round.

        One benchmark round per candidate is noisy enough that candidates within
        a few percent of each other swap order between runs.  Candidates within
        ``REFINE_TOLERANCE`` of the best are therefore timed again for a few
        interleaved rounds, so slow drift affects them alike, and compared by
        their median.
        """
        finite = [timing for timing in timings if not math.isinf(timing)]

        if self._refine_rounds == 0 or not finite:
            return timings

        limit = min(finite) * (1 + REFINE_TOLERANCE)
        contenders = [i for i, timing in enumerate(timings) if timing <= limit]

        if len(contenders) < 2:
            return timings

        samples = {i: [timings[i]] for i in contenders}
        failures = {}

        for round_index in range(self._refine_rounds):
            order = reversed(contenders) if round_index % 2 == 0 else contenders

            for i in order:
                if i in failures:
                    continue

                try:
                    samples[i].append(
                        self._benchmark_candidate(self._funcs[i], args, kwargs)
                    )
                except Exception as exc:  # noqa: BLE001
                    failures[i] = f"{type(exc).__name__}: {exc}"

        refined = list(timings)

        for i, values in samples.items():
            refined[i] = float("inf") if i in failures else statistics.median(values)

        if all(math.isinf(timing) for timing in refined):
            details = "; ".join(
                f"{self._key_ids[i]}: {reason}" for i, reason in failures.items()
            )
            raise RuntimeError(f"All auto-tuning candidates failed: {details}.")

        return refined

    def _benchmark_candidate(self, func, args, kwargs):
        timing = self._benchmark(func, args, kwargs)

        if not math.isfinite(timing) or timing <= 0:
            raise ValueError(f"Invalid benchmark duration: {timing!r}.")

        return timing

    def _get_timing(self, func, arg_key, args, kwargs):
        func_key = self._func_to_key[func]

        data = self._candidate_timings[func_key]

        if arg_key in data and not math.isinf(data[arg_key]):
            return data[arg_key]

        data.pop(arg_key, None)

        cache_path = self._get_func_cache_path(func)

        update_lock = cache_path.with_suffix(".update")

        with cache_lock(update_lock):
            manifest = read_manifest(cache_path) or {}
            data |= dict(manifest.get("timings", {}))

            if arg_key in data and not math.isinf(data[arg_key]):
                return data[arg_key]

            data.pop(arg_key, None)

            failure = None

            try:
                timing = self._benchmark_candidate(func, args, kwargs)
            except Exception as exc:  # noqa: BLE001
                timing = float("inf")
                failure = f"{type(exc).__name__}: {exc}"

            data[arg_key] = timing
            failures = dict((read_manifest(cache_path) or {}).get("failures", {}))

            if failure is not None:
                failures[arg_key] = failure
            else:
                failures.pop(arg_key, None)

            write_manifest(
                cache_path,
                {"schema": 3, "timings": data, "failures": failures},
            )

        return timing

    def _get_func_cache_path(self, func):
        func_key = self._func_to_key[func]
        cache_key = stable_digest({"schema": 3, "candidate_id": func_key})
        cache_path = self._cache_dir / f"{cache_key}.json"

        return cache_path

    def _all_candidates_failed_message(self, arg_key):
        failures = []

        for func, candidate_id in zip(self._funcs, self._key_ids):
            manifest = read_manifest(self._get_func_cache_path(func)) or {}
            reason = dict(manifest.get("failures", {})).get(
                arg_key, "benchmark returned an infinite timing"
            )
            failures.append(f"{candidate_id}: {reason}")

        return "All auto-tuning candidates failed: " + "; ".join(failures)

    @staticmethod
    def _make_arg_key(args, kwargs):
        key_parts = []

        def _make_key(arg):
            if hasattr(arg, "shape") and hasattr(arg, "dtype"):
                return AutoTuner._make_tensor_key(arg)

            return str(arg)

        for arg in args:
            key_parts.append(_make_key(arg))

        for key, arg in sorted(kwargs.items()):
            key_parts.append(f"{key}={_make_key(arg)}")

        arg_key = ", ".join(key_parts)

        return arg_key

    @staticmethod
    def _make_tensor_key(tensor):
        stride = tuple(tensor.stride()) if hasattr(tensor, "stride") else None
        device = str(getattr(tensor, "device", None))

        return (
            f"tensor(shape={tuple(tensor.shape)}, "
            f"stride={stride}, "
            f"dtype={str(tensor.dtype).split('.')[-1]}, "
            f"device={device})"
        )


_AUTO_TUNING_CACHE_DIR = CACHE_DIR / "auto_tuning"


#: Relative distance from the best first-round timing that is re-measured.
REFINE_TOLERANCE = 0.1
#: Extra interleaved rounds are opt-in to avoid increasing first-call latency.
REFINE_ROUNDS = 0
REFINE_ROUNDS_VARIABLE = "NINETOOTHED_AUTOTUNE_REFINE_ROUNDS"


#: Candidates this close to the best are ties, resolved by candidate order.
TIE_TOLERANCE = 0.02


def _select(timings):
    limit = min(timings) * (1 + TIE_TOLERANCE)

    return next(i for i, timing in enumerate(timings) if timing <= limit)


def _refine_rounds():
    rounds = int(os.environ.get(REFINE_ROUNDS_VARIABLE, REFINE_ROUNDS))

    if rounds < 0:
        raise ValueError("Auto-tuning refinement rounds must be non-negative.")

    return rounds


def _default_benchmark(function, args, kwargs):
    from ninetoothed.compiler.benchmark import benchmark_kernel

    return benchmark_kernel(function, args, kwargs)


def _default_cache_namespace():
    try:
        import torch
    except ImportError:
        framework = "python"
    else:
        framework = f"torch_{torch.__version__}"

    return framework


def _candidate_id(key):
    if isinstance(key, (str, int, float, bool, type(None))):
        return str(key)
    return repr(key)
