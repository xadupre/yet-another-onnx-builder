"""Observes Triton launches and their Python source in the current thread."""

import importlib
import importlib.util
import os
import sys
import threading
import warnings
from collections.abc import Callable, Mapping
from types import FrameType
from typing import Any

_MISSING = object()


class TritonLaunchObserver:
    """Records provenance while preserving existing Triton launch hooks."""

    def __init__(self, record: Callable[[dict[str, Any], tuple[Any, ...]], None]) -> None:
        self.record = record
        self.thread = threading.get_ident()
        self.kernel_type: Any = None
        self.hook_chain: Any = None
        self.hook_owner: Any = None
        self.previous_hook: Any = None
        self.previous_descriptor: Any = _MISSING
        self.installed_hook: Any = None
        self.callback = self._on_launch

    def start(self) -> str:
        """Installs a composable launch hook when Triton supports one."""
        if importlib.util.find_spec("triton") is None:
            return "not_installed"
        triton = importlib.import_module("triton")
        compiler = importlib.import_module("triton.compiler.compiler")
        self.kernel_type = getattr(compiler, "CompiledKernel", None)
        if self.kernel_type is None:
            return "unsupported"
        runtime = getattr(getattr(triton, "knobs", None), "runtime", None)
        if runtime is not None and hasattr(runtime, "launch_enter_hook"):
            owner = runtime
        elif hasattr(self.kernel_type, "launch_enter_hook"):
            owner = self.kernel_type
        else:
            return "unsupported"
        previous = owner.launch_enter_hook
        if callable(getattr(previous, "add", None)) and callable(
            getattr(previous, "remove", None)
        ):
            previous.add(self.callback)
            self.hook_chain = previous
            return "launch_hook"
        if previous is not None and not callable(previous):
            return "unsupported"

        def chained(metadata):
            if previous is not None:
                previous(metadata)
            self.callback(metadata)

        self.hook_owner = owner
        self.previous_hook = previous
        self.installed_hook = chained
        if isinstance(owner, type):
            hook_name = "launch_enter_hook"
            self.previous_descriptor = owner.__dict__.get(hook_name, _MISSING)
            setattr(owner, hook_name, staticmethod(chained))
        else:
            owner.launch_enter_hook = chained
        return "launch_hook"

    def close(self) -> None:
        """Removes only this observer's hook, preserving hooks installed by others."""
        if self.hook_chain is not None:
            self.hook_chain.remove(self.callback)
            self.hook_chain = None
        if self.hook_owner is None:
            return
        owner = self.hook_owner
        if owner.launch_enter_hook is self.installed_hook:
            if isinstance(owner, type):
                hook_name = "launch_enter_hook"
                if self.previous_descriptor is _MISSING:
                    delattr(owner, hook_name)
                else:
                    setattr(owner, hook_name, self.previous_descriptor)
            else:
                owner.launch_enter_hook = self.previous_hook
        else:
            warnings.warn(
                "The Triton launch hook changed during architecture capture; "
                "the replacement was left untouched.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.hook_owner = None

    def _on_launch(self, metadata: Any) -> None:
        """Finds the exact compiled kernel in the launch's Python call stack."""
        if threading.get_ident() != self.thread:
            return
        data = getattr(metadata, "data", metadata)
        data = data if isinstance(data, dict) else {}
        function = data.get("function")
        name = data.get("name")
        frame: FrameType | None = sys._getframe(1)
        kernel = None
        args: tuple[Any, ...] = ()
        while frame is not None:
            local = frame.f_locals
            for candidate in (local.get("kernel"), local.get("self")):
                if not isinstance(candidate, self.kernel_type):
                    continue
                matches_function = function is not None and candidate.function == function
                matches_name = function is None and name is not None and candidate.name == name
                if matches_function or matches_name:
                    kernel = candidate
                    bound = local.get("bound_args", local.get("args", ()))
                    if isinstance(bound, Mapping):
                        args = tuple(bound.values())
                    elif isinstance(bound, (tuple, list)):
                        args = tuple(bound)
                    break
            if kernel is not None:
                break
            frame = frame.f_back

        source = getattr(kernel, "src", None)
        jit = getattr(source, "fn", None)
        python_function = getattr(jit, "fn", None)
        code = getattr(python_function, "__code__", None)
        filename = getattr(jit, "file_name", None) or getattr(code, "co_filename", None)
        if filename is None:
            filename = getattr(source, "path", None)
        if isinstance(filename, os.PathLike):
            filename = os.fspath(filename)
        if not isinstance(filename, str):
            filename = None
        module = getattr(jit, "module", None) or getattr(python_function, "__module__", None)
        qualname = getattr(python_function, "__qualname__", None)
        qualified = f"{module}.{qualname}" if module and qualname else None
        line = getattr(jit, "def_file_line_number", None) or getattr(code, "co_firstlineno", None)
        text = getattr(jit, "src", None)
        if not isinstance(text, str):
            text = None
        self.record(
            {
                "name": getattr(kernel, "name", None) or name,
                "function": qualified,
                "file": filename,
                "line": line,
                "source": text,
                "source_available": text is not None,
            },
            args,
        )
