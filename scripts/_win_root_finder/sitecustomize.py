"""Fallback sys.meta_path finder when os.listdir(REPO_ROOT) fails with WinError 32 (e.g. WinBtrfs)."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import sys


class _NsLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        pass


class _DirectRootFinder:
    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)
        self._root_low = self.root.lower().rstrip("\\/") + os.sep

    def _in_repo(self, p: str) -> bool:
        ap = os.path.abspath(p).lower()
        return ap == self._root_low[:-1] or ap.startswith(self._root_low)

    def find_spec(self, fullname: str, path=None, target=None):
        if path is not None:
            leaf = fullname.rsplit(".", 1)[-1]
            for base in path:
                if not self._in_repo(str(base)):
                    continue
                py = os.path.join(base, leaf + ".py")
                if os.path.isfile(py):
                    return importlib.util.spec_from_file_location(fullname, py)
                init = os.path.join(base, leaf, "__init__.py")
                if os.path.isfile(init):
                    return importlib.util.spec_from_file_location(
                        fullname, init, submodule_search_locations=[os.path.join(base, leaf)]
                    )
                sub = os.path.join(base, leaf)
                if os.path.isdir(sub):
                    spec = importlib.machinery.ModuleSpec(fullname, _NsLoader(), is_package=True)
                    spec.submodule_search_locations = [sub]
                    return spec
            return None
        if "." in fullname or fullname in sys.stdlib_module_names:
            return None
        py = os.path.join(self.root, fullname + ".py")
        if os.path.isfile(py):
            return importlib.util.spec_from_file_location(fullname, py)
        init = os.path.join(self.root, fullname, "__init__.py")
        if os.path.isfile(init):
            return importlib.util.spec_from_file_location(
                fullname,
                init,
                submodule_search_locations=[os.path.join(self.root, fullname)],
            )
        pkg = os.path.join(self.root, fullname)
        if os.path.isdir(pkg):
            spec = importlib.machinery.ModuleSpec(fullname, _NsLoader(), is_package=True)
            spec.submodule_search_locations = [pkg]
            return spec
        return None


def install(root: str | None = None) -> None:
    target = os.path.abspath(root or str(Path(__file__).resolve().parents[2]))
    try:
        os.listdir(target)
        return
    except OSError:
        pass
    if not any(isinstance(f, _DirectRootFinder) and getattr(f, "root", None) == target for f in sys.meta_path):
        sys.meta_path.insert(0, _DirectRootFinder(target))


install()
