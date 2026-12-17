"""Load the session bridge from the selected Stata package."""

import importlib.util
from pathlib import Path
import sys

from sfi import Macro


def _load_snapshot_bridge():
    name = "xhdfe_rgpu_bridge"
    stata_dir = Path(Macro.getLocal("rgpu_ado_file")).expanduser().resolve(strict=True).parent
    loader = Path(Macro.getLocal("rgpu_loader_file")).expanduser().resolve(strict=True)
    python_dirs = {stata_dir}
    if stata_dir.name == "x":
        python_dirs.add(stata_dir.parent / "py")
    if loader.name != "xhdfe_rgpu_loader.py" or loader.parent not in python_dirs:
        raise RuntimeError("The resident Python loader is outside the selected Stata package.")
    path = loader.with_name(name + ".py").resolve(strict=True)
    if path.parent != loader.parent:
        raise RuntimeError("The resident Python bridge is outside the selected Stata package.")

    module = sys.modules.get(name)
    if module is not None:
        current = Path(module.__file__).resolve()
        if current != path or getattr(module, "_RGPU_STATA_DIR", current.parent) != stata_dir:
            raise RuntimeError("A different xhdfe resident package is already loaded. Use a fresh Stata session.")
        return

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module._RGPU_STATA_DIR = stata_dir
    sys.modules[name] = module
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    finally:
        sys.dont_write_bytecode = old_bytecode


_load_snapshot_bridge()
