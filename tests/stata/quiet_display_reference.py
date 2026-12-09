#!/usr/bin/env python3
"""The reference package of the D1 contract (tests/stata/quiet_display_contract.sh), made from the package under test.

The contract compares a package's quiet display (the default since 2.39.0) with the display through Stata's
coefficient table: its reference legs (R) must load the table program. Since the D1 is the default, the reference is
the package under test itself with the D1 off by default, in one line of xhdfe.ado: in the display program's
condition for the quiet route, `"`quietdisplay'" != "off"` becomes `"`quietdisplay'" == "on"`, so a fit without
quietdisplay() runs ereturn display. Every other byte is the package's (xhdfe.ado elsewhere, xhdfe.sthlp, xhdfe_p.ado,
xhdfe_estat.ado, xhdfe.plugin), so the r(), e() and s() of both sides come from the same code. Checked: the text
occurs exactly once in the package's ado, and the two ados differ in that one line alone. The reference is a test
artefact, never a distributed package.

    python3 -I -B quiet_display_reference.py <package stata dir> <new reference dir>

Prints the changed line and the SHA-256 of the five files; exit 0 only when every check holds. (2.40.0, 7 December
2026: the coordinator's decision to version the reference's generator beside the contract.)
"""
import hashlib
import os
from pathlib import Path
import sys

FILES = ("xhdfe.ado", "xhdfe.sthlp", "xhdfe_p.ado", "xhdfe_estat.ado", "xhdfe.plugin")
OLD = '"`quietdisplay\'" != "off"'
NEW = '"`quietdisplay\'" == "on"'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    package, out = Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve()
    if out.exists() or out.is_symlink():
        raise SystemExit(f"The reference folder must be new: {out}")
    data = {name: (package / name).read_bytes() for name in FILES}
    text = data["xhdfe.ado"].decode("utf-8")
    if text.count(OLD) != 1:
        raise SystemExit(f"The quiet route's condition occurs {text.count(OLD)} times in the ado (it must be 1)")
    reference = text.replace(OLD, NEW)
    before, after = text.split("\n"), reference.split("\n")
    changed = [i + 1 for i, (a, b) in enumerate(zip(before, after)) if a != b]
    if len(before) != len(after) or len(changed) != 1:
        raise SystemExit(f"The two ados differ in more than one line: {changed}")
    data["xhdfe.ado"] = reference.encode("utf-8")
    out.mkdir(mode=0o700)
    for name in FILES:
        with (out / name).open("xb") as handle:
            handle.write(data[name])
        os.chmod(out / name, 0o755 if name.endswith(".plugin") else 0o644)
        if sha((out / name).read_bytes()) != sha(data[name]):
            raise SystemExit(f"Copy differs: {name}")
    line = changed[0]
    print(f"QD_REFERENCE line {line}: {before[line - 1].strip()} -> {after[line - 1].strip()}")
    for name in FILES:
        print(f"QD_REFERENCE {sha((out / name).read_bytes())} {name}")
    print("QD_REFERENCE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
