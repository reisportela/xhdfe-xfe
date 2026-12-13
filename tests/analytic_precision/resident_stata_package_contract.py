"""Check the file contract of a local Linux Stata package with native resident bindings."""

import argparse
import os
from pathlib import Path
import re
import stat
import sys


DESCRIPTORS = ("xhdfe.pkg", "xfepout.pkg")
BINDINGS = ("xhdfe_rgpu_binding_abi1.plugin", "xhdfe_rgpu_binding_abi2.plugin")
MEMBER_NAME = re.compile(r"[A-Za-z0-9._-]+")


def _file_problem(info: os.stat_result):
    if not stat.S_ISREG(info.st_mode):
        return "expected a regular file"
    if info.st_size == 0:
        return "empty file"
    return None


def _descriptor_members(path: Path, issues: list[str]):
    members = set()
    try:
        # Guard the descriptor read against links and special files.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8-sig") as descriptor:
            problem = _file_problem(os.fstat(descriptor.fileno()))
            if problem:
                issues.append(f"{path.name}: {problem}")
                return None
            for line_number, line in enumerate(descriptor, 1):
                fields = line.split()
                if not fields or fields[0] not in {"f", "F"}:
                    continue
                if len(fields) != 2 or not MEMBER_NAME.fullmatch(fields[1]) or fields[1] in {".", ".."}:
                    issues.append(f"{path.name}:{line_number}: expected a single safe, flat filename in the f/F directive")
                    continue
                members.add(fields[1])
    except (OSError, UnicodeError) as error:
        issues.append(f"{path.name}: {error}")
        return None
    if not members:
        issues.append(f"{path.name}: no valid f/F file directives")
    return members


def validate_stata_package(directory) -> list[str]:
    """Return the file-contract violations in the supplied package directory."""
    folder = Path(directory)
    if not folder.is_dir():
        return [f"{folder}: expected a Stata package directory"]

    issues = []
    required = set(BINDINGS)
    for name in DESCRIPTORS:
        members = _descriptor_members(folder / name, issues)
        if members is not None:
            required.update(members)
            if name == "xhdfe.pkg":
                issues.extend(f"{name}: missing f/F declaration for {binding}"
                              for binding in BINDINGS if binding not in members)

    for name in sorted(required):
        try:
            problem = _file_problem((folder / name).lstat())
        except OSError as error:
            problem = error.strerror or str(error)
        if problem:
            issues.append(f"{name}: {problem}")
    return issues


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stata_directory", type=Path, help="directory of the local Linux package")
    args = parser.parse_args(argv)
    issues = validate_stata_package(args.stata_directory)
    if issues:
        for issue in issues:
            print(f"FAIL {issue}", file=sys.stderr)
        return 1
    print("PASS Local Linux Stata resident package file contract")
    return 0


if __name__ == "__main__":
    sys.exit(main())
