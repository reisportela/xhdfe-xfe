"""Compare the text dumps of two packages, the later one with the changes after the earlier one switched off.

Used by slope_team_indexers_contract.sh, cluster_shared_passes_contract.sh and dof_team_contract.sh (24dec2026); see
later_switches.sh. Each line of a dump is "<fit> <result> [<index>...] <value>", numbers in %21x.
usage: later_compare.py <later dump> <earlier dump>

- A result that no fit of the earlier dump has is an addition: listed, not compared. One that the later dump lacks fails.
- When the catalogues of settings differ (rows of e(opt_tuning)), the e(opt_*) macros and matrices are left out of both.
- e(version) is the package's identity; e(cmdline) begins with the command's name since 2.44.
- Everything else must be equal bit for bit, or be the rounding of another build. The two packages are compiled from
  different sources, and gcc orders and fuses the same sums differently when the code around them changes (with clang and
  equal flags the same fits give equal bits). Rounding is 1e-11 of the largest element for a matrix, 1e-11*max(1, |value|)
  for a scalar, 25% for the condition numbers of MLSMR and the absolute residual where it stopped, 0.2% for its
  iterations, and it is counted and listed.
"""
import re
import sys

NUMBER = re.compile(r"([+-])([0-9a-f])\.([0-9a-f]+)X([+-])([0-9a-f]+)")


def number(text):
    m = NUMBER.fullmatch(text)
    return float.fromhex(f"{m[1]}0x{m[2]}.{m[3]}p{m[4]}{int(m[5], 16)}") if m else None


def read(path):
    out = {}
    for line in open(path, errors="surrogateescape"):
        line = line.rstrip("\n")
        head, _, last = line.rpartition(" ")
        if number(last) is None:
            parts = line.split(" ", 2)
            head, last = " ".join(parts[:2]), parts[2] if len(parts) > 2 else ""
        out[head] = last
    return out


def name(key):
    return re.sub(r"\[.*", "", (key.split() + [""])[1])


def bare(result):
    return re.sub(r"^[smM]:", "", result)


def compare(later, earlier):
    """(failures, results within rounding, additions, whether the catalogues of settings differ, results compared)"""
    rows = [{k: v for k, v in d.items() if name(k) == "M:opt_tuning" and "[" not in k} for d in (later, earlier)]
    other = rows[0] != rows[1]
    known = {name(k) for k in earlier}
    added = sorted({name(k) for k in later} - known)

    def kept(d):
        return {k: v for k, v in d.items() if name(k) in known and bare(name(k)) != "version"
                and not (other and re.match(r"[mM]:opt_", name(k)))}

    a, b = kept(later), kept(earlier)
    failures = [f"{k}: only in the {who} dump" for x, y, who in ((a, b, "later"), (b, a, "earlier")) for k in x
                if k not in y]
    largest = {}
    for k, v in b.items():
        x = number(v)
        if x is not None:
            group = (k.split()[0], name(k))
            largest[group] = max(largest.get(group, 0.0), abs(x))
    rounding = set()
    for k in a:
        if k not in b or a[k] == b[k]:
            continue
        x, y, result = number(a[k]), number(b[k]), bare(name(k))
        if result == "cmdline" and a[k].removeprefix("xhdfe ") == b[k].removeprefix("xhdfe "):
            continue
        if x is None or y is None:
            failures.append(f"{k}: {a[k][:80]} / {b[k][:80]}")
            continue
        if result.startswith("krylov_max_cond") or result == "abs_residual":
            allowed = 0.25 * abs(y)
        elif result in ("iterations", "ic"):
            allowed = 0.002 * abs(y)
        elif name(k).startswith("M:") or result in ("b", "V"):
            allowed = 1e-11 * largest[k.split()[0], name(k)]
        else:
            allowed = 1e-11 * max(1.0, abs(y))
        if abs(x - y) <= allowed:
            rounding.add(k)
        else:
            failures.append(f"{k}: {x!r} / {y!r}")
    return failures, rounding, added, other, len(a)


def main():
    failures, rounding, added, other, count = compare(read(sys.argv[1]), read(sys.argv[2]))
    if not count:
        failures.append("nothing compared")
    print(f"compared {count} results: {count - len(rounding) - len(failures)} equal, {len(rounding)} within the "
          f"rounding of another build ({', '.join(sorted({bare(name(k)) for k in rounding})) or 'none'}); not in the "
          f"earlier package: {', '.join(bare(a) for a in added) or 'none'}"
          f"{'; e(opt_*) left out, another catalogue of settings' if other else ''}")
    for f in failures[:20]:
        print("DIFF", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
