"""Compare Stata cluster sums, including the actual route, against frozen 5C."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
DO = Path(__file__).with_suffix(".do")
STATA = "/usr/local/stata/stata-mp"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def plan():
    cases = []
    for group in ("dense", "sparse"):
        for width in range(9, 17):
            cases.extend((group + str(width), arm, width, group) for arm in ("on", "off", "default"))
        cases.extend(("session" + group, arm, 11, group)
                     for arm in ("globalon", "globaloff", "compat", "silent"))
    controls = {"ordered": (11, "ordered"), "shuffled": (11, "shuffled"), "full": (11, "full"),
                "narrow": (8, None), "wider": (17, None), "fast": (11, None), "multi": (11, None)}
    for weight in ("aw", "fw", "pw", "iw"):
        controls[weight] = controls[weight + "unit"] = (11, None)
    controls["range"] = (9, "dense")
    for tag, (width, group) in controls.items():
        cases.extend((tag, arm, width, group) for arm in ("on", "off"))
    return cases


def profiles(stderr):
    calls = []
    for line in stderr.splitlines():
        if line.startswith("plugin_profile label=select_observations "):
            calls.append([])
        if line.startswith("cpu_profile label=cluster_wide_sum "):
            require(calls, "sum before selection")
            calls[-1].append(dict(re.findall(r"(\w+)=([^ ]+)", line)))
    return calls


def verify_route(tag, arm, width, group, state, records, candidate):
    name = f"{tag}/{arm}"
    enabled = arm not in ("off", "globaloff")
    active = candidate and group is not None
    expected = "absent"
    if arm not in ("default", "compat", "silent"):
        expected = "not_read"
        if active or tag == "narrow":
            expected = "used" if enabled and tag != "range" else "consulted"
    require(state == expected, f"{name} outcome {state}, expected {expected}")
    require(len(records) == int(active and arm != "silent"), f"{name} unexpected profile count")
    if not records:
        return
    row = records[0]
    sparse = group in ("sparse", "ordered")
    ordered = group not in ("shuffled", "sparse")
    slots = 512 if sparse or group == "full" else 1023
    fields = dict(used=int(enabled and tag != "range"), path="fixed" if enabled else "eigen",
                  columns=width, groups=512, slots=slots, sparse=int(sparse), ordered=int(ordered),
                  order="first" if sparse else "id", reason="not_accepted" if tag == "range" else "none")
    for key, value in fields.items():
        require(row.get(key) == str(value), f"{name} {key}={row.get(key)} expected {value}")
    require(math.isfinite(float(row["ms"])) and float(row["ms"]) > 0, f"{name} invalid time")


def run(package, folder, candidate):
    folder.mkdir()
    plugin = package / "xhdfe.plugin"
    digest = hashlib.sha256(plugin.read_bytes()).hexdigest()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("XHDFE_", "OMP_", "GOMP_", "KMP_"))}
    # Compatibility mode must ignore this process setting for cluster_fixed_sum.
    env.update(XHDFE_CLUSTER_FIXED_SUM="0", OMP_DYNAMIC="FALSE", TMPDIR=str(folder), STATATMP=str(folder))
    result = subprocess.run([STATA, "-q", "-b", "do", str(DO), str(package)], cwd=folder, env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True, errors="replace")
    require(result.returncode == 0, f"Stata exited {result.returncode}")
    require(hashlib.sha256(plugin.read_bytes()).hexdigest() == digest, "plugin changed")
    logs = list(folder.glob("*.log"))
    require(len(logs) == 1, f"{folder.name} expected one log, found {len(logs)}")
    log = logs[0].read_text(errors="replace")
    errors = re.findall(r"(?m)^r\([0-9]+\);", log)
    require(not errors and log.count("N9 PASS\n") == 1, f"{folder.name} incomplete, Stata errors {errors}")
    states = re.findall(r"(?m)^N9 (\w+) (\w+) (\w+)$", log)
    cases = plan()
    require([(tag, arm) for tag, arm, _ in states] == [case[:2] for case in cases], "fit sequence")
    calls = iter(profiles(result.stderr))
    estimates = {}
    with (folder / "profiles.txt").open("x") as receipt:
        print(f"plugin={plugin} sha256={digest}", file=receipt)
        for (tag, arm, width, group), (_, _, state) in zip(cases, states):
            records = [] if arm == "silent" else next(calls)
            verify_route(tag, arm, width, group, state, records, candidate)
            print(tag, arm, state, *records, file=receipt)
            words = (folder / f"{tag}_{arm}.words").read_text().split()
            require(len(words) == width + width**2 + 21, f"{tag}/{arm} incomplete estimates")
            require(all(re.fullmatch(r"[+-][0-9a-fA-F]\.[0-9a-fA-F]{13}[xX][+-][0-9a-fA-F]{3}|\.[a-z]?", word)
                        for word in words), f"{tag}/{arm} invalid hexadecimal word")
            require(not any(word.startswith(".") for word in words[:width + width**2]),
                    f"{tag}/{arm} missing coefficient or covariance")
            estimates[tag, arm] = words
        require(next(calls, None) is None, "additional calls")
    print(f"{folder.name} fits={len(estimates)} plugin={plugin} sha256={digest}")
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=ROOT / "build/vaga5C/stata")
    parser.add_argument("--candidate", type=Path, default=ROOT / "stata")
    args = parser.parse_args()
    out, base, candidate = (path.resolve() for path in (args.output, args.base, args.candidate))
    require(all(ROOT in path.parents for path in (out, base, candidate)), "paths outside checkout")
    require(base != candidate, "distinct packages required")
    out.mkdir(parents=True, exist_ok=False)
    frozen = run(base, out / "base", False)
    test = run(candidate, out / "candidate", True)
    for (tag, arm), words in test.items():
        require(words == frozen[tag, arm] == frozen[tag, "on" if (tag, "on") in frozen else "globalon"],
                f"{tag}/{arm} differing estimates")
    print(f"N9 PASS fits={len(test)} differences=0")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, StopIteration) as error:
        sys.exit(f"N9 FAIL {error}")
