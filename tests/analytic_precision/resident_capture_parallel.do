* Synthetic qualification of the Stata frame reader on the resident H100 route.
version 18.0
clear all
set more off
args package python legacy_binding
adopath ++ "`package'"
python set exec "`python'"

quietly set obs 524309
quietly generate long row_id = _n
quietly generate byte z_byte = mod(_n, 228) - 127
quietly generate int z_int = mod(17 * _n, 65508) - 32767
quietly generate long z_long = mod(7919 * _n, 2000000000) - 1000000000
quietly generate float z_float = sin(_n / 7)
quietly generate double z_double = cos(_n / 19)
foreach name in z_byte z_int z_long z_float z_double {
    quietly replace `name' = . in 1
    local row 2
    foreach code in `c(alpha)' {
        quietly replace `name' = .`code' in `row'
        local ++row
    }
    quietly replace `name' = .z in 16384
    quietly replace `name' = .a in 16385
    quietly replace `name' = . in l
}
quietly generate double signed_zero = -0
quietly generate long firm = mod(_n, 97)
quietly generate double x = cos(_n / 13)
quietly generate double y = .7 * x + firm / 30 + sin(_n / 17)
local mixed z_byte z_int z_long z_float z_double signed_zero

_xhdfe_rgpu_load
python:
import os
from pathlib import Path
import numpy as np
import cupy as cp
from sfi import BreakError, Data, Macro
import xhdfe_rgpu_bridge as bridge
upload = bridge._sibling("xhdfe_rgpu_upload")
binding = bridge._sibling("xhdfe_rgpu_binding")
legacy_path = Macro.getLocal("legacy_binding")
if legacy_path:
    binding._CAPTURE_BINARY = Path(legacy_path)

def snapshot_bits():
    snapshot = upload.current()
    assert snapshot is not None and not snapshot.host.flags.writeable
    bits = snapshot.host.view(np.uint64)
    assert snapshot.values.device.compute_capability == "90"
    for first in range(0, bits.shape[1], 131072):
        stop = min(first + 131072, bits.shape[1])
        live = np.asarray(Data.get(snapshot.names, obs=range(first, stop), missingval=np.nan),
                          dtype=np.float64).T.view(np.uint64)
        np.testing.assert_array_equal(bits[:, first:stop], live)
        device = cp.asnumpy(snapshot.values[:, first:stop]).view(np.uint64)
        np.testing.assert_array_equal(bits[:, first:stop], device)
    return bits
end

if ("`legacy_binding'" != "") {
    quietly xhdfeupload `mixed'
    assert r(capture_threads) == 1 & "`r(upload_reader)'" == "native"
    python: assert snapshot_bits().size > 0
    quietly xhdfeupload, clear
    display "XHDFE_CAPTURE_LEGACY_ABI_PASS"
    exit
}

quietly datasignature
local unlinked_signature `r(datasignature)'

* Exercise the ordinary command with Stata's initial processor setting.
local startup_processors = c(processors)
assert `startup_processors' > 1
quietly xhdfeupload `mixed'
assert r(capture_threads) > 1 & r(capture_threads) <= `startup_processors'
assert "`r(upload_reader)'" == "native"
local default_workers = r(capture_threads)
python: default_capture_bits = snapshot_bits().copy()
display "XHDFE_CAPTURE_DEFAULT_TEAM `default_workers' PASS"

set processors 1
quietly xhdfeupload `mixed'
assert r(capture_threads) == 1 & "`r(upload_reader)'" == "native"
python:
serial = snapshot_bits().copy()
np.testing.assert_array_equal(serial, default_capture_bits)
del default_capture_bits
assert np.all(serial[:5, :27] == 0x7ff8000000000000)
assert np.all(serial[5] == 0x8000000000000000)
end

foreach team in 2 4 16 {
    set processors `team'
    quietly xhdfeupload `mixed'
    assert r(capture_threads) == `team' & "`r(upload_reader)'" == "native"
    python: np.testing.assert_array_equal(snapshot_bits(), serial)
    display "XHDFE_CAPTURE_TEAM `team' PASS"
}

python: os.environ["XHDFE_PARALLEL_READ"] = "0"
quietly xhdfeupload `mixed'
assert r(capture_threads) == 1 & "`r(upload_reader)'" == "native"
python: np.testing.assert_array_equal(snapshot_bits(), serial)
python: del os.environ["XHDFE_PARALLEL_READ"]
quietly datasignature
assert "`r(datasignature)'" == "`unlinked_signature'"

quietly frame put row_id z_float, into(linked)
quietly frlink 1:1 row_id, frame(linked) generate(link_id)
quietly fralias add alias_float = z_float, from(link_id)
quietly xhdfeupload z_double alias_float z_long z_int z_byte signed_zero
assert r(capture_threads) == 1 & "`r(upload_reader)'" == "native"
python: np.testing.assert_array_equal(snapshot_bits(), serial[[4, 3, 2, 1, 0, 5]])
display "XHDFE_CAPTURE_ALIAS_SERIAL_PASS"

quietly regress y x
matrix previous_b = e(b)
python:
old_capture = binding.capture_frame_parallel
previous = upload.current()
def inject_break(names, host, program, requested):
    host[0, 0] = 1
    raise BreakError("injected after a partial native capture")
binding.capture_frame_parallel = inject_break
end
capture quietly xhdfeupload y x firm z_long
assert _rc == 1
python: assert upload.current() is previous
assert mreldif(e(b), previous_b) == 0
quietly xhdfeupload, status
assert r(capture_threads) == 1
python: binding.capture_frame_parallel = old_capture

quietly xhdfeupload y x firm z_long
assert r(capture_threads) == 16 & "`r(upload_reader)'" == "native"
quietly xhdfe y x, absorb(firm) vce(robust)
assert e(gpu_used) == 1 & "`e(upload_route)'" == "resident" & e(N) == _N
assert e(sample)
matrix resident_b = e(b)
matrix resident_V = e(V)
predict double resident_xb if e(sample), xb
assert !missing(resident_xb)
quietly xhdfeupload, clear
assert r(capture_threads) == 0 & r(active) == 0
quietly xhdfe y x, absorb(firm) vce(robust) gpubackend(cpu)
assert mreldif(e(b), resident_b) < 1e-9
assert mreldif(e(V), resident_V) < 1e-8

frame create small
frame change small
quietly set obs 71
quietly generate double value = _n / 3
quietly xhdfeupload value
assert r(capture_threads) == 1 & r(N) == _N
python: assert snapshot_bits().size > 0
quietly xhdfeupload, clear
display "XHDFE_CAPTURE_PARALLEL_H100_PASS"
