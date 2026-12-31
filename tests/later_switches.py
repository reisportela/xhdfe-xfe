"""The switches of 23 to 25 December 2026, for the contracts that compare bits with an older module.

Such a contract shows that one change kept every bit of a frozen module. The changes below came later and give another
route, other last digits or another line of the trace on purpose; each has its own test, named beside it. The arms
compared with a frozen module therefore run with them off (a module that does not know a switch ignores it), and the
checks of the default keep the default."""

LATER = {f"XHDFE_{name}": "0" for name in (
    "SAVEFE_PROJECTION_FIRST",   # savefe_tier_effects_contract.py
    "SLOW_SWEEP_RETRY",          # slow_sweep_retry_contract.py
    "WEIGHTED_SWEEP_FINISH",     # weighted_sweep_finish_contract.py
    "REDUCED_PCG_WEIGHTS",       # reduced_pcg_weights_contract.py
    "REDUCED_PCG_JOINT_NULL",    # reduced_pcg_null_loops_contract.py
    "REDUCED_PCG_FIXED_LOOPS",   # reduced_pcg_null_loops_contract.py
    "REDUCED_PCG_JOINT_BLOCKS",  # reduced_pcg_short_unit.cpp and reduced_pcg_border_unit.cpp
    "REDUCED_PCG_NARROW",        # reduced_pcg_null_loops_contract.py
    "FUSED_PASSES",              # fused_passes_contract.py
    "CUDA_FINISH",               # cuda_finish_contract.py
    "PARTIAL_OUT_FINISH",        # partial_out_finish_contract.py
)}
