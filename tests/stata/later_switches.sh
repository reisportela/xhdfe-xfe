# Sourced by the contracts of this folder that compare the package with an earlier one bit for bit (24dec2026); the
# counterpart of tests/later_switches.py.
#
# The changes after 2.43.0 give another route or other last digits on purpose, and each has its own test. The legs of
# those contracts run with them off, so that a difference from the earlier package is one that nobody meant. A later
# package also posts more results and has a longer catalogue of settings; later_compare.py (text dumps) and
# later_additions.do (datasets) leave those out and list them, never what the earlier package posts and the later lacks.

# later_off <package stata dir>: "<setting>(off)" for every one of those changes that this package has.
later_off() {
  local name list=""
  for name in comparable_full_scope savefe_projection_first slow_sweep_retry weighted_sweep_finish \
              reduced_pcg_weights reduced_pcg_joint_null reduced_pcg_fixed_loops reduced_pcg_joint_blocks \
              reduced_pcg_narrow fused_passes cuda_finish; do
    grep -q "\"$name\"" "$1/_xhdfe_optsettings.ado" 2>/dev/null && list="$list $name(off)"
  done
  echo "${list# }"
}

# later_header: standard input, what the reference displays, with "Absorbing <n> HDFE group(s)", the header of the packages
# before 27dec2026, as it is written since: group after 1 and groups otherwise, the F statistic that may follow it on the
# line still in its column.
later_header() {
  LC_ALL=C sed -E \
    -e 's/^(Absorbing 1 HDFE group)\(s\)$/\1/' -e 's/^(Absorbing 1 HDFE group)\(s\)( +F\()/\1   \2/' \
    -e 's/^(Absorbing [0-9]+ HDFE group)\(s\)$/\1s/' -e 's/^(Absorbing [0-9]+ HDFE group)\(s\)( +F\()/\1s  \2/'
}

# later_messages: standard input without the line "(xhdfe performance: ...)", its continuation lines included, which
# xhdfe displays since 2.44.
later_messages() {
  LC_ALL=C awk '/^\(xhdfe performance: / { skip = 1; next } skip && /^> / { next } { skip = 0; print }'
}
