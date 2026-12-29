# lease_flags.sh, sourced by watch.sh and id6597.sh: whether `agp mine` flags a lease YIELD, read from what agp prints
# for it alone, never from its purpose. agp's lease_line prints "<id> <user> <parts> <age>[ / -t <t>]  ends <time>
# [<flags>] <purpose>", the flags (YIELD, CPU, adopted, KICKED) only when there are any, then, under a lease to yield,
# "    YIELD: <why> -> release at the next safe point", then its GPUs' lines. A purpose may itself name YIELD
# (trace6597.sh's said "stops between runs on YIELD", 12-30 21:55Z), so a grep of the whole line reads it as a flag.
lease_flags() {  # LINE: the flags of a lease line ("YIELD,CPU", ...), "" with none
  awk '{i = index($0, " ends "); if (!i) exit; s = substr($0, i + 6)
    if (match(s, /^([^ ]+ [^ ]+|[?])  \[(YIELD|CPU|adopted|KICKED)(,(YIELD|CPU|adopted|KICKED))*\] /)) {
      t = substr(s, 1, RLENGTH); sub(/^[^[]*\[/, "", t); sub(/\] $/, "", t); print t }
    exit}' <<< "$1"
}
lease_block() {  # MINE LEASE: LEASE's line in `agp mine` output MINE and the indented lines agp prints under it
  awk -v L="$2" '$1 == L {on = 1; print; next} on && /^    / {print; next} {on = 0}' <<< "$1"
}
yield_flag() {  # BLOCK (lease_block's): 0 when its flag column holds YIELD, or agp's own YIELD line is under it (a
  # backup should agp add a flag word the column's pattern does not know)
  [[ ",$(lease_flags "$(head -1 <<< "$1")")," == *,YIELD,* ]] && return 0
  grep -qE '^    YIELD: .* -> release at the next safe point$' <<< "$1"
}
