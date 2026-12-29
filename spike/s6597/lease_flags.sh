# lease_flags.sh, sourced by watch.sh and id6597.sh: an `agp mine` lease line's flag column, never its purpose.
# agp's lease_line prints "<id> <user> <parts> <age>[ / -t <t>]  ends <time>  [<flags>] <purpose>", the flags
# (YIELD, CPU, adopted, KICKED) only when there are any; a purpose may itself name YIELD (trace6597.sh's said "stops
# between runs on YIELD", 12-30 21:55Z), so a grep of the whole line reads it as a flag.
lease_flags() {  # LINE: the flags ("YIELD,CPU", ...), "" with none
  awk '{i = index($0, " ends "); if (!i) exit; s = substr($0, i + 6)
    if (match(s, /^([^ ]+ [^ ]+|[?])  \[(YIELD|CPU|adopted|KICKED)(,(YIELD|CPU|adopted|KICKED))*\] /)) {
      t = substr(s, 1, RLENGTH); sub(/^[^[]*\[/, "", t); sub(/\] $/, "", t); print t }
    exit}' <<< "$1"
}
yield_flag() {  # LINE: 0 when its flag column holds YIELD
  [[ ",$(lease_flags "$1")," == *,YIELD,* ]]
}
