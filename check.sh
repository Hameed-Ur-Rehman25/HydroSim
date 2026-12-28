#!/bin/sh
# Checks the solver. Run with "make check".
d=$(mktemp -d); trap 'rm -rf "$d"' EXIT
run() { mpirun -np "$1" ./hydro "$2" "$3" "$4" "$5" "$6"; }
fail() { echo "FAIL: $1"; exit 1; }

# 1. Same answer however the work is split. BALANCE=1 moves rows at every chance.
for s in street dam river flat; do
  run 1 64 400 1 $s "$d/a" >/dev/null && BALANCE=1 run 4 64 400 2 $s "$d/b" >"$d/r" || fail "$s did not run"
  cmp "$d/a" "$d/b" || fail "$s: serial and parallel differ"
  grep -qi -e nan -e inf "$d/a" && fail "$s: NaN"
  grep -q "rank: 16 16 16 16" "$d/r" && fail "$s: load balancing moved no rows"
  echo "PASS: $s, serial and parallel results are identical ($(head -1 "$d/r"))"
done

# 2. Still water around an island stays still.
run 4 64 1000 1 lake "$d/l" >/dev/null || fail "lake did not run"
awk 'NR>1{u=$2*$2+$3*$3; if(u>m)m=u} END{m=sqrt(m); printf "lake: largest speed %g m/s\n",m; exit !(NR>1 && m<1e-6)}' "$d/l" || fail "lake moves"
echo "PASS: lake at rest stays at rest"

# 3. Flat dam break, 2 m into 1 m: exact middle depth is 1.4536 m, and no water is lost.
run 4 128 200 1 flat "$d/f" | grep RESULT > "$d/r" || fail "flat did not run"
awk -v n=128 'NR==2+64*n+70{printf "dam break: depth %.4f m, exact 1.4536 m\n",$1; d=$1-1.4536; ok=(d*d<0.0001)} END{exit !ok}' "$d/f" || fail "dam break depth"
sed 's/.*mass0=\([^ ]*\) mass1=\(.*\)/\1 \2/' "$d/r" | awk '{d=$1-$2; exit !(d*d<1e-8)}' || fail "water not conserved"
echo "PASS: dam break matches the exact solution, water conserved"
