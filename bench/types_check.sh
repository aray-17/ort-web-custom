#!/bin/bash
# Are src/engine.d.mts and src/engine.mjs the same API?
#
#   bench/types_check.sh [modelDir]
#
# Three checks, because each catches what the others cannot:
#
#   surface   Every export and every engine member, compared against the live objects in both
#             directions. Catches a rename or an addition that tsc is perfectly happy with.
#   use.mts   Every export used the way a consumer would. Catches a declaration that is wrong rather
#             than merely absent.
#   bad.mts   Deliberate misuses, each @ts-expect-error. Catches a declaration that has widened to
#             `any`, since the directive then stops firing and tsc reports it as unused.
#
# TypeScript is not a dependency of this project -- the module is plain ESM and nothing here needs a
# build step -- so tsc is taken from node_modules if present and fetched with npx if not.
set -uo pipefail
cd "$(dirname "$0")/.."

if [ -x node_modules/.bin/tsc ]; then TSC=node_modules/.bin/tsc
elif command -v tsc >/dev/null 2>&1; then TSC=tsc
else TSC="npx -y -p typescript@5 tsc"; fi   # -p: tsc is a bin of the package, not a package itself

FLAGS="--noEmit --strict --target es2022 --module nodenext --moduleResolution nodenext --lib es2022,dom"
rc=0

echo "== surface: declarations against the live module"
THREADS=${THREADS:-2} node bench/types/surface.mjs "${1:-model-gemma-3-270m}" || rc=1

echo
echo "== use.mts: every export, as a consumer would"
$TSC $FLAGS bench/types/use.mts && echo "ok: compiles under --strict" || rc=1

echo
echo "== bad.mts: every misuse is still rejected"
$TSC $FLAGS bench/types/bad.mts && echo "ok: every @ts-expect-error fired" || rc=1

echo
[ $rc -eq 0 ] && echo "types_check: ok" || echo "types_check: FAIL"
exit $rc
