#!/bin/bash
# Usage: BASELINE_VENV=<venv of the reference EMerge> NEW_VENV=<venv of this EMerge> ./run_sweep.sh
# References first: python bench.py <model> ref/<model>.json res=0.2 convergence=0.002 max_steps=12 max_tets=200000
cd "$(dirname "$0")"
mkdir -p sweep ref
for c in 0.02 0.01 0.005 0.0025; do
 for m in post gap filt patch; do
  A="convergence=$c max_steps=12 max_tets=250000"
  source $BASELINE_VENV/bin/activate
  python bench.py $m sweep/${m}__baseline__$c.json $A >/dev/null 2>&1
  source $NEW_VENV/bin/activate
  python bench.py $m sweep/${m}__new__$c.json $A >/dev/null 2>&1
  python bench.py $m sweep/${m}__fixed__$c.json $A growth=0.3 growth_limits='(0.1,1.0)' >/dev/null 2>&1
  python bench.py $m sweep/${m}__res033__$c.json $A res=0.33 >/dev/null 2>&1
  python bench.py $m sweep/${m}__max__$c.json $A indicator="'max'" >/dev/null 2>&1
  echo "$c $m done"
 done
done
echo SWEEP_DONE
