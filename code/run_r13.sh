#!/bin/bash
# R13 fine-tuning jobs: 3 models x 2 budgets x 2 arms x 5 folds, 4 in parallel on CPU (GPU busy with other projects)
cd "$(dirname "$0")"
PY=.venv_mps/bin/python
jobs=()
for b in 5 20; do for arm in T S; do for m in prismr+paug resnet18 resnet18+paug; do for f in 0 1 2 3 4; do
  out="r13/ft/${m}_f${f}_b${b}_${arm}.npz"; [ -f "$out" ] && continue
  jobs+=("$m $f $b $arm")
done; done; done; done
printf '%s\n' "${jobs[@]}" | xargs -P 4 -L 1 bash -c 'nice -n 5 '"$PY"' -W ignore r13_ft.py --model $0 --fold $1 --budget $2 --arm $3 >> logs_gpu/r13_ft.log 2>&1'
echo ALLDONE >> logs_gpu/r13_ft.log
