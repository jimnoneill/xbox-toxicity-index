#!/bin/bash
# Second pass: the statsmodels stages need ~/x_box/pylib_v7 on PYTHONPATH (first pass lacked it), then everything
# that reads their outputs (numbers_t6 compile, t6b, the case-study figure, the extraction) is rerun.
BASE=$HOME/x_box/pipeline/output/v7/lee_v3_20261130
SH=$BASE/pipeline
LOGS=$BASE/logs
export PYTHONPATH=$HOME/x_box/pylib_v7:$HOME/x_box/pyextra OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MPLBACKEND=Agg
PY=$HOME/x_box/venv/bin/python
run() {  # name, dir, command...
  local name=$1 dir=$2; shift 2
  echo "$(date -u +%FT%TZ) START $name (pass 2, PYTHONPATH=$PYTHONPATH): cd $dir && $*" | tee -a $LOGS/commands.log
  (cd $dir && timeout 3h "$@") > $LOGS/$name.log 2>&1
  local rc=$?
  echo "$(date -u +%FT%TZ) END $name exit=$rc" | tee -a $LOGS/commands.log
}
S=$SH/scripts/v7
run t6_volume $S $PY -u t6_volume.py
run t6_content $S $PY -u t6_content.py
run compile_t6 $BASE $PY -u compile_numbers_t6.py
run t6b_volume $S $PY -u t6b_volume.py
run fig9_render $SH/manuscript/epjds_submission_work/rq1_strict_v2_fig5/fig8 $PY -u render_fig9_v3.py
run extract $BASE $PY -u extract_numbers.py
echo ALLDONE2 > $LOGS/done2.txt
