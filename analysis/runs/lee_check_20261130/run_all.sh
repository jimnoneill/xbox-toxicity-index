#!/bin/bash
# Rerun every Lee-dependent stage inside the shadow root (v3 archives). Originals are read only.
BASE=$HOME/x_box/pipeline/output/v7/lee_v3_20261130
SH=$BASE/pipeline
LOGS=$BASE/logs
mkdir -p $LOGS
export PYTHONPATH=$HOME/x_box/pyextra OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MPLBACKEND=Agg
PY=$HOME/x_box/venv/bin/python
run() {  # name, dir, command...
  local name=$1 dir=$2; shift 2
  echo "$(date -u +%FT%TZ) START $name: cd $dir && $*" | tee -a $LOGS/commands.log
  (cd $dir && timeout 3h "$@") > $LOGS/$name.log 2>&1
  echo "$(date -u +%FT%TZ) END $name exit=$?" | tee -a $LOGS/commands.log
}
S=$SH/scripts/v7
run t1_lee $S $PY -u t1_lee.py
run temporal_lee $S $PY -u temporal_lee.py --archive $SH/data/BasedMikeLee_archive_v2.parquet --tag v3 --no-hawkes
run t6_volume $S $PY -u t6_volume.py
run t6_contrast $S $PY -u t6_contrast.py
run t6_content $S $PY -u t6_content.py
run compile_t6 $BASE $PY -u compile_numbers_t6.py
run t6b_volume $S $PY -u t6b_volume.py
run p3_lee $S $PY -u p3_lee.py --ti full
run fig5_lee_strict $SH/manuscript/epjds_submission_work/rq1_strict_v2_fig5 $PY -u fig5_v2.py --stage lee --mode strict
run fig9_render $SH/manuscript/epjds_submission_work/rq1_strict_v2_fig5/fig8 $PY -u render_fig9_v3.py
run extract $BASE $PY -u extract_numbers.py
echo ALLDONE > $LOGS/done.txt
