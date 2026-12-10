#!/bin/bash
# wait for the runs in progress (contraction probe, start-transfer curves, real-face predictor evaluation), then run the two follow-ups
while ps -u $USER -o cmd= | grep -E "python ../mode_probe/(cm_contraction|start_curve|pr_er_realonly)[.]py" | grep -v grep > /dev/null; do sleep 60; done
cd /usr/scratch/akheirandish3/PNP/PnP-CM
echo "=== A"; ../pnpcm_env/bin/python ../mode_probe/followup_sched.py 2>&1 | grep "^|\|Traceback\|Error" | cut -c1-260
echo "=== B"; ../pnpcm_env/bin/python ../mode_probe/followup_reach.py 2>&1 | grep "^|\|Traceback\|Error" | cut -c1-260
