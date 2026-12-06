#!/bin/bash
# wait for the two trainings still in progress, then resume the ablation (its phases skip what is already done)
while kill -0 3757175 2>/dev/null || kill -0 3811981 2>/dev/null; do sleep 30; done
cd /usr/scratch/akheirandish3/PNP/PnP-CM && ../pnpcm_env/bin/python ../mode_probe/start_ablation.py 2>&1 | grep "^|\|^dumps\|Error\|Traceback" | cut -c1-300
