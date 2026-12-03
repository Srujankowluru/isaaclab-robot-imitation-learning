#!/usr/bin/env bash
# Live progress view for the Franka trace/ablation jobs. Usage: bash scripts/watch_progress.sh
cd "$(dirname "$0")/.."
watch -n 5 '
echo "=== trace jobs (12 headline checkpoints) ==="
tail -n 5 outputs/logs/overnight/traces_driver2.log | cut -c1-110
echo; echo "=== ablation jobs (6: vis_both s0/s1 x black, other_scene, swap_cameras) ==="
tail -n 5 outputs/logs/overnight/ablations_driver.log 2>/dev/null | cut -c1-110
echo; echo "=== running simulator (checkpoint) ==="
pgrep -fa "launch_simulation" | sed -E "s/.*--checkpoint ([^ ]+).*/\1/" | head -2
echo; echo "finished trace files: $(ls outputs/metrics/experiments/*_traces.json 2>/dev/null | wc -l)/12   ablation files: $(ls outputs/metrics/experiments/vis_both_s?__heldout_interp__*__replan.json 2>/dev/null | grep -cE "black|other_scene|swap_cameras")/6"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
'
