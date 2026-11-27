#!/usr/bin/env bash
# Runs the whole lab in order and prints the total run time. Needs a command called `python` (python3 is fine).
# The two timing passes are separated by the training of the students, the checks and the slice evaluation, so they happen at different times.
set -euo pipefail
cd "$(dirname "$0")"
start=$(date +%s)
mkdir -p results figures
python lab10_starter.py 2>&1 | tee results/starter_check_output.txt
python baseline.py 2>&1 | tee results/baseline_output.txt
python quantize.py 2>&1 | grep -v -e "USDT:" -e "ERROR:" -e Warning -e "device=storage" | tee results/quantize_output.txt
python measure.py --pass 1 baseline 2>&1 | grep -v -e Warning -e "device=storage" | tee results/timing_pass1_output_baseline.txt
python measure.py --pass 1 quantized 2>&1 | grep -v -e Warning -e "device=storage" | tee results/timing_pass1_output_quantized.txt
python compress.py 2>&1 | tee results/compress_output.txt
python measure.py --pass 1 distilled labels_only distilled_quantized labels_only_quantized 2>&1 | grep -v -e Warning -e "device=storage" | tee results/timing_pass1_output_students.txt
python checks.py 2>&1 | grep -v -e Warning -e "device=storage" -e "Consider using" | tee results/checks_output.txt
python slices.py 2>&1 | tee results/slices_output.txt
python measure.py --pass 2 baseline quantized distilled labels_only distilled_quantized labels_only_quantized 2>&1 | grep -v -e Warning -e "device=storage" | tee results/timing_pass2_output.txt
python table.py 2>&1 | tee results/table_output.txt
echo "total run time: $(( $(date +%s) - start )) seconds" | tee results/total_run_time.txt
