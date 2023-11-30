#!/bin/bash
#$ -S /bin/sh
#$ -N HAILSTORM_ANALYSIS
#$ -cwd
#$ -V
#$ -l h_rt=24:00:00
#$ -t 1-315
#$ -o /disks/dsrg1/Hailstorm/log/log_calc_hailstones
#$ -e /disks/dsrg1/Hailstorm/log/log_calc_hailstones

# Set up the Python environment (assuming it's already active)
# source /path/to/your/venv/bin/activate

# Calculate the number of jobs per worker
jobs_per_worker=3297
echo "Jobs per worker = ${jobs_per_worker}"

# Calculate the starting and ending job for this worker
((start_job=(SGE_TASK_ID-1)*jobs_per_worker + 1))
((end_job=SGE_TASK_ID*jobs_per_worker))

echo "Running Hailstorm_paper_analysis.py for jobs ${start_job} to ${end_job}..."

# Assuming Hailstorm_paper_analysis.py is in the same directory
python /disks/dsrg1/Hailstorm/HailStorm/scripts_examples/Hailstorm_paper_analysis.py --nth_min ${start_job} --nth_max ${end_job}

# Deactivate the virtual environment (if needed)
# deactivate

