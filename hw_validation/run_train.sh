#!/bin/bash
# usage: run_train.sh <name> <attention> [extra k=v ...]
NAME=$1; ATT=$2; shift 2
cd ~/maxtext-val/maxtext && . ../venv/bin/activate
mkdir -p ~/maxtext-val/out ~/maxtext-val/jax_cache
export NEURON_RT_LOG_LEVEL=ERROR
START=$(date +%s)
python3 -m maxtext.trainers.pre_train.train src/maxtext/configs/base.yml \
  run_name=$NAME base_output_directory=$HOME/maxtext-val/out \
  hardware=neuron attention=$ATT dataset_type=synthetic \
  enable_checkpointing=false jax_cache_dir=$HOME/maxtext-val/jax_cache \
  metrics_file=$HOME/maxtext-val/out/$NAME.metrics.jsonl \
  "$@"
echo "RC=$? WALL_S=$(( $(date +%s) - START ))"
