#!/bin/bash

# Script to run Delta Flow Matching training

# --- Configuration ---
DEVICE_ID=0
EXP_NAME_BASE="delta_flow_matching_exp"
SAMPLING_TYPE="flow_matching"  # 使用 flow_matching
CONFIG_MODULE="conf.config"  # 指定使用的配置模块

# Euler Solver Parameters
EULER_STEPS=50  # Euler 求解器步数

# --- Training with Periodic Validation ---
echo "Starting Delta Flow Matching Training..."
python main.py \
    --sampling_type ${SAMPLING_TYPE} \
    --exp_name ${EXP_NAME_BASE} \
    --device_id ${DEVICE_ID} \
    --ddim_steps ${EULER_STEPS} \
    --seed 42 \
    --config_module_path ${CONFIG_MODULE}

echo "Training finished."