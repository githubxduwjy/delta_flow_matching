#!/bin/bash

# 速度原型库消融实验运行脚本
# 用于批量运行不同的消融变体实验

# --- 切换到项目根目录 ---
# 获取脚本所在目录，然后切换到父目录（项目根目录）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT" || exit 1

echo "当前工作目录: $(pwd)"
echo ""

# --- 实验设置 ---
DEVICE_ID=0
EXP_NAME_PREFIX="ablation_velocity_prototypes"
SAMPLING_TYPE="flow_matching"
CONFIG_MODULE="conf.config_ablation"
EULER_STEPS=10
SEED=42

# --- 消融变体列表 ---
VARIANTS=("baseline" "vp_only" "vp_film")

echo "=========================================="
echo "速度原型库消融实验"
echo "=========================================="
echo "变体数量: ${#VARIANTS[@]}"
echo "变体列表: ${VARIANTS[@]}"
echo "=========================================="
echo ""

# --- 为每个变体运行实验 ---
for variant in "${VARIANTS[@]}"; do
    echo "=========================================="
    echo "正在运行消融变体: $variant"
    echo "=========================================="
    
    EXP_NAME="${EXP_NAME_PREFIX}_${variant}"
    
    # 运行训练
    python main.py \
        --sampling_type ${SAMPLING_TYPE} \
        --exp_name ${EXP_NAME} \
        --device_id ${DEVICE_ID} \
        --ddim_steps ${EULER_STEPS} \
        --seed ${SEED} \
        --config_module_path ${CONFIG_MODULE} \
        --ablation_variant ${variant}
    
    if [ $? -eq 0 ]; then
        echo "✓ 变体 '$variant' 完成"
    else
        echo "✗ 变体 '$variant' 失败"
    fi
    echo ""
done

echo "=========================================="
echo "所有消融实验完成！"
echo "=========================================="
echo ""
echo "使用以下命令对比结果："
echo "  python scripts/compare_ablation_results.py"
echo "=========================================="

