"""
对比消融实验结果

加载不同消融变体的测试结果并进行对比分析。
"""

import numpy as np
import json
from pathlib import Path
import pandas as pd
import sys

def load_metrics(exp_dir, epoch=100):
    """
    加载指定epoch的测试指标
    
    Args:
        exp_dir: 实验目录路径
        epoch: 要加载的epoch编号
    
    Returns:
        dict: 包含所有指标的字典
    """
    results_dir = Path(exp_dir) / 'results'
    
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")
    
    metrics = {}
    sampling_prefix = "EULER_"  # Euler solver prefix
    
    # 定义要加载的指标
    metric_names = ['mtd', 'mppe', 'maepp', 'maeps', 'avg_aptc', 'max_td']
    
    for metric_name in metric_names:
        file_path = results_dir / f"{sampling_prefix}Test_mean_{metric_name}.npy"
        if file_path.exists():
            try:
                data = np.load(file_path, allow_pickle=True).item()
                if isinstance(data, dict) and epoch in data:
                    metrics[metric_name] = data[epoch]
                elif isinstance(data, dict):
                    # 如果没有指定epoch，取最后一个epoch
                    if len(data) > 0:
                        last_epoch = max(data.keys())
                        metrics[metric_name] = data[last_epoch]
                        print(f"Warning: Epoch {epoch} not found for {metric_name}, using epoch {last_epoch}")
                    else:
                        print(f"Warning: No data in {file_path}")
                        metrics[metric_name] = np.nan
                else:
                    # 如果数据不是字典，直接使用
                    metrics[metric_name] = data if isinstance(data, (int, float)) else np.nan
            except Exception as e:
                print(f"Error loading {metric_name} from {file_path}: {e}")
                metrics[metric_name] = np.nan
        else:
            print(f"Warning: File not found: {file_path}")
            metrics[metric_name] = np.nan
    
    # 加载TC@threshold指标
    thresholds = [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]
    for thr in thresholds:
        tc_key = f'TC@{thr}'
        metric_file_key = f"tc_{tc_key.replace('@', '_at_')}"
        file_path = results_dir / f"{sampling_prefix}Test_mean_{metric_file_key}.npy"
        if file_path.exists():
            try:
                data = np.load(file_path, allow_pickle=True).item()
                if isinstance(data, dict) and epoch in data:
                    metrics[tc_key] = data[epoch]
                elif isinstance(data, dict) and len(data) > 0:
                    last_epoch = max(data.keys())
                    metrics[tc_key] = data[last_epoch]
                else:
                    metrics[tc_key] = data if isinstance(data, (int, float)) else np.nan
            except Exception as e:
                print(f"Error loading {tc_key} from {file_path}: {e}")
                metrics[tc_key] = np.nan
        else:
            metrics[tc_key] = np.nan
    
    return metrics


def find_experiment_dirs(base_dir, variant):
    """
    查找指定变体的实验目录
    
    Args:
        base_dir: 实验根目录
        variant: 变体名称
    
    Returns:
        list: 匹配的实验目录列表（按时间戳排序，最新的在前）
    """
    pattern = f"*ablation_velocity_prototypes_{variant}*"
    exp_dirs = sorted(Path(base_dir).glob(pattern), reverse=True)
    return exp_dirs


def compare_ablation_results(base_dir='Experiments', epoch=100):
    """
    对比所有消融实验的结果
    
    Args:
        base_dir: 实验根目录
        epoch: 要对比的epoch编号
    
    Returns:
        pd.DataFrame: 对比结果表格
    """
    variants = ['baseline', 'vp_only', 'vp_film']
    results = {}
    
    print(f"正在加载消融实验结果（Epoch {epoch}）...")
    print("=" * 60)
    
    for variant in variants:
        exp_dirs = find_experiment_dirs(base_dir, variant)
        
        if not exp_dirs:
            print(f"⚠️  警告: 未找到变体 '{variant}' 的实验目录")
            continue
        
        # 使用最新的实验目录
        exp_dir = exp_dirs[0]
        print(f"加载变体 '{variant}' 的结果: {exp_dir.name}")
        
        try:
            metrics = load_metrics(exp_dir, epoch)
            results[variant] = metrics
        except Exception as e:
            print(f"❌ 错误加载 {variant}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    if not results:
        print("❌ 未找到任何实验结果！")
        return None
    
    print("=" * 60)
    print("\n正在生成对比表格...\n")
    
    # 创建对比表格
    comparison_df = pd.DataFrame(results).T
    
    # 计算相对改进（相对于baseline）
    if 'baseline' in results:
        baseline = results['baseline']
        improvements = {}
        
        for variant in results:
            if variant == 'baseline':
                continue
            
            improvements[variant] = {}
            # 对于MTD、MPPE、MaxTD，越小越好，计算降低百分比
            for metric in ['mtd', 'mppe', 'max_td']:
                if metric in baseline and metric in results[variant]:
                    baseline_val = baseline[metric]
                    variant_val = results[variant][metric]
                    if not np.isnan(baseline_val) and not np.isnan(variant_val) and baseline_val != 0:
                        improvement = (baseline_val - variant_val) / baseline_val * 100
                        improvements[variant][f'{metric}_improvement%'] = improvement
                    else:
                        improvements[variant][f'{metric}_improvement%'] = np.nan
            
            # 对于APTC，越大越好，计算提升百分比
            for metric in ['avg_aptc']:
                if metric in baseline and metric in results[variant]:
                    baseline_val = baseline[metric]
                    variant_val = results[variant][metric]
                    if not np.isnan(baseline_val) and not np.isnan(variant_val) and baseline_val != 0:
                        improvement = (variant_val - baseline_val) / baseline_val * 100
                        improvements[variant][f'{metric}_improvement%'] = improvement
                    else:
                        improvements[variant][f'{metric}_improvement%'] = np.nan
        
        if improvements:
            improvements_df = pd.DataFrame(improvements).T
            comparison_df = pd.concat([comparison_df, improvements_df], axis=1)
    
    # 保存结果
    output_file = Path(base_dir) / 'ablation_comparison_results.csv'
    comparison_df.to_csv(output_file, float_format='%.4f')
    print(f"✓ 对比结果已保存至: {output_file}")
    
    # 打印关键指标
    print("\n" + "=" * 60)
    print("关键指标对比")
    print("=" * 60)
    key_metrics = ['mtd', 'mppe', 'avg_aptc', 'max_td']
    available_metrics = [m for m in key_metrics if m in comparison_df.columns]
    print(comparison_df[available_metrics].round(4))
    
    # 打印改进百分比
    if any('improvement%' in col for col in comparison_df.columns):
        print("\n" + "=" * 60)
        print("相对Baseline的改进（%）")
        print("=" * 60)
        improvement_cols = [col for col in comparison_df.columns if 'improvement%' in col]
        if improvement_cols:
            improvement_df = comparison_df[improvement_cols]
            # 排除baseline行（因为没有相对自己的改进）
            improvement_df = improvement_df[improvement_df.index != 'baseline']
            print(improvement_df.round(2))
            print("\n说明:")
            print("  - 正值表示改进（MTD/MPPE/MaxTD降低，APTC提升）")
            print("  - 负值表示退步")
    
    # 打印TC@threshold对比
    tc_cols = [col for col in comparison_df.columns if col.startswith('TC@')]
    if tc_cols:
        print("\n" + "=" * 60)
        print("轨迹覆盖率对比 (TC@threshold)")
        print("=" * 60)
        print(comparison_df[tc_cols].round(4))
    
    print("\n" + "=" * 60)
    print("对比完成！")
    print("=" * 60)
    
    return comparison_df


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='对比消融实验结果')
    parser.add_argument('--base_dir', type=str, default='Experiments',
                        help='实验根目录（默认: Experiments）')
    parser.add_argument('--epoch', type=int, default=100,
                        help='要对比的epoch编号（默认: 100）')
    
    args = parser.parse_args()
    
    try:
        comparison_df = compare_ablation_results(base_dir=args.base_dir, epoch=args.epoch)
        if comparison_df is None:
            sys.exit(1)
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

