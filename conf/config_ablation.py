"""
消融实验配置：评估速度原型库对轨迹填补的作用

定义了3个消融变体：
1. baseline: 完全禁用速度原型库
2. vp_only: 仅使用速度先验（不使用动态FiLM）
3. vp_film: 完整版本（速度先验 + 动态FiLM）
"""
from types import SimpleNamespace

ABLATION_VARIANTS = {
    'baseline': {
        'model': {
            'use_velocity_primitives': False,
            'use_dynamic_film': False,
        },
        'training': {
            'velocity_manifold_loss_weight': 0.0,
        }
    },
    'vp_only': {
        'model': {
            'use_velocity_primitives': True,
            'use_dynamic_film': False,  # 不使用alpha_t调制
        },
        'training': {
            'velocity_manifold_loss_weight': 0.15,
        }
    },
    'vp_film': {
        'model': {
            'use_velocity_primitives': True,
            'use_dynamic_film': True,  # 完整版本
        },
        'training': {
            'velocity_manifold_loss_weight': 0.15,
        }
    }
}

def load_config(variant='vp_film'):
    """
    加载消融实验配置
    
    Args:
        variant: 消融变体名称 ('baseline', 'vp_only', 'vp_film')
    
    Returns:
        dict: 配置字典
    """
    from conf.config import load_config as load_base_config
    
    # 加载基础配置
    config = load_base_config()
    
    # 应用消融变体
    if variant in ABLATION_VARIANTS:
        ablation_config = ABLATION_VARIANTS[variant]
        
        # 递归更新配置
        def update_dict(base, updates):
            """递归更新嵌套字典"""
            for key, value in updates.items():
                if isinstance(value, dict) and key in base:
                    update_dict(base[key], value)
                else:
                    base[key] = value
        
        update_dict(config, ablation_config)
    else:
        raise ValueError(f"Unknown variant: {variant}. Available: {list(ABLATION_VARIANTS.keys())}")
    
    return config

