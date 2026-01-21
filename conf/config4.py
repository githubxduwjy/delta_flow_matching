"""
Configuration settings for the trajectory interpolation project.

This file defines a function `load_config()` which returns a dictionary 
containing various parameters grouped by their purpose (e.g., data, model, 
diffusion, training, sampling).
"""
from types import SimpleNamespace

def load_config():
    args = {
        'data': {
            'dataset': 'TKY',
            'traj_path1': './data/',
            'traj_length': 8,
            'channels': 2,
            'uniform_dequantization': False,
            'gaussian_dequantization': False,
            'num_workers': True,
        },
        'model': {
            'type': "simple",
            'attr_dim': 8,
            'guidance_scale': 2,
            'in_channels': 3,
            'out_ch': 3,
            'ch': 128,
            'ch_mult': [1, 2, 2, 2],
            'num_res_blocks': 2,
            'attn_resolutions': [16],
            'dropout': 0.1,
            'var_type': 'fixedlarge',
            'resamp_with_conv': True,
            # HyperNetwork prototype configuration
            'use_hyper_prototype': True,  # Enable HyperNetwork prototype modulation
            'hypernet_hidden_dim': 256,  # Hidden dimension for HyperNetwork MLP
            'num_modulation_layers': 2,  # Number of layers to modulate (mid.block_1 and mid.block_2)
            # Velocity primitives (motion primitives) configuration
            'use_velocity_primitives': True,  # Enable fine-grained step-wise velocity prototype matching
            'use_dynamic_film': True,  # Enable dynamic FiLM using current matching weights alpha_t
            'query_dim': 128,  # Dimension of query vector for dynamic prototype attention
            'attention_temperature': 1.0,  # Temperature for softmax attention in dynamic matching
        },
        'trans': {
            'input_dim': 7,  # Updated to include displacement and velocity features: [time, lat, lng, Δlat, Δlng, Δlat/Δt, Δlng/Δt]
            'embed_dim': 512,
            'num_layers': 4,
            'num_heads': 8,
            'forward_dim': 256,
            'dropout': 0.1,
            'N_CLUSTER': 20,  # Number of trajectory prototypes (global intent)
            'n_velocity_primitives': 50,  # Number of velocity primitives (motion primitives for step-wise guidance)
        },
        'diffusion': {
            'beta_schedule': 'linear',
            'beta_start': 0.0001,
            'beta_end': 0.05,
            'num_diffusion_timesteps': 500,
        },
        'training': {
            'batch_size': 256,
            'n_epochs': 100,
            'learning_rate': 2e-4,  # 添加学习率
            'warmup_epochs': 10,     # 添加warmup轮数
            'n_iters': 5000000,
            'snapshot_freq': 5000,
            'validation_freq': 10,
            'dis_gpu': False,
            'contrastive_margin': 1.0,  # 添加对比损失margin
            'kmeans_memory_size': 10,   # 添加KMeans内存大小
            'ce_loss_weight': 0.1,      # 添加交叉熵损失权重
            'diffusion_loss_weight': 1.0,  # 添加Flow Matching损失权重
            'contrastive_loss_weight': 1.0,  # 添加对比损失权重
            'delta_fm_weight': 0.05,    # 添加ΔFM损失权重
            'velocity_manifold_loss_weight': 0.15,  # Weight for velocity manifold consistency loss
        },
        'sampling': {
            'batch_size': 64,
            'last_only': True,
            'type': 'flow_matching',  # Flow Matching with Euler solver
            'euler_steps': 10,  # Number of Euler steps for Flow Matching (default: 10)
            # Legacy parameters (kept for compatibility, not used)
            'ddim_steps': 10,  # Alias for euler_steps
            'ddim_eta': 0.0,  # Not used in Flow Matching
        }
    }

    return args