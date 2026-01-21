import math
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from utils.utils import compute_xt, compute_target_velocity

def get_timestep_embedding(timesteps, embedding_dim):
    """Build sinusoidal timestep embeddings.
    
    Supports continuous time steps in [0, 1] for Flow Matching.
    Uses sinusoidal functions (sin/cos) which naturally handle continuous values.

    Args:
        timesteps (torch.Tensor): A 1-D Tensor of N timesteps. 
                                  For Flow Matching, values are continuous in [0, 1].
        embedding_dim (int): The dimension of the embedding.

    Returns:
        torch.Tensor: N x embedding_dim Tensor of positional embeddings.
    """
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = np.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    # Use the device of the input timesteps tensor instead of hardcoding CUDA
    emb = emb.to(timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # Zero pad if embedding_dim is odd
        emb = torch.nn.functional.pad(emb, (0, 1, 0, 0))
    return emb

class Attention(nn.Module):
    """A simple attention layer to get weights for attributes."""
    def __init__(self, embedding_dim):
        super(Attention, self).__init__()
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        # x shape: (batch_size, num_attributes, embedding_dim)
        weights = self.fc(x)  # shape: (batch_size, num_attributes, 1)
        # Apply softmax along the attributes dimension to get attention weights.
        weights = F.softmax(weights, dim=1)
        return weights
    
class WideAndDeep(nn.Module):
    """Network to compute joint condition J_c by combining attribute (start/end points) and prototype embeddings.
    
    This module implements the joint condition J_c = f(attr, prototype) for Flow Matching.
    The prototype comes from PCE+ (TrajectoryTransformer) and contains flow-aware information.
    The attribute contains masked trajectory data (start and end points).
    
    Optimized: Shared FC layers for start and end points to reduce parameters.
    """
    def __init__(self, in_channels, embedding_dim=512):
        super(WideAndDeep, self).__init__()
        
        # Shared FC layers for both start and end points (optimization: reduce parameters by 50%)
        self.point_fc1 = nn.Linear(in_channels, embedding_dim)
        self.point_fc2 = nn.Linear(embedding_dim, embedding_dim)
        
        # Process prototype features (flow-aware prototypes from PCE+)
        self.prototype_fc1 = nn.Linear(512, embedding_dim)
        self.prototype_fc2 = nn.Linear(embedding_dim, embedding_dim)
        
        self.relu = nn.ReLU()
        
    def forward(self, attr, prototype):
        """
        Compute joint condition J_c = f(attr, prototype).
        
        Args:
            attr (torch.Tensor): Masked trajectory data (start/end points), 
                               shape (batch_size, num_features, traj_length)
            prototype (torch.Tensor): Flow-aware prototype from PCE+ (TrajectoryTransformer),
                                     shape (batch_size, prototype_embedding_dim)
        
        Returns:
            torch.Tensor: Joint condition embedding J_c, shape (batch_size, embedding_dim)
        """
        start_point = attr[:, :, 0].float() # First point in trajectory features
        end_point = attr[:, :, -1].float()  # Last point in trajectory features
        
        # Process both start and end points using shared FC layers (optimized)
        def process_point(point):
            x = self.point_fc1(point)
            x = self.relu(x)
            return self.point_fc2(x)
        
        start_embed = process_point(start_point)
        end_embed = process_point(end_point)
        
        # Combine the processed start and end point features
        attr_embed = start_embed + end_embed
        
        # Process prototype features (flow-aware prototypes from PCE+)
        proto_x = self.prototype_fc1(prototype)
        proto_x = self.relu(proto_x)
        proto_embed = self.prototype_fc2(proto_x)
        
        # Combine the processed attribute and prototype features to form joint condition J_c
        joint_condition = attr_embed + proto_embed  # Joint condition J_c
        
        return joint_condition


class HyperNetwork(nn.Module):
    """HyperNetwork that generates modulation parameters from prototype embeddings.
    
    Each prototype corresponds to a different set of network dynamics.
    The HyperNetwork maps prototype embeddings to FiLM (Feature-wise Linear Modulation)
    parameters that are applied to key layers of the U-Net.
    
    This enables "one intent, one dynamics equation" by allowing different prototypes
    to control different vector field network behaviors.
    """
    def __init__(self, embed_dim, modulation_channels_list, hidden_dim=256, use_dynamic_film=False, alpha_t_dim=None):
        """Initialize HyperNetwork.
        
        Args:
            embed_dim (int): Dimension of prototype embeddings (e.g., 512)
            modulation_channels_list (list): List of output channel dimensions for each modulated layer
            hidden_dim (int): Hidden dimension of the MLP (default: 256)
            use_dynamic_film (bool): If True, include current matching weights alpha_t in input
            alpha_t_dim (int, optional): Dimension of alpha_t (number of velocity primitives). 
                                        Required if use_dynamic_film is True
        """
        super(HyperNetwork, self).__init__()
        self.embed_dim = embed_dim
        self.modulation_channels_list = modulation_channels_list
        self.num_modulation_layers = len(modulation_channels_list)
        self.hidden_dim = hidden_dim
        self.use_dynamic_film = use_dynamic_film
        
        # Calculate total number of parameters needed
        # Each layer needs: scale (out_channels) + shift (out_channels) = 2 * out_channels
        total_params = sum(2 * ch for ch in modulation_channels_list)
        
        # Input dimension: prototype embedding + (optional) alpha_t
        input_dim = embed_dim
        if use_dynamic_film:
            if alpha_t_dim is None:
                raise ValueError("alpha_t_dim must be provided when use_dynamic_film is True")
            self.alpha_t_dim = alpha_t_dim
            # 将 alpha_t 映射到与 prototype 相同的维度，解决尺度差异
            self.alpha_t_embedding = nn.Sequential(
                nn.Linear(alpha_t_dim, embed_dim // 2),
                nn.ReLU(),
                nn.Linear(embed_dim // 2, embed_dim)
            )
            # 输入维度保持不变（只使用 prototype 维度），因为使用相加而非拼接
            # input_dim += alpha_t_dim  # 不再需要拼接，删除这行
        
        # MLP to generate modulation parameters
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, total_params)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stability."""
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)  # Small gain for stability
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Initialize alpha_t_embedding weights if it exists
        if hasattr(self, 'alpha_t_embedding'):
            for m in self.alpha_t_embedding.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=0.1)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
    
    def forward(self, prototype_embedding, alpha_t=None):
        """Generate modulation parameters from prototype embedding and optional matching weights.
        
        Args:
            prototype_embedding (torch.Tensor): Prototype embeddings, 
                                               shape (batch_size, embed_dim)
            alpha_t (torch.Tensor, optional): Current step matching weights with velocity prototypes,
                                             shape (batch_size, alpha_t_dim).
                                             Required if use_dynamic_film is True.
        
        Returns:
            list: List of dictionaries, each containing 'scale' and 'shift' tensors
                  for one modulated layer. Each tensor has shape (batch_size, out_channels)
        """
        batch_size = prototype_embedding.shape[0]
        device = prototype_embedding.device
        
        # 使用独立嵌入层融合 prototype 和 alpha_t，解决尺度差异
        if self.use_dynamic_film:
            if alpha_t is None:
                # Use zero weights if not provided (shouldn't happen in training, but for safety)
                alpha_t = torch.zeros(batch_size, self.alpha_t_dim, device=device)
            # 将 alpha_t 映射到 embed_dim 维度
            alpha_t_embed = self.alpha_t_embedding(alpha_t)  # (batch_size, embed_dim)
            # 相加而非拼接，保持维度一致，语义对齐更好
            hyper_input = prototype_embedding + alpha_t_embed  # (batch_size, embed_dim)
        else:
            hyper_input = prototype_embedding
        
        # Generate all modulation parameters at once
        params_flat = self.mlp(hyper_input)  # (batch_size, total_params)
        
        # Split into scale and shift for each layer
        modulation_params = []
        param_idx = 0
        
        for out_channels in self.modulation_channels_list:
            # Extract scale and shift for this layer
            scale = params_flat[:, param_idx:param_idx + out_channels]  # (batch_size, out_channels)
            param_idx += out_channels
            shift = params_flat[:, param_idx:param_idx + out_channels]  # (batch_size, out_channels)
            param_idx += out_channels
            
            modulation_params.append({
                'scale': scale,
                'shift': shift
            })
        
        return modulation_params


class DynamicPrototypicalAttention(nn.Module):
    """Dynamic Prototypical Attention for step-wise velocity prototype matching.
    
    This module implements state-aware local matching at each ODE step.
    It computes a query vector from the current state and matches it with
    velocity prototypes to get the optimal velocity prior for the current step.
    """
    def __init__(self, state_dim, query_dim, temperature=1.0, learnable_temperature=False):
        """Initialize Dynamic Prototypical Attention.
        
        Args:
            state_dim (int): Dimension of the state input (concatenated features)
            query_dim (int): Dimension of the query vector
            temperature (float): Temperature for softmax attention (default: 1.0)
            learnable_temperature (bool): If True, temperature is a learnable parameter (default: False)
        """
        super(DynamicPrototypicalAttention, self).__init__()
        self.query_dim = query_dim
        self.learnable_temperature = learnable_temperature
        if learnable_temperature:
            # 使用 log_temperature 确保温度始终为正
            self.log_temperature = nn.Parameter(torch.log(torch.tensor(temperature)))
        else:
            self.temperature = temperature
        
        # MLP to compute query vector from state
        # Input: [current_position (2), global_direction (2), rel_position (2), t (1)] = 7 dimensions
        self.query_mlp = nn.Sequential(
            nn.Linear(state_dim, query_dim * 2),
            nn.ReLU(),
            nn.Linear(query_dim * 2, query_dim)
        )
        
        # Projection from query_dim to velocity dimension (2D for lat/lng)
        self.query_to_vel_proj = nn.Linear(query_dim, 2)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights with small values for stability."""
        for m in self.query_mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Initialize query_to_vel_proj
        if hasattr(self, 'query_to_vel_proj'):
            nn.init.xavier_uniform_(self.query_to_vel_proj.weight, gain=0.1)
            if self.query_to_vel_proj.bias is not None:
                nn.init.zeros_(self.query_to_vel_proj.bias)
    
    def forward(self, x_t, x_end, t, velocity_prototypes):
        """Compute velocity prior through dynamic prototype matching.
        
        Args:
            x_t (torch.Tensor): Current state, shape (batch_size, num_features, traj_length)
                               where num_features=3 [time, lat, lng]
            x_end (torch.Tensor): End point state, shape (batch_size, num_features, traj_length)
                                 or (batch_size, num_features, 1) if only end point
            t (torch.Tensor): Current time step, shape (batch_size,)
            velocity_prototypes (torch.Tensor): Velocity prototype bank, shape (K, 2)
                                               where K is number of primitives
        
        Returns:
            tuple: (v_prior, alpha_t) where
                - v_prior: Velocity prior, shape (batch_size, 2) for lat/lng velocities
                - alpha_t: Attention weights, shape (batch_size, K)
        """
        batch_size = x_t.shape[0]
        device = x_t.device
        
        # Extract start and end coordinates (fixed and reliable)
        x_start_coords = x_t[:, 1:3, 0]  # (batch_size, 2) start point [lat, lng]
        x_t_coords = x_t[:, 1:3, :]  # (batch_size, 2, traj_length) [lat, lng]
        
        # Extract end position
        if x_end.shape[-1] > 1:
            x_end_coords = x_end[:, 1:3, -1]  # (batch_size, 2) end point
        else:
            x_end_coords = x_end[:, 1:3, 0]  # (batch_size, 2)
        
        # Extract last point position
        x_t_last = x_t_coords[:, :, -1]  # (batch_size, 2) last point
        
        # Time-weighted current position: t small -> trust start point, t large -> trust last point
        t_weight = t.view(-1, 1)  # (batch_size, 1)
        current_position = (1 - t_weight) * x_start_coords + t_weight * x_t_last  # (batch_size, 2)
        
        # Global direction: from start to end (captures initial direction)
        global_direction = x_end_coords - x_start_coords  # (batch_size, 2)
        
        # Relative displacement: from current position to end
        rel_position = x_end_coords - current_position  # (batch_size, 2)
        
        # Prepare state features: [current_position, global_direction, rel_position, t]
        t_normalized = t.unsqueeze(-1)  # (batch_size, 1)
        
        # Concatenate state features (7-dimensional)
        state_features = torch.cat([
            current_position,    # (batch_size, 2) current position (time-weighted)
            global_direction,    # (batch_size, 2) global direction (preserves initial direction)
            rel_position,        # (batch_size, 2) relative displacement
            t_normalized         # (batch_size, 1) time
        ], dim=-1)  # (batch_size, 7)
        
        # Compute query vector
        query = self.query_mlp(state_features)  # (batch_size, query_dim)
        
        # Compute attention scores: Q_t @ P_vel^T
        # Project query to velocity dimension (2D for lat/lng) to match prototypes
        query_projected = self.query_to_vel_proj(query)  # (batch_size, 2)
        # 归一化后计算点积（等价于余弦相似度），避免模长偏差
        query_projected_norm = F.normalize(query_projected, p=2, dim=-1)
        velocity_prototypes_norm = F.normalize(velocity_prototypes, p=2, dim=-1)
        # Compute scores: query_projected_norm @ P_vel_norm^T (cosine similarity)
        scores = torch.matmul(query_projected_norm, velocity_prototypes_norm.t())  # (batch_size, K)
        
        # Apply temperature scaling (可学习或固定)
        if self.learnable_temperature:
            temperature = torch.exp(self.log_temperature)  # 确保 > 0
        else:
            temperature = self.temperature
        scores = scores / temperature
        
        # Compute attention weights (softmax)
        alpha_t = F.softmax(scores, dim=-1)  # (batch_size, K)
        
        # Compute velocity prior: weighted sum of prototypes
        # velocity_prototypes: (K, 2), alpha_t: (batch_size, K)
        v_prior = torch.matmul(alpha_t, velocity_prototypes)  # (batch_size, 2)
        
        return v_prior, alpha_t


def nonlinearity(x):
    # Swish activation function (SiLU)
    return x * torch.sigmoid(x)

def Normalize(in_channels):
    """Group normalization."""
    return torch.nn.GroupNorm(num_groups=32,
                              num_channels=in_channels,
                              eps=1e-6,
                              affine=True)
    
class Upsample(nn.Module):
    """Upsampling layer, optionally with a 1D convolution."""
    def __init__(self, in_channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            self.conv = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)

    def forward(self, x):
        x = torch.nn.functional.interpolate(x,
                                            scale_factor=2.0,
                                            mode="nearest") # Upsample using nearest neighbor
        if self.with_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """Downsampling layer, optionally with a 1D convolution."""
    def __init__(self, in_channels, with_conv=True):
        super().__init__()
        self.with_conv = with_conv
        if self.with_conv:
            # No asymmetric padding in torch.nn.Conv1d, must do it ourselves via F.pad.
            self.conv = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=3,
                                        stride=2,
                                        padding=0)

    def forward(self, x):
        if self.with_conv:
            pad = (1, 1) # Padding for kernel_size=3, stride=2 to maintain roughly half size
            x = torch.nn.functional.pad(x, pad, mode="constant", value=0)
            x = self.conv(x)
        else:
            x = torch.nn.functional.avg_pool2d(x, kernel_size=2, stride=2) # Avg pool if no conv
        return x


class ResnetBlock(nn.Module):
    """Residual block for the U-Net."""
    def __init__(self,
                 in_channels,
                 out_channels=None,
                 conv_shortcut=False,
                 dropout=0.1,
                 temb_channels=512):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels
        self.use_conv_shortcut = conv_shortcut

        self.norm1 = Normalize(in_channels)
        self.conv1 = torch.nn.Conv1d(in_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        self.temb_proj = torch.nn.Linear(temb_channels, out_channels)
        self.norm2 = Normalize(out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.conv2 = torch.nn.Conv1d(out_channels,
                                     out_channels,
                                     kernel_size=3,
                                     stride=1,
                                     padding=1)
        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                self.conv_shortcut = torch.nn.Conv1d(in_channels,
                                                     out_channels,
                                                     kernel_size=3, # Convolutional shortcut
                                                     stride=1,
                                                     padding=1)
            else:
                self.nin_shortcut = torch.nn.Conv1d(in_channels,
                                                    out_channels,
                                                    kernel_size=1, # 1x1 convolution (Network-in-Network) shortcut
                                                    stride=1,
                                                    padding=0)

    def forward(self, x, temb, film_params=None):
        """Forward pass with optional FiLM (Feature-wise Linear Modulation) parameters.
        
        Args:
            x (torch.Tensor): Input tensor, shape (batch_size, in_channels, length)
            temb (torch.Tensor): Timestep embedding, shape (batch_size, temb_channels)
            film_params (dict, optional): FiLM modulation parameters with keys 'scale' and 'shift'.
                                         Each has shape (batch_size, out_channels).
                                         If None, no modulation is applied (backward compatible).
        
        Returns:
            torch.Tensor: Output tensor, shape (batch_size, out_channels, length)
        """
        h = x
        h = self.norm1(h)
        h = nonlinearity(h)
        h = self.conv1(h)
        h = h + self.temb_proj(nonlinearity(temb))[:, :, None]
        h = self.norm2(h)
        h = nonlinearity(h)
        h = self.dropout(h)
        h = self.conv2(h)
        
        # Apply FiLM modulation if provided
        if film_params is not None:
            scale = film_params['scale']  # (batch_size, out_channels)
            shift = film_params['shift']  # (batch_size, out_channels)
            # Broadcast to spatial dimension: (batch_size, out_channels) -> (batch_size, out_channels, 1)
            h = h * scale.unsqueeze(-1) + shift.unsqueeze(-1)

        if self.in_channels != self.out_channels:
            if self.use_conv_shortcut:
                x = self.conv_shortcut(x)
            else:
                x = self.nin_shortcut(x)

        return x + h


class AttnBlock(nn.Module):
    """Self-attention block for the U-Net."""
    def __init__(self, in_channels):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels)
        self.q = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.k = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.v = torch.nn.Conv1d(in_channels,
                                 in_channels,
                                 kernel_size=1,
                                 stride=1,
                                 padding=0)
        self.proj_out = torch.nn.Conv1d(in_channels,
                                        in_channels,
                                        kernel_size=1,
                                        stride=1,
                                        padding=0)

    def forward(self, x):
        h_ = x
        h_ = self.norm(h_)
        q = self.q(h_) # Query
        k = self.k(h_) # Key
        v = self.v(h_) # Value
        b, c, w = q.shape
        q = q.permute(0, 2, 1)  # b,w,c (sequence_length, channels)
        w_ = torch.bmm(q, k)  # b,w,w (attention scores: q @ k.T)
        w_ = w_ * (int(c)**(-0.5)) # Scale by sqrt(channel_dim)
        w_ = torch.nn.functional.softmax(w_, dim=2) # Softmax over scores
        # attend to values
        w_ = w_.permute(0, 2, 1)  # b,w,w (transpose back for v @ w_ if v is b,c,w)
        h_ = torch.bmm(v, w_) # Weighted sum of values
        h_ = h_.reshape(b, c, w)

        h_ = self.proj_out(h_)

        return x + h_ # Add residual connection
    
    
class Model(nn.Module):
    """The core U-Net model for Flow Matching velocity prediction.
    
    This model directly predicts velocity vectors v_θ without any diffusion model scaling.
    The output dimension matches the input dimension (out_ch = in_channels) for velocity prediction.
    """
    def __init__(self, config):
        super(Model, self).__init__()
        self.config = config
        ch, out_ch, ch_mult = config.model.ch, config.model.out_ch, tuple(config.model.ch_mult)
        num_res_blocks = config.model.num_res_blocks
        attn_resolutions = config.model.attn_resolutions
        dropout = config.model.dropout
        in_channels = config.model.in_channels
        resolution = config.data.traj_length
        resamp_with_conv = config.model.resamp_with_conv
        num_timesteps = config.diffusion.num_diffusion_timesteps
        
        if config.model.type == 'bayesian':
            self.logvar = nn.Parameter(torch.zeros(num_timesteps))
            
        self.ch = ch
        self.temb_ch = self.ch * 4
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.resolution = resolution
        self.in_channels = in_channels
        
        # timestep embedding
        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([
            torch.nn.Linear(self.ch, self.temb_ch),
            torch.nn.Linear(self.temb_ch, self.temb_ch),
        ])

        # downsampling
        self.conv_in = torch.nn.Conv1d(in_channels, # in_channels related to embedding_dim, not traj_length. Input format (batch_size, embedding_dim, traj_length)
                                       self.ch,
                                       kernel_size=3,
                                       stride=1,
                                       padding=1)

        curr_res = resolution
        in_ch_mult = (1, ) + ch_mult
        self.down = nn.ModuleList()
        block_in = None
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(in_channels=block_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            down = nn.Module()
            down.block = block
            down.attn = attn
            if i_level != self.num_resolutions - 1:
                down.downsample = Downsample(block_in, resamp_with_conv)
                curr_res = curr_res // 2
            self.down.append(down)

        # middle block
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(in_channels=block_in,
                                       out_channels=block_in,
                                       temb_channels=self.temb_ch,
                                       dropout=dropout)

        # upsampling
        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            skip_in = ch * ch_mult[i_level]
            for i_block in range(self.num_res_blocks + 1):
                if i_block == self.num_res_blocks:
                    skip_in = ch * in_ch_mult[i_level]
                block.append(
                    ResnetBlock(in_channels=block_in + skip_in,
                                out_channels=block_out,
                                temb_channels=self.temb_ch,
                                dropout=dropout))
                block_in = block_out
                if curr_res in attn_resolutions:
                    attn.append(AttnBlock(block_in))
            up = nn.Module()
            up.block = block
            up.attn = attn
            if i_level != 0:
                up.upsample = Upsample(block_in, resamp_with_conv)
                curr_res = curr_res * 2
            self.up.insert(0, up)  # Prepend to get consistent order for upsampling path

        # end
        self.norm_out = Normalize(block_in)
        self.conv_out = torch.nn.Conv1d(block_in,
                                        out_ch,
                                        kernel_size=3,
                                        stride=1,
                                        padding=1)
        
    def forward(self, x, t, extra_embed=None, hyper_params=None):
        """
        Forward pass for velocity prediction in Flow Matching.
        
        Args:
            x (torch.Tensor): Interpolated sample x_t, shape (batch_size, num_features, traj_length)
            t (torch.Tensor): Continuous time steps in [0, 1], shape (batch_size,)
            extra_embed (torch.Tensor, optional): Joint condition J_c embedding, shape (batch_size, embedding_dim)
            hyper_params (list, optional): List of FiLM modulation parameters from HyperNetwork.
                                          Each element is a dict with 'scale' and 'shift' keys.
                                          If None, no modulation is applied (backward compatible).
        
        Returns:
            torch.Tensor: Predicted velocity vector v_θ, shape (batch_size, num_features, traj_length).
                         This is the direct output without any diffusion model scaling.
        """
        assert x.shape[2] == self.resolution # Ensure input trajectory length matches model resolution

        # Timestep embedding: supports continuous time steps in [0, 1]
        temb = get_timestep_embedding(t, self.ch)
        temb = self.temb.dense[0](temb)
        temb = nonlinearity(temb)
        temb = self.temb.dense[1](temb)
        if extra_embed is not None:
            # Add joint condition J_c embedding to timestep embedding
            temb = temb + extra_embed

        # downsampling
        hs = [self.conv_in(x)] # List to store hidden states for skip connections
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](hs[-1], temb)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
                hs.append(h)
            if i_level != self.num_resolutions - 1:
                hs.append(self.down[i_level].downsample(hs[-1]))

        # middle block with optional FiLM modulation
        h = hs[-1]  # Last hidden state from downsampling path
        # Apply modulation to middle block if hyper_params provided
        # hyper_params[0] for mid.block_1, hyper_params[1] for mid.block_2
        if hyper_params is not None and len(hyper_params) >= 2:
            h = self.mid.block_1(h, temb, film_params=hyper_params[0])
            h = self.mid.attn_1(h)
            h = self.mid.block_2(h, temb, film_params=hyper_params[1])
        else:
            # No modulation (backward compatible)
            h = self.mid.block_1(h, temb)
            h = self.mid.attn_1(h)
            h = self.mid.block_2(h, temb)
        
        # upsampling
        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                ht = hs.pop() # Get corresponding hidden state from downsampling path
                if ht.size(-1) != h.size(-1):
                    # Pad if spatial dimensions do not match (can happen with odd resolutions)
                    h = torch.nn.functional.pad(h,
                                                (0, ht.size(-1) - h.size(-1)))
                h = self.up[i_level].block[i_block](torch.cat([h, ht], dim=1), # Concatenate skip connection
                                                    temb)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if i_level != 0:
                h = self.up[i_level].upsample(h)

        # Output: predicted velocity vector v_θ (no scaling applied)
        h = self.norm_out(h)
        h = nonlinearity(h)
        v_pred = self.conv_out(h)  # Direct velocity prediction, shape matches input
        return v_pred
    
class Guide_UNet(nn.Module):
    """A U-Net model for Flow Matching, guided by joint condition J_c (attribute and prototype embeddings).
    
    This model directly predicts velocity vectors v_θ without any diffusion model scaling.
    The output is the predicted velocity field, not noise that needs to be converted.
    """
    def __init__(self, config):
        super(Guide_UNet, self).__init__()
        self.config = config
        self.in_channels = config.model.in_channels
        self.ch = config.model.ch * 4
        self.attr_dim = config.model.attr_dim
        self.guidance_scale = config.model.guidance_scale
        self.unet = Model(config)
        self.guide_emb = WideAndDeep(self.in_channels, self.ch)
        self.place_emb = WideAndDeep(self.in_channels, self.ch)
        
        # HyperNetwork for prototype-driven dynamic weight generation
        self.use_hyper_prototype = getattr(config.model, 'use_hyper_prototype', True)
        
        # Velocity primitives (motion primitives) for fine-grained step-wise guidance
        self.use_velocity_primitives = getattr(config.model, 'use_velocity_primitives', True)
        
        # Get prototype embedding dimension (needed for both HyperNetwork and zero placeholder)
        prototype_embed_dim = getattr(config.trans, 'embed_dim', 512)
        
        if self.use_hyper_prototype:
            # Calculate middle block output channels
            ch = config.model.ch
            ch_mult = tuple(config.model.ch_mult)
            # Middle block uses the last downsampling layer's output channels
            middle_block_channels = ch * max(ch_mult) if ch_mult else ch
            
            # Number of modulation layers: 2 (mid.block_1 and mid.block_2)
            num_modulation_layers = 2
            modulation_channels_list = [middle_block_channels] * num_modulation_layers
            
            # Hidden dimension for HyperNetwork MLP
            hypernet_hidden_dim = getattr(config.model, 'hypernet_hidden_dim', 256)
            
            # Check if dynamic FiLM is enabled (requires velocity primitives)
            use_dynamic_film = self.use_velocity_primitives and getattr(config.model, 'use_dynamic_film', True)
            alpha_t_dim = None
            if use_dynamic_film:
                # Get number of velocity primitives
                n_velocity_primitives = getattr(config.trans, 'n_velocity_primitives', 
                                               getattr(config.trans, 'N_CLUSTER', 20))
                alpha_t_dim = n_velocity_primitives
            
            self.hypernet = HyperNetwork(
                embed_dim=prototype_embed_dim,
                modulation_channels_list=modulation_channels_list,
                hidden_dim=hypernet_hidden_dim,
                use_dynamic_film=use_dynamic_film,
                alpha_t_dim=alpha_t_dim
            )
            self.use_dynamic_film = use_dynamic_film
        else:
            self.hypernet = None
            self.use_dynamic_film = False
        
        # Dynamic Prototypical Attention for step-wise velocity matching
        if self.use_velocity_primitives:
            # State dimension: [current_position (2), global_direction (2), rel_position (2), t (1)] = 7
            state_dim = 7
            query_dim = getattr(config.model, 'query_dim', 128)
            attention_temperature = getattr(config.model, 'attention_temperature', 1.0)
            learnable_temperature = getattr(config.model, 'learnable_attention_temperature', False)
            self.dynamic_attention = DynamicPrototypicalAttention(
                state_dim=state_dim,
                query_dim=query_dim,
                temperature=attention_temperature,
                learnable_temperature=learnable_temperature
            )
        else:
            self.dynamic_attention = None
        
        # Optimized: Cache zero embeddings for unconditional branch (avoid repeated creation)
        # These are placeholders that will be expanded to batch size in forward
        # Use register_buffer so they move with the model to the correct device
        self.register_buffer('_zero_attr_placeholder', torch.zeros(1, self.in_channels, 1))
        self.register_buffer('_zero_prototype_placeholder', torch.zeros(1, prototype_embed_dim))
        
    def forward(self, x, t, attr, prototype, velocity_prototypes=None, return_alpha_t=False):
        """
        Forward pass for Flow Matching velocity prediction with residual guidance.
        
        Args:
            x (torch.Tensor): Interpolated sample x_t, shape (batch_size, num_features, traj_length)
            t (torch.Tensor): Continuous time steps in [0, 1], shape (batch_size,)
            attr (torch.Tensor): Masked trajectory data (start/end points), shape (batch_size, num_features, traj_length)
            prototype (torch.Tensor): Flow-aware prototype from PCE+ (TrajectoryTransformer), 
                                     shape (batch_size, prototype_embedding_dim)
            velocity_prototypes (torch.Tensor, optional): Velocity prototype bank for dynamic matching,
                                                         shape (K, 2). Required if use_velocity_primitives is True.
            return_alpha_t (bool): If True, also return attention weights alpha_t
        
        Returns:
            torch.Tensor or tuple: Predicted velocity vector v_θ, shape (batch_size, num_features, traj_length).
                                  If return_alpha_t is True, returns (v_pred, alpha_t).
        """
        # Step 1: Dynamic prototype matching for velocity prior (if enabled)
        v_prior = None
        alpha_t = None
        if self.use_velocity_primitives and self.dynamic_attention is not None and velocity_prototypes is not None:
            # Extract end point from attr (last point)
            x_end = attr[:, :, -1:]  # (batch_size, num_features, 1)
            # Compute velocity prior through dynamic matching
            v_prior, alpha_t = self.dynamic_attention(x, x_end, t, velocity_prototypes)
            # v_prior shape: (batch_size, 2) for [Δlat, Δlng]
            # alpha_t shape: (batch_size, K) attention weights
        
        # Joint condition J_c = f(attr, prototype) from PCE+
        # guide_emb combines attribute (start/end points) and flow-aware prototype embeddings
        guide_emb = self.guide_emb(attr, prototype)  # Joint condition J_c
        
        # Generate modulation parameters from prototype using HyperNetwork (with optional alpha_t)
        hyper_params = None
        if self.use_hyper_prototype and self.hypernet is not None:
            # If dynamic FiLM is enabled, pass alpha_t to HyperNetwork
            if self.use_dynamic_film and alpha_t is not None:
                hyper_params = self.hypernet(prototype, alpha_t=alpha_t)
            else:
                hyper_params = self.hypernet(prototype)
        
        # Optimized: Use cached zero placeholders, expand to batch size (avoid repeated creation)
        batch_size = attr.shape[0]
        place_vector = self._zero_attr_placeholder.expand(batch_size, -1, attr.shape[-1])
        place_prototype = self._zero_prototype_placeholder.expand(batch_size, -1)
        
        place_emb = self.place_emb(place_vector, place_prototype) # Unconditional embedding
        
        # For unconditional branch, use zero modulation (or None) and zero velocity prior
        uncond_hyper_params = None
        uncond_v_prior = None
        
        # Conditioned UNet pass: predicts velocity RESIDUAL with joint condition J_c and modulation
        # UNet now predicts residual correction, not absolute velocity
        cond_velocity_res = self.unet(x, t, guide_emb, hyper_params=hyper_params)  # (batch_size, 3, traj_length)
        
        # Unconditioned UNet pass (for classifier-free guidance)
        uncond_velocity_res = self.unet(x, t, place_emb, hyper_params=uncond_hyper_params)
        
        # Classifier-free guidance for velocity residual
        v_res = cond_velocity_res + self.guidance_scale * (cond_velocity_res - uncond_velocity_res)
        
        # Step 2: Residual guidance - combine velocity prior with UNet residual
        if v_prior is not None:
            # v_prior: (batch_size, 2) [Δlat, Δlng]
            # v_res: (batch_size, 3, traj_length) [time, lat, lng]
            # Need to add v_prior to lat/lng dimensions across all trajectory points
            
            # Optimized: Use torch.cat instead of creating zero tensor and filling
            batch_size, num_features, traj_length = v_res.shape
            device = v_res.device
            v_prior_expanded = v_prior.unsqueeze(-1).expand(-1, -1, traj_length)  # (batch_size, 2, traj_length)
            
            # Concatenate zero time dimension with lat/lng velocities (more memory efficient)
            zero_time = torch.zeros(batch_size, 1, traj_length, device=device)
            v_prior_with_time = torch.cat([zero_time, v_prior_expanded], dim=1)  # (batch_size, 3, traj_length)
            
            # 时间加权融合：t越小（早期），v_prior权重越大；t越大（后期），更依赖UNet残差
            # t shape: (batch_size,)，需要扩展到 (batch_size, 1, 1) 以匹配 v_prior_with_time
            t_weight = (1 - t).view(-1, 1, 1)  # (batch_size, 1, 1)
            # 早期阶段(t接近0)更依赖速度先验，后期阶段(t接近1)更依赖UNet残差
            v_pred = t_weight * v_prior_with_time + v_res
        else:
            # No velocity prior: fallback to direct UNet prediction (backward compatible)
            v_pred = v_res
        
        # Return predicted velocity vector v_θ directly, without any scaling
        if return_alpha_t and alpha_t is not None:
            return v_pred, alpha_t
        return v_pred
    
    
class WeightedLoss(nn.Module):
    """Base class for weighted losses."""
    def __init__(self):
        super(WeightedLoss, self).__init__()
        
    def forward(self, pred, target, weighted=1.0):
        """ 
        pred, target:[batch_size, 2, traj_length]
        """
        loss = self._loss(pred, target)
        weightedLoss = (loss * weighted).mean() # Apply weights and average
        # loss = self._loss(weighted * pred, weighted * target)
        # weightedLoss = loss.mean()
        return weightedLoss
    
class WeightedL1(WeightedLoss):
    """Weighted L1 Loss (Mean Absolute Error)."""
    def _loss(self, pred, target):
        return torch.abs(pred - target)


class WeightedL2(WeightedLoss):
    """Weighted L2 Loss (Mean Squared Error)."""
    def _loss(self, pred, target):
        return F.mse_loss(pred, target, reduction='none')

class WeightedL3(WeightedLoss):
    """A custom weighted L3-like loss, where weights depend on the error magnitude."""
    def __init__(self, base_weight=1000.0, scale_factor=10000.0):
        super(WeightedL3, self).__init__()
        self.base_weight = base_weight
        self.scale_factor = scale_factor

    def _loss(self, pred, target):
        error = F.mse_loss(pred, target, reduction='none')
        weight = self.base_weight + self.scale_factor * error
        loss = weight * torch.abs(pred - target)
        return loss
Losses = {
    'l1': WeightedL1,
    'l2': WeightedL2,
    'l3': WeightedL3,
}

def extract(a, t, x_shape):
    """Extracts values from a (typically constants like alphas) at given timesteps t 
       and reshapes them to match the batch shape x_shape.
    """
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1))) # Reshape to (b, 1, 1, ...) for broadcasting


class Diffusion(nn.Module):
    """Flow Matching model for trajectory generation.
    This class implements Flow Matching architecture instead of DDPM.
    """
    def __init__(self, loss_type, config, clip_denoised=True, predict_epsilon=True, **kwargs):
        super(Diffusion, self).__init__()
        # Flow Matching doesn't use predict_epsilon, but keep for compatibility
        self.predict_epsilon = predict_epsilon
        # Number of sampling steps for Euler solver (default: 10 for fast inference)
        self.num_sampling_steps = 10  # Default to 10 steps for Euler solver
        self.model = Guide_UNet(config)
        
        # Flow Matching uses continuous time [0, 1], no beta schedule needed
        self.loss_fn = Losses[loss_type]()
        
    # ==================== Deprecated DDPM Methods (kept for reference) ====================
    # The following methods are no longer used in Flow Matching but kept for reference
    
    # def q_posterior(self, x_start, x, t):
    #     """Compute the mean, variance, and log variance of the posterior q(x_{t-1} | x_t, x_0)."""
    #     posterior_mean = (
    #         extract(self.posterior_mean_coef1, t, x.shape) * x_start
    #         + extract(self.posterior_mean_coef2, t, x.shape) * x
    #     )
    #     posterior_variance = extract(self.posterior_variance, t, x.shape)
    #     posterior_log_variance = extract(self.posterior_log_variance_clipped, t, x.shape)
    #     return posterior_mean, posterior_variance, posterior_log_variance

    # def predict_start_from_noise(self, x, t, pred_noise):
    #     """Compute x_0 from x_t and predicted noise epsilon_theta(x_t, t).
    #        Used by both DDPM and DDIM.
    #     """
    #     return (
    #         extract(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
    #         - extract(self.sqrt_recipminus_alphas_cumprod, t, x.shape) * pred_noise
    #     )

    # def p_mean_variance(self, x, t, attr, prototype):
    #     """Compute the mean and variance of the reverse process p_theta(x_{t-1} | x_t)."""
    #     pred_noise = self.model(x, t, attr, prototype)
    #     x_recon = self.predict_start_from_noise(x, t, pred_noise) # Predict x0
    #     model_mean, posterior_variance, posterior_log_variance = self.q_posterior(x_recon, x, t)
    #     return model_mean, posterior_log_variance

    # def p_sample(self, x, t, attr, prototype, start_end_info):
    #     """Sample x_{t-1} from the model p_theta(x_{t-1} | x_t) (DDPM step)."""
    #     b = x.shape[0]
    #     model_mean, model_log_variance = self.p_mean_variance(x, t, attr, prototype)
    #     noise = torch.randn_like(x)

    #     nonzero_mask = (1 - (t == 0).float()).reshape(b, *((1,) * (len(x.shape) - 1))) # No noise when t=0
    #     x = model_mean + nonzero_mask * (0.5 * model_log_variance).exp() * noise

    #     # Fix the first and last point for trajectory interpolation
    #     x[:, :, 0] = start_end_info[:, :, 0]
    #     x[:, :, -1] = start_end_info[:, :, -1]
    #     return x

    def p_sample_loop(self, test_x0, attr, prototype, num_steps=None, velocity_prototypes=None, *args, **kwargs):
        """Simple Euler solver for Flow Matching sampling.
        
        Generates x_1 (filled trajectory) from x_0 (pure Gaussian noise) by integrating
        the velocity field using Euler's method.
        
        Algorithm:
        1. Start at t=0 with x_0 = pure Gaussian noise
        2. Iterate N steps (default N=10), each step:
           - Predict velocity: v_θ(x_t, t, J_c)
           - Update: x_{t+dt} = x_t + dt * v_θ(x_t, t, J_c)
           - Enforce start/end point constraints via mask
        3. Final x_1 at t=1 is the filled trajectory
        
        Args:
            test_x0 (torch.Tensor): Ground truth data for start/end points, 
                                   shape (batch_size, num_features, traj_length)
            attr (torch.Tensor): Masked trajectory data (start/end points only),
                               shape (batch_size, num_features, traj_length)
            prototype (torch.Tensor): Joint condition J_c (flow-aware prototypes),
                                     shape (batch_size, prototype_embedding_dim)
            num_steps (int, optional): Number of Euler steps. Defaults to 10.
        
        Returns:
            torch.Tensor: Generated trajectory x_1, shape (batch_size, num_features, traj_length)
        """
        batch_size = attr.shape[0]
        device = attr.device
        
        # Number of Euler steps (default: 10 for fast inference)
        if num_steps is None:
            num_steps = self.num_sampling_steps
        
        # Initialize: start at t=0 with pure Gaussian noise x_0
        x = torch.randn(attr.shape, requires_grad=False, device=device)
        start_end_info = test_x0.clone()  # Contains the ground truth start and end points
        
        # Enforce start/end point constraints from the beginning
        x[:, :, 0] = start_end_info[:, :, 0]  # Fix start point
        x[:, :, -1] = start_end_info[:, :, -1]  # Fix end point
        
        # Time step size: dt = 1/N
        dt = 1.0 / num_steps
        # Time points from 0 to 1: [0, dt, 2*dt, ..., 1]
        times = torch.linspace(0.0, 1.0, num_steps + 1, device=device)
        
        # Euler integration: x_{t+dt} = x_t + dt * v_θ(x_t, t, J_c)
        for i in range(num_steps):
            t = times[i]  # Current time step
            t_tensor = torch.full((batch_size,), t.item(), dtype=torch.float32, device=device)
            
            # Predict velocity field at current time step with joint condition J_c
            # Use velocity_prototypes for dynamic matching if available
            v_pred = self.model(x, t_tensor, attr, prototype, velocity_prototypes=velocity_prototypes)
            
            # Euler step: x_{t+dt} = x_t + dt * v_pred
            x = x + dt * v_pred
            
            # Enforce start/end point constraints via mask after each step
            # This ensures the start and end points remain fixed throughout the integration
            x[:, :, 0] = start_end_info[:, :, 0]  # Mask: force start point
            x[:, :, -1] = start_end_info[:, :, -1]  # Mask: force end point
        
        # Return x_1 (final state at t=1) as the filled trajectory
        return x

    # --------------------- Deprecated DDIM Sampling Methods (kept for reference) ---------------------
    # The following methods are no longer used in Flow Matching but kept for reference
    
    # def ddim_sample(self, x, t, t_prev, attr, prototype, start_end_info, eta=0.0):
    #     """
    #     DDIM sampling step from t to t_prev.
    #     eta: Controls stochasticity. 0 for DDIM (deterministic), 1 for DDPM-like (stochastic).
    #     """
    #     # Ensure model is on the same device as x
    #     self.model.to(x.device)
    #     
    #     pred_noise = self.model(x, t, attr, prototype)
    #     x_0_pred = self.predict_start_from_noise(x, t, pred_noise)
    #     
    #     x_0_pred[:, :, 0] = start_end_info[:, :, 0]
    #     x_0_pred[:, :, -1] = start_end_info[:, :, -1]
    #     
    #     alpha_cumprod_t = extract(self.alpha_cumprod, t, x.shape)
    #     alpha_cumprod_t_prev = extract(self.alpha_cumprod, t_prev, x.shape) if t_prev.all() >= 0 else torch.ones_like(alpha_cumprod_t)
    #     
    #     sigma_t = eta * torch.sqrt((1 - alpha_cumprod_t_prev) / (1 - alpha_cumprod_t) * (1 - alpha_cumprod_t / alpha_cumprod_t_prev))
    #     
    #     c1 = torch.sqrt(alpha_cumprod_t_prev)
    #     c2 = torch.sqrt(1 - alpha_cumprod_t_prev - sigma_t**2)
    #     
    #     noise_cond = torch.zeros_like(x)
    #     if eta > 0:
    #         noise_cond = torch.randn_like(x)
    #         noise_cond[:, :, 0] = 0
    #         noise_cond[:, :, -1] = 0
    #     
    #     x_prev = c1 * x_0_pred + c2 * pred_noise + sigma_t * noise_cond
    #     
    #     x_prev[:, :, 0] = start_end_info[:, :, 0]
    #     x_prev[:, :, -1] = start_end_info[:, :, -1]
    #     
    #     return x_prev
    #     
    # def ddim_sample_loop(self, test_x0, attr, prototype, num_steps=50, eta=0.0):
    #     """
    #     DDIM sampling loop. Can use fewer steps than original diffusion process.
    #     num_steps: Number of sampling steps (can be less than self.T).
    #     eta: Controls stochasticity (0 for deterministic, 1 for fully stochastic).
    #     """
    #     batch_size = attr.shape[0]
    #     device = attr.device # Assuming attr is on the correct device
    #     
    #     x = torch.randn(attr.shape, requires_grad=False, device=device)
    #     start_end_info = test_x0.clone()
    #     
    #     x[:, :, 0] = start_end_info[:, :, 0]
    #     x[:, :, -1] = start_end_info[:, :, -1]
    #     
    #     times = torch.linspace(self.T - 1, 0, num_steps + 1, device=device).long() # Ensure times tensor is on the same device
    #     
    #     for i in range(num_steps):
    #         t = times[i]
    #         t_next = times[i + 1]
    #         # Create full tensors for t and t_next for batch processing
    #         t_tensor = torch.full((batch_size,), t.item(), dtype=torch.long, device=device)
    #         t_next_tensor = torch.full((batch_size,), t_next.item(), dtype=torch.long, device=device)
    #         
    #         x = self.ddim_sample(x, t_tensor, t_next_tensor, attr, prototype, start_end_info, eta)
    #         
    #     return x

    # --------------------- Unified Sampling Entry Point ---------------------
    def sample(self, test_x0, attr, prototype, sampling_type='flow_matching', 
               num_steps=None, ddim_num_steps=None, ddim_eta=None, *args, **kwargs):
        """Generate samples using simple Euler solver for Flow Matching.

        This method uses a simple Euler solver to integrate the velocity field from t=0 to t=1.
        All diffusion model samplers (DDIM, PNDM, etc.) have been removed in favor of this
        straightforward Euler integration.

        Args:
            test_x0 (torch.Tensor): Tensor containing ground truth data, primarily used for start/end points.
            attr (torch.Tensor): Masked trajectory data (start/end points) for conditioning.
            prototype (torch.Tensor): Joint condition J_c (flow-aware prototypes) for conditioning.
            sampling_type (str, optional): 'flow_matching' (default). Kept for compatibility, not used.
            num_steps (int, optional): Number of Euler steps. Defaults to 10.
            ddim_num_steps (int, optional): Alias for num_steps, kept for compatibility with test scripts.
                                          Not used in Flow Matching (no DDIM).
            ddim_eta (float, optional): Not used in Flow Matching, kept for compatibility only.
        
        Returns:
            torch.Tensor: Generated trajectory at t=1, shape (batch_size, num_features, traj_length)
        """
        self.model.eval()  # Set model to evaluation mode for sampling
        with torch.no_grad():
            # Use ddim_num_steps if num_steps is not provided (for backward compatibility)
            if num_steps is None:
                if ddim_num_steps is not None:
                    num_steps = ddim_num_steps
                else:
                    num_steps = self.num_sampling_steps  # Default: 10
            
            # Simple Euler solver for Flow Matching (no DDIM/PNDM samplers)
            # Pass velocity_prototypes to p_sample_loop via kwargs
            velocity_prototypes = kwargs.get('velocity_prototypes', None)
            kwargs['velocity_prototypes'] = velocity_prototypes
            return self.p_sample_loop(test_x0, attr, prototype, num_steps=num_steps, *args, **kwargs)

    #----------------------------------training----------------------------------#
    # Deprecated: q_sample is no longer used in Flow Matching
    # Flow Matching uses compute_xt from utils.utils instead
    # def q_sample(self, x_start, t, noise):
    #     """Sample x_t from x_0 using q(x_t | x_0) = sqrt(alpha_bar_t)x_0 + sqrt(1-alpha_bar_t)noise."""
    #     sample = (
    #         extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start +
    #         extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
    #     )
    #     # Keep start and end points fixed during noising process as well (for interpolation task)
    #     sample[:, :, 0] = x_start[:, :, 0]
    #     sample[:, :, -1] = x_start[:, :, -1]
    #     return sample

    def p_losses(self, x_start, attr, prototype, t, weights=1.0, prototype_ids=None, trajectory_transformer=None,
                 velocity_prototypes=None, x_real_with_velocity=None):
        """Calculate the Contrastive Flow Matching loss with velocity manifold consistency.
        
        Flow Matching training with contrastive learning and velocity primitives:
        1. Sample noise x_noise from standard Gaussian
        2. Sample time t uniformly from [0, 1]
        3. Compute interpolation x_t = (1-t) * x_noise + t * x_start
        4. Compute target velocity v_target = x_start - x_noise
        5. Model predicts velocity field v_pred with positive condition (using velocity primitives if enabled)
        6. Compute loss_fm (MSE between v_pred and v_target)
        7. If contrastive learning is enabled, compute loss_delta_fm (ΔFM loss)
        8. If velocity prototypes are available, compute loss_vel_consist (velocity manifold consistency)
        
        Args:
            x_start (torch.Tensor): Real data samples
            attr (torch.Tensor): Attributes (masked trajectory data)
            prototype (torch.Tensor): Positive prototype embeddings
            t (torch.Tensor): Time steps in [0, 1]
            weights (float): Loss weights
            prototype_ids (torch.Tensor, optional): Prototype IDs for each sample, shape (batch_size,)
            trajectory_transformer (nn.Module, optional): TrajectoryTransformer model for getting hard negatives
            velocity_prototypes (torch.Tensor, optional): Velocity prototype bank, shape (K, 2)
            x_real_with_velocity (torch.Tensor, optional): Real trajectory with velocity features (7-dim),
                                                          shape (batch_size, seq_len, 7)
        
        Returns:
            tuple: (loss_fm, loss_delta_fm, loss_vel_consist) where:
                - loss_fm: Flow Matching loss
                - loss_delta_fm: ΔFM contrastive loss (0 if disabled)
                - loss_vel_consist: Velocity manifold consistency loss (0 if disabled)
        """
        # Sample noise from standard Gaussian distribution
        x_noise = torch.randn_like(x_start)
        # For interpolation, noise is not added to the fixed start/end points
        x_noise[:, :, 0] = 0
        x_noise[:, :, -1] = 0
        
        # Compute interpolated sample x_t using Flow Matching formula
        x_t = compute_xt(x_noise, x_start, t)
        
        # Compute target velocity field
        v_target = compute_target_velocity(x_start, x_noise)
        
        # Model predicts velocity field with positive condition (prototype)
        # Pass velocity_prototypes for dynamic matching (if available)
        v_pred = self.model(x_t, t, attr, prototype, velocity_prototypes=velocity_prototypes)
        
        # Base Flow Matching loss: MSE between predicted and target velocity
        # Excluding start/end points
        loss_fm = self.loss_fn(v_pred[:, :, 1:-1], v_target[:, :, 1:-1], weights)
        
        # Velocity Manifold Consistency Loss (if velocity prototypes are available)
        loss_vel_consist = torch.tensor(0.0, device=x_start.device, requires_grad=False)
        if velocity_prototypes is not None and x_real_with_velocity is not None:
            # Extract ground truth instantaneous velocities from real trajectory
            # x_real_with_velocity shape: (batch_size, seq_len, 7) with [time, lat, lng, Δlat, Δlng, Δlat/Δt, Δlng/Δt]
            # Dimensions 5 and 6 are Δlat/Δt and Δlng/Δt (velocities)
            v_gt_lat = x_real_with_velocity[:, :, 5]  # (batch_size, seq_len)
            v_gt_lng = x_real_with_velocity[:, :, 6]  # (batch_size, seq_len)
            v_gt = torch.stack([v_gt_lat, v_gt_lng], dim=1)  # (batch_size, 2, seq_len)
            
            # Sample velocities at interpolated time points (use middle points)
            v_gt_sampled = v_gt[:, :, 1:-1]  # (batch_size, 2, seq_len-2)
            
            # Compute distance from each ground truth velocity to all velocity prototypes
            # v_gt_sampled: (batch_size, 2, seq_len-2) -> reshape to (batch_size * (seq_len-2), 2)
            batch_size, _, seq_len_2 = v_gt_sampled.shape
            v_gt_flat = v_gt_sampled.permute(0, 2, 1).reshape(-1, 2)  # (batch_size * (seq_len-2), 2)
            
            # Normalize both velocities and prototypes to same scale space for fair comparison
            v_gt_flat_norm = F.normalize(v_gt_flat, p=2, dim=1)  # L2 normalize
            velocity_prototypes_norm = F.normalize(velocity_prototypes, p=2, dim=1)  # L2 normalize
            
            # Compute cosine distance instead of Euclidean (more robust to scale differences)
            # Cosine distance: 1 - cosine_similarity, ranges from [0, 2]
            # (batch_size * (seq_len-2), K)
            cosine_sim = torch.matmul(v_gt_flat_norm, velocity_prototypes_norm.t())  # Cosine similarity
            distances = 1 - cosine_sim  # Cosine distance
            
            # For each ground truth velocity, find the closest prototype
            min_distances = distances.min(dim=1)[0]  # (batch_size * (seq_len-2),)
            
            # Velocity manifold consistency loss: minimize distance to closest prototype
            loss_vel_consist = min_distances.mean()
        
        # Contrastive Flow Matching loss (Delta FM)
        loss_delta_fm = torch.tensor(0.0, device=x_start.device, requires_grad=False)
        
        if prototype_ids is not None and trajectory_transformer is not None:
            # Optimized: Use batch hard negative lookup (matrix operations instead of loops)
            # This is much faster for large batches
            hard_negative_prototypes = trajectory_transformer.get_batch_hard_negative_conds(prototype_ids)
            
            # Predict velocity with hard negative condition (same x_t and t, different prototype)
            v_neg_pred = self.model(x_t, t, attr, hard_negative_prototypes)
            
            # ΔFM (Delta Flow Matching) loss using negative cosine similarity
            # This is more effective than MSE for separating flow directions of similar paths
            # (e.g., left turn vs right turn at the same intersection)
            # 
            # Cosine similarity focuses on the direction/directionality of flow fields rather than
            # their magnitude, which is crucial for distinguishing trajectories with the same
            # start/end points but different intentions.
            #
            # When two prototypes are very close in representation space, this loss strongly
            # constrains the model to separate their flow fields by making them point in different
            # directions (different angles), effectively solving the ambiguity problem at intersections.
            
            # Exclude start/end points (same as base Flow Matching loss)
            v_pred_masked = v_pred[:, :, 1:-1]  # (batch_size, num_features, traj_length-2)
            v_neg_pred_masked = v_neg_pred[:, :, 1:-1]  # (batch_size, num_features, traj_length-2)
            
            # Flatten spatial dimensions for cosine similarity calculation
            # Reshape to (batch_size, num_features * (traj_length-2))
            batch_size = v_pred_masked.shape[0]
            v_pred_flat = v_pred_masked.reshape(batch_size, -1)  # (batch_size, num_features * (traj_length-2))
            v_neg_pred_flat = v_neg_pred_masked.reshape(batch_size, -1)  # (batch_size, num_features * (traj_length-2))
            
            # Compute cosine similarity between positive and negative flow predictions
            # cosine_similarity returns values in [-1, 1], where 1 means identical direction
            cosine_sim = F.cosine_similarity(v_pred_flat, v_neg_pred_flat, dim=1)  # (batch_size,)
            
            # ΔFM loss: 1 - cosine similarity
            # When flows are similar (cosine_sim → 1), loss is small (→ 0)
            # When flows are different (cosine_sim → -1), loss is large (→ 2)
            loss_delta_fm = torch.mean(1 - cosine_sim)
        
        return loss_fm, loss_delta_fm, loss_vel_consist

    def trainer(self, x, attr, prototype, weights=1.0, prototype_ids=None, trajectory_transformer=None,
                velocity_prototypes=None, x_real_with_velocity=None):
        """Performs a single training step for Contrastive Flow Matching with velocity primitives.
        
        Args:
            x (torch.Tensor): Real data samples
            attr (torch.Tensor): Attributes (masked trajectory data)
            prototype (torch.Tensor): Positive prototype embeddings
            weights (float): Loss weights
            prototype_ids (torch.Tensor, optional): Prototype IDs for each sample, shape (batch_size,)
            trajectory_transformer (nn.Module, optional): TrajectoryTransformer model for getting hard negatives
            velocity_prototypes (torch.Tensor, optional): Velocity prototype bank, shape (K, 2)
            x_real_with_velocity (torch.Tensor, optional): Real trajectory with velocity features (7-dim)
        
        Returns:
            tuple: (loss_fm, loss_delta_fm, loss_vel_consist) - Flow Matching, ΔFM, and velocity manifold losses
        """
        self.model.train() # Set model to training mode
        batch_size = len(x)
        # Sample continuous time steps uniformly from [0, 1]
        t = torch.rand(batch_size, device=x.device)
        return self.p_losses(x, attr, prototype, t, weights, prototype_ids, trajectory_transformer,
                            velocity_prototypes=velocity_prototypes, x_real_with_velocity=x_real_with_velocity)

    def forward(self, test_x0, attr, prototype, sampling_type='flow_matching', 
                num_steps=None, ddim_num_steps=50, ddim_eta=0.0, *args, **kwargs):
        """Default forward pass calls the unified sampling method."""
        return self.sample(test_x0, attr, prototype, 
                           sampling_type=sampling_type, 
                           num_steps=num_steps,
                           ddim_num_steps=ddim_num_steps, 
                           ddim_eta=ddim_eta, 
                           *args, **kwargs)
