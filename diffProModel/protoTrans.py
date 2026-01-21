import torch
import torch.nn as nn
import torch.nn.functional as F

class TrajectoryTransformer(nn.Module):
    """Transformer model to learn flow-aware trajectory embeddings and a set of learnable prototypes.
    
    This model now supports flow-aware prototype learning by incorporating instantaneous 
    displacement features (Δlat, Δlng) and velocity features (Δlat/Δt, Δlng/Δt) in addition 
    to coordinates (lat, lng). The input dimension should be 7: [time, lat, lng, Δlat, Δlng, Δlat/Δt, Δlng/Δt].
    """
    def __init__(self, input_dim, embed_dim, num_layers, num_heads, forward_dim, seq_len, n_cluster, dropout=0.1):
        """Initializes the TrajectoryTransformer.

        Args:
            input_dim (int): Dimension of the input trajectory points. 
                            Should be 7 for flow-aware input: [time, lat, lng, Δlat, Δlng, Δlat/Δt, Δlng/Δt].
            embed_dim (int): Dimension of the embeddings within the transformer.
            num_layers (int): Number of transformer encoder layers.
            num_heads (int): Number of attention heads in the transformer.
            forward_dim (int): Dimension of the feed-forward network in transformer layers.
            seq_len (int): Length of the input trajectory sequences.
            n_cluster (int): Number of prototypes to learn.
            dropout (float, optional): Dropout rate. Defaults to 0.1.
        """
        super(TrajectoryTransformer, self).__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim

        self.linear_projection = nn.Linear(input_dim, embed_dim)

        # Positional embedding for the sequence
        self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, embed_dim))
        
        # Standard Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=forward_dim, dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Layer Normalization layers
        self.layer_norm1 = nn.LayerNorm(embed_dim)
        self.layer_norm2 = nn.LayerNorm(embed_dim) 
        self.layer_norm_features = nn.LayerNorm(embed_dim)
        
        # Handle n_cluster: can be integer or tuple (trajectory_prototypes, velocity_primitives)
        if hasattr(n_cluster, '__iter__') and not isinstance(n_cluster, str):
            # If n_cluster is a tuple/list, use first element for trajectory prototypes
            n_trajectory_prototypes = n_cluster[0] if len(n_cluster) > 0 else n_cluster
            n_velocity_primitives = n_cluster[1] if len(n_cluster) > 1 else n_cluster[0]
        else:
            # If n_cluster is an integer, use same value for both
            n_trajectory_prototypes = n_cluster
            n_velocity_primitives = n_cluster
        
        # Store n_cluster as trajectory prototypes count (for backward compatibility)
        self.n_cluster = n_trajectory_prototypes
        
        # Learnable prototypes (trajectory-level, global intent)
        self.prototypes = nn.Parameter(torch.randn(n_trajectory_prototypes, embed_dim))
        
        # Velocity Prototype Bank (motion primitives for fine-grained step-wise guidance)
        # These represent typical velocity patterns: "slow left turn", "high-speed straight", "waiting at signal", etc.
        # Note: use_velocity_primitives is checked in Guide_UNet, here we always create them
        # The actual usage is controlled by config.model.use_velocity_primitives
        self.n_velocity_primitives = n_velocity_primitives
        # Velocity primitives: P_vel ∈ R^{K×2} (for Δlat, Δlng)
        self.velocity_prototypes = nn.Parameter(torch.randn(n_velocity_primitives, 2))

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initializes weights of the linear layers, transformer components, and prototypes."""
        nn.init.xavier_uniform_(self.linear_projection.weight)
        if self.linear_projection.bias is not None:
            nn.init.zeros_(self.linear_projection.bias)
        
        # Initialize transformer layers (already done by PyTorch's default, but can be overridden)
        for layer in self.transformer_encoder.layers:
            nn.init.xavier_uniform_(layer.linear1.weight)
            if layer.linear1.bias is not None: nn.init.zeros_(layer.linear1.bias)
            nn.init.xavier_uniform_(layer.linear2.weight)
            if layer.linear2.bias is not None: nn.init.zeros_(layer.linear2.bias)
            # Self-attention weights are more complex (in_proj_weight, out_proj.weight)
            # Default Pytorch init is usually fine for these.
            if hasattr(layer.self_attn, 'in_proj_weight') and layer.self_attn.in_proj_weight is not None:
                 nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            if hasattr(layer.self_attn, 'in_proj_bias') and layer.self_attn.in_proj_bias is not None:
                 nn.init.zeros_(layer.self_attn.in_proj_bias)
            if hasattr(layer.self_attn.out_proj, 'weight') and layer.self_attn.out_proj.weight is not None:
                 nn.init.xavier_uniform_(layer.self_attn.out_proj.weight)
            if hasattr(layer.self_attn.out_proj, 'bias') and layer.self_attn.out_proj.bias is not None:
                 nn.init.zeros_(layer.self_attn.out_proj.bias)

        # Initialize prototypes (e.g., Xavier uniform)
        nn.init.xavier_uniform_(self.prototypes.data)
        
        # Initialize velocity prototypes with values matching normalized velocity feature scale
        # Use larger std to match normalized velocity feature scale (typically [-1, 1] after normalization)
        if self.velocity_prototypes is not None:
            nn.init.normal_(self.velocity_prototypes.data, mean=0.0, std=0.5)  # Increased from 0.1 to 0.5

    def forward(self, x):
        """Forward pass of the TrajectoryTransformer.

        Args:
            x (torch.Tensor): Input trajectory batch, shape (batch_size, seq_len, input_dim).
                             Now supports flow-aware input with displacement and velocity features: 
                             [time, lat, lng, Δlat, Δlng, Δlat/Δt, Δlng/Δt] (input_dim=7).

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 
                - prototypes (torch.Tensor): Learned flow-aware prototypes, shape (n_cluster, embed_dim).
                - features (torch.Tensor): Trajectory features with velocity information, shape (batch_size, embed_dim).
        """
        batch_size, seq_len, _ = x.size()
        
        x = self.linear_projection(x)  # Project to (batch_size, seq_len, embed_dim)
        x = self.layer_norm1(x)      # Apply layer normalization
        x = x + self.pos_embedding[:, :seq_len, :] # Add positional embedding
        
        x = self.transformer_encoder(x) # Input: (batch_size, seq_len, embed_dim)
        
        x = self.layer_norm2(x)  # Apply layer normalization after transformer
        
        # Aggregate features from the sequence (e.g., by summing along sequence length)
        # These features now contain velocity/displacement information, making them flow-aware
        features = x.sum(dim=1)  # (batch_size, embed_dim)
        features = self.layer_norm_features(features) # Normalize aggregated features
        
        # The first returned value `prototypes_from_transformer` in train.py was from the old `output_layer`.
        # Now we return the learnable self.prototypes, which are flow-aware due to input features.
        return self.prototypes, features
    
    def find_hard_negative_prototype(self, current_proto_id):
        """
        Find hard negative prototype ID (closest prototype with different ID).
        
        This method is specifically designed for ΔPro-Flow to handle cases where trajectories
        have the same start and end points but different intentions (e.g., left turn vs right turn
        at the same intersection). It finds the prototype that is closest in representation space
        but has a different ID, which is the hardest negative sample to distinguish.
        
        The method computes Euclidean distances between the current prototype and all other
        prototypes, then returns the ID of the closest prototype that has a different ID.
        This ensures that when two prototypes are very close in representation space, the model
        will be strongly constrained to separate their flow fields.
        
        Args:
            current_proto_id (int): Current positive sample's prototype ID (0-indexed).
        
        Returns:
            int: Hard negative prototype ID (0-indexed)
        """
        if current_proto_id < 0 or current_proto_id >= self.n_cluster:
            raise ValueError(f"current_proto_id must be in range [0, {self.n_cluster-1}], got {current_proto_id}")
        
        # Get current prototype vector
        current_prototype = self.prototypes[current_proto_id]  # (embed_dim,)
        
        # Compute Euclidean distances to all prototypes
        # self.prototypes shape: (n_cluster, embed_dim)
        # current_prototype shape: (embed_dim,)
        # distances shape: (n_cluster,)
        distances = torch.norm(self.prototypes - current_prototype.unsqueeze(0), dim=1)
        
        # Create a mask to exclude the current prototype
        mask = torch.ones(self.n_cluster, dtype=torch.bool, device=self.prototypes.device)
        mask[current_proto_id] = False
        
        # Find the closest prototype with different ID using topk or sort
        # Method 1: Using masked distances with argmin
        masked_distances = distances.clone()
        masked_distances[~mask] = float('inf')  # Set current prototype distance to inf
        
        # Get the index of the closest prototype (hard negative)
        hard_negative_id = torch.argmin(masked_distances).item()
        
        return hard_negative_id
    
    def get_hard_negative_cond(self, prototype_id):
        """
        Get hard negative prototype (closest prototype with different ID).
        
        This method computes the Euclidean distance between the current prototype and all other
        prototypes, then returns the feature vector of the closest prototype that has a different ID.
        This is used for ΔFM (Delta Flow Matching) training.
        
        Args:
            prototype_id (int): Current positive sample's prototype ID (0-indexed).
        
        Returns:
            torch.Tensor: Hard negative prototype feature vector, shape (embed_dim,)
        """
        # Use find_hard_negative_prototype to get the ID, then return the feature vector
        hard_negative_id = self.find_hard_negative_prototype(prototype_id)
        return self.prototypes[hard_negative_id]
    
    def get_batch_hard_negative_conds(self, prototype_ids):
        """
        Get hard negative prototypes for a batch (optimized batch version).
        
        This method efficiently computes hard negative prototypes for a batch of samples
        using matrix operations instead of loops. It computes all pairwise distances once
        and selects the closest prototype (with different ID) for each sample in the batch.
        
        Args:
            prototype_ids (torch.Tensor): Batch of prototype IDs, shape (batch_size,)
                                         Values should be in range [0, n_cluster-1]
        
        Returns:
            torch.Tensor: Batch of hard negative prototype feature vectors, 
                         shape (batch_size, embed_dim)
        """
        if prototype_ids.dim() != 1:
            raise ValueError(f"prototype_ids must be 1D tensor, got shape {prototype_ids.shape}")
        
        batch_size = prototype_ids.shape[0]
        device = self.prototypes.device
        
        # Get current prototypes for the batch: (batch_size, embed_dim)
        current_prototypes = self.prototypes[prototype_ids]  # (batch_size, embed_dim)
        
        # Compute pairwise distances: (batch_size, n_cluster)
        # Use broadcasting: current_prototypes.unsqueeze(1) -> (batch_size, 1, embed_dim)
        #                   self.prototypes.unsqueeze(0) -> (1, n_cluster, embed_dim)
        #                   diff -> (batch_size, n_cluster, embed_dim)
        #                   norm -> (batch_size, n_cluster)
        diff = current_prototypes.unsqueeze(1) - self.prototypes.unsqueeze(0)  # (batch_size, n_cluster, embed_dim)
        distances = torch.norm(diff, dim=2)  # (batch_size, n_cluster)
        
        # Create mask to exclude current prototypes: set distance to self to inf
        # Create indices: (batch_size, n_cluster)
        indices = torch.arange(self.n_cluster, device=device).unsqueeze(0).expand(batch_size, -1)
        # Mask where prototype_id == index (same prototype)
        mask = (indices == prototype_ids.unsqueeze(1))  # (batch_size, n_cluster)
        distances = distances.clone()  # Clone to avoid in-place modification
        distances[mask] = float('inf')
        
        # Find closest (hard negative) for each sample: (batch_size,)
        hard_negative_ids = torch.argmin(distances, dim=1)  # (batch_size,)
        
        # Return hard negative prototype vectors: (batch_size, embed_dim)
        return self.prototypes[hard_negative_ids]
    
    def get_all_prototypes(self):
        """
        Get all prototype embeddings.
        
        Returns:
            torch.Tensor: All prototype embeddings, shape (n_cluster, embed_dim)
        """
        return self.prototypes
    
    def get_velocity_prototypes(self):
        """
        Get all velocity prototype primitives (motion primitives).
        
        Returns:
            torch.Tensor: All velocity prototypes, shape (n_velocity_primitives, 2)
                         Returns None if velocity primitives are disabled
        """
        return self.velocity_prototypes

