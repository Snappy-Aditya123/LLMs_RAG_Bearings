import torch
from torch import nn


class BearingCNN(nn.Module):
    def __init__(self, num_tokens=128):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(1, 32, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),

            # Block 2
            nn.Conv1d(32, 64, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=9, padding=4, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Block 3
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=4),

            # Block 4
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )

        # Temporal token compression
        self.token_pool = nn.AdaptiveAvgPool1d(num_tokens)

    def forward(self, windows):
        # Input: (B, 1, 16000)

        x = self.features(windows)
        # (B, 128, 250)

        x = self.token_pool(x)
        # (B, 128, num_tokens)

        embedding = x.transpose(1, 2)
        # (B, num_tokens, 128)

        return embedding


class OperatingConditionMLP(nn.Module):
    def __init__(self, pooled_size=16, num_classes=32):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool1d(pooled_size)

        self.mlp = nn.Sequential(
            nn.Linear(4, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
        )

        self.logits = nn.Sequential(
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, num_classes)

        )

    def forward(self, medium_signals, temperature, return_logits=False):
        # medium_signals: (B, W, 3, 1000)
        # temperature:    (B, W, 1)

        B, W, C, L = medium_signals.shape

        # Combine batch and window dimensions
        x = medium_signals.reshape(B * W, C, L)
        # (B*W, 3, 1000)

        # Reduce temporal resolution
        x = self.pool(x)
        # (B*W, 3, 16)

        # Convert to temporal tokens
        x = x.transpose(1, 2)
        # (B*W, 16, 3)

        # Broadcast temperature across temporal positions
        temp = temperature.reshape(B * W, 1, 1)
        temp = temp.expand(-1, x.size(1), -1)
        # (B*W, 16, 1)

        # Concatenate operating features
        x = torch.cat([x, temp], dim=-1)
        # (B*W, 16, 4)

        # Encode each temporal position
        embedding = self.mlp(x)
        # (B*W, 16, 128)

        embedding = embedding.reshape(B, W, -1, 128)
        # (B, W, 16, 128)

        if return_logits:
            logits = self.logits(embedding)
            # (B, W, 16, num_classes)

            return embedding, logits

        return embedding



class MultimodalFusion(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        num_heads=4,
        num_latents=8,
        dropout=0.1
    ):
        super().__init__()

        # Learnable fusion queries
        self.latent_queries = nn.Parameter(
            torch.randn(1, num_latents, embed_dim) * 0.02
        )

        # Modality identification embeddings
        self.modality_embeddings = nn.Parameter(
            torch.randn(4, embed_dim) * 0.02
        )

        # Input normalization
        self.input_norm = nn.LayerNorm(embed_dim)
        self.query_norm = nn.LayerNorm(embed_dim)

        # Latent queries attend to all sensor tokens
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.cross_norm = nn.LayerNorm(embed_dim)

        # Interaction between fusion tokens
        self.self_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.self_norm = nn.LayerNorm(embed_dim)

        # Feedforward network
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim)
        )

        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.output_norm = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        vibration,
        current_1,
        current_2,
        operating
    ):
        # vibration: (B, W, 64, 128)
        # current_1: (B, W, 64, 128)
        # current_2: (B, W, 64, 128)
        # operating: (B, W, 16, 128)

        B, W, _, D = vibration.shape

        # Add modality identification
        vibration = vibration + self.modality_embeddings[0]
        current_1 = current_1 + self.modality_embeddings[1]
        current_2 = current_2 + self.modality_embeddings[2]
        operating = operating + self.modality_embeddings[3]

        # Concatenate all modality tokens
        tokens = torch.cat(
            [vibration, current_1, current_2, operating],
            dim=2
        )
        # (B, W, 208, 128)

        # Process every temporal window independently
        tokens = tokens.reshape(B * W, -1, D)
        # (B*W, 208, 128)

        tokens = self.input_norm(tokens)

        # Expand learnable latent queries
        queries = self.latent_queries.expand(B * W, -1, -1)
        # (B*W, 8, 128)

        # Cross-attention
        attended, _ = self.cross_attention(
            query=self.query_norm(queries),
            key=tokens,
            value=tokens,
            need_weights=False
        )
        # (B*W, 8, 128)

        # Residual connection + normalization
        x = self.cross_norm(
            queries + self.dropout(attended)
        )

        # Self-attention between latent fusion tokens
        attended, _ = self.self_attention(
            query=x,
            key=x,
            value=x,
            need_weights=False
        )

        x = self.self_norm(
            x + self.dropout(attended)
        )

        # Feedforward network
        x = self.ffn_norm(
            x + self.dropout(self.ffn(x))
        )
        # (B*W, 8, 128)

        # Aggregate fusion tokens
        x = x.mean(dim=1)
        # (B*W, 128)

        x = self.output_norm(x)

        # Restore temporal dimension
        x = x.reshape(B, W, D)
        # (B, W, 128)

        return x

class TemporalAttention(nn.Module):
    def __init__(
        self,
        num_classes: int,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        max_windows=64
    ):
        super().__init__()

        # Learnable recording-level classification token
        self.cls_token = nn.Parameter(
            torch.randn(1, 1, embed_dim) * 0.02
        )

        # Learnable temporal positional embeddings
        self.pos_embedding = nn.Parameter(
            torch.randn(1, max_windows + 1, embed_dim) * 0.02
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.temporal_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False
        )

        self.norm = nn.LayerNorm(embed_dim)

        # Optional classification head
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, embeddings, return_logits=False):
        # embeddings: (B, W, 128)

        B, W, D = embeddings.shape # noqa

        if W + 1 > self.pos_embedding.size(1):
            raise ValueError("Number of windows exceeds max_windows")

        # Add recording-level CLS token
        cls = self.cls_token.expand(B, -1, -1)

        x = torch.cat([cls, embeddings], dim=1)
        # (B, W+1, 128)

        # Add temporal positional information
        x = x + self.pos_embedding[:, :W + 1, :]

        # Temporal self-attention
        x = self.temporal_encoder(x)
        # (B, W+1, 128)

        x = self.norm(x)

        # Recording-level embedding
        recording_embedding = x[:, 0, :]
        # (B, 128)

        if return_logits:
            logits = self.classifier(recording_embedding)
            # (B, num_classes)

            return recording_embedding, logits

        return recording_embedding




# final model 

class BearingFaultModel(nn.Module):

    def __init__(
        self,
        num_classes,
        num_tokens=64,
        embed_dim=128
    ):
        super().__init__()

        # Independent high-frequency encoders
        self.vibration_cnn = BearingCNN(
            num_tokens=num_tokens
        )

        self.current_1_cnn = BearingCNN(
            num_tokens=num_tokens
        )

        self.current_2_cnn = BearingCNN(
            num_tokens=num_tokens
        )

        # Operating condition encoder
        self.operating_mlp = OperatingConditionMLP(
            pooled_size=16,
            num_classes=num_classes
        )

        # Multimodal fusion
        self.fusion = MultimodalFusion(
            embed_dim=embed_dim,
            num_heads=4,
            num_latents=8
        )

        # Temporal attention
        self.temporal = TemporalAttention(
            num_classes=num_classes,
            embed_dim=embed_dim
        )

    def encode_high_channel(self, signal, cnn):

        B, W, L = signal.shape

        # Combine batch and temporal windows
        signal = signal.reshape(B * W, 1, L)

        # CNN encoding
        embedding = cnn(signal)

        # Restore temporal dimension
        embedding = embedding.reshape(
            B, W, embedding.size(1), embedding.size(2)
        )

        return embedding

    def forward(
        self,
        vibration,
        current_1,
        current_2,
        medium_signals,
        temperature,
        return_logits=False
    ):

        # High-frequency embeddings
        vibration = self.encode_high_channel(
            vibration, self.vibration_cnn
        )

        current_1 = self.encode_high_channel(
            current_1, self.current_1_cnn
        )

        current_2 = self.encode_high_channel(
            current_2, self.current_2_cnn
        )

        # Operating embeddings
        operating = self.operating_mlp(
            medium_signals,
            temperature
        )

        # Fuse sensor modalities
        fused = self.fusion(
            vibration,
            current_1,
            current_2,
            operating
        )

        # Recording-level temporal attention
        return self.temporal(
            fused,
            return_logits=return_logits
        )