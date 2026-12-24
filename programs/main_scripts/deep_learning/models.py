"""Neural network architectures for tabular Higgs classification.

All models share one contract: input ``(batch, input_dim)`` float tensor in,
raw logit of shape ``(batch, 1)`` out (no sigmoid; ``BCEWithLogitsLoss``
applies it in a numerically stable way). ``build_model`` is the single factory
entry point; adding an architecture means adding one class and one registry
entry here.
"""

from typing import Any, Dict

import torch
from torch import nn


class MLP(nn.Module):
    """Plain multi-layer perceptron: Linear -> GELU -> Dropout per hidden layer."""

    def __init__(self, input_dim: int, hidden_sizes=(256, 128, 64), dropout: float = 0.2, **_ignored):
        super().__init__()
        layers = []
        prev = input_dim
        for size in hidden_sizes:
            layers += [nn.Linear(prev, int(size)), nn.GELU(), nn.Dropout(float(dropout))]
            prev = int(size)
        layers.append(nn.Linear(prev, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(float(dropout))
        self.activation = nn.GELU()

    def forward(self, x):
        residual = x
        x = self.activation(self.norm1(self.fc1(x)))
        x = self.dropout(x)
        x = self.norm2(self.fc2(x))
        return self.activation(x + residual)


class ResNetMLP(nn.Module):
    """MLP with residual blocks (stem -> N blocks -> head)."""

    def __init__(self, input_dim: int, width: int = 256, blocks: int = 3, dropout: float = 0.15, **_ignored):
        super().__init__()
        self.stem = nn.Linear(input_dim, int(width))
        self.blocks = nn.Sequential(*[_ResidualBlock(int(width), float(dropout)) for _ in range(int(blocks))])
        self.head = nn.Sequential(nn.LayerNorm(int(width)), nn.GELU(), nn.Linear(int(width), 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class FTTransformer(nn.Module):
    """Feature-tokenizer Transformer (FT-Transformer) for numeric tabular data.

    Each feature gets its own linear tokenizer embedding; a learned CLS token
    is prepended and the Transformer encoder mixes information across features
    via self-attention. The CLS representation feeds a small classification head.
    """

    def __init__(
        self,
        input_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.15,
        **_ignored,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.tokenizer_weight = nn.Parameter(torch.empty(int(input_dim), self.d_model))
        self.tokenizer_bias = nn.Parameter(torch.zeros(int(input_dim), self.d_model))
        nn.init.normal_(self.tokenizer_weight, std=0.02)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.d_model))
        nn.init.normal_(self.cls_token, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=int(layers))
        self.head_norm = nn.LayerNorm(self.d_model)
        self.head = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.d_model // 2, 1),
        )

    def forward(self, x):
        # x: (batch, n_features) -> tokens: (batch, n_features, d_model)
        tokens = x.unsqueeze(-1) * self.tokenizer_weight + self.tokenizer_bias
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        encoded = self.encoder(tokens)
        return self.head(self.head_norm(encoded[:, 0]))


ARCHITECTURES = {
    "mlp": MLP,
    "resnet": ResNetMLP,
    "ft_transformer": FTTransformer,
}


def build_model(name: str, input_dim: int, arch_cfg: Dict[str, Any]) -> nn.Module:
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture {name!r}; choices: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[name](input_dim=int(input_dim), **dict(arch_cfg))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
