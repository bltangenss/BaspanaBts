"""Small tabular neural networks for the frozen Astana experiment.

The feature-token model is FT-Transformer-inspired, not a reproduction of the
published architecture or its tuning procedure. Eight original feature groups
become tokens; the 18 one-hot dummy columns are not independent tokens.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .predictor import NUMERIC, CATEGORICAL, PriceMLP


def canonical_model_config(config: dict[str, Any]) -> dict[str, Any]:
    """Validate a JSON-safe configuration and expand architecture defaults."""
    if not isinstance(config, dict):
        raise ValueError("Model configuration must be an object")
    kind = config.get("kind")
    defaults = {
        "original_mlp": {"kind": "original_mlp"},
        "residual_mlp": {"kind": "residual_mlp", "width": 96, "blocks": 3, "dropout": .1},
        "ft_transformer": {"kind": "ft_transformer", "d_token": 32, "heads": 4,
                           "blocks": 3, "ffn_dim": 64, "dropout": .1,
                           "attention": True, "pooling": "cls"},
    }
    if kind not in defaults or set(config) - set(defaults[kind]):
        raise ValueError("Unsupported model kind or configuration field")
    result = defaults[kind] | config
    for key in ("width", "blocks", "d_token", "heads", "ffn_dim"):
        if key in result and (type(result[key]) is not int or result[key] < 1):
            raise ValueError(f"{key} must be a positive integer")
    if "dropout" in result:
        if isinstance(result["dropout"], bool) or not isinstance(result["dropout"], (int, float)) or not 0 <= result["dropout"] < 1:
            raise ValueError("dropout must be in [0,1)")
        result["dropout"] = float(result["dropout"])
    if kind == "ft_transformer":
        if result["d_token"] % result["heads"]:
            raise ValueError("d_token must be divisible by heads")
        if type(result["attention"]) is not bool or result["pooling"] not in ("cls", "mean"):
            raise ValueError("Invalid attention or pooling specification")
        if not result["attention"] and result["pooling"] == "cls":
            raise ValueError("A CLS-only model without attention cannot read features")
    return result


def validate_dimensions(input_dim: int, category_sizes: list[int] | tuple[int, ...]) -> list[int]:
    if type(input_dim) is not int or input_dim < 1:
        raise ValueError("input_dim must be positive")
    if not isinstance(category_sizes, (list, tuple)) or len(category_sizes) != len(CATEGORICAL):
        raise ValueError("Exactly three category sizes in preprocessor order are required")
    if any(type(size) is not int or size < 1 for size in category_sizes):
        raise ValueError("Category sizes must be positive integers")
    if input_dim != len(NUMERIC) + sum(category_sizes):
        raise ValueError("Input dimension must equal five numeric plus categorical columns")
    return list(category_sizes)


class FeatureTokenizer(nn.Module):
    """Five scalar affine embeddings and three learned categorical embeddings."""
    def __init__(self, input_dim: int, category_sizes: list[int], d_token: int):
        super().__init__()
        self.category_sizes = validate_dimensions(input_dim, category_sizes)
        if type(d_token) is not int or d_token < 1:
            raise ValueError("d_token must be positive")
        self.input_dim = input_dim
        self.numeric_count = len(NUMERIC)
        self.numeric_weight = nn.Parameter(torch.empty(self.numeric_count, d_token))
        self.numeric_bias = nn.Parameter(torch.empty(self.numeric_count, d_token))
        self.category_weights = nn.ParameterList([nn.Parameter(torch.empty(size, d_token)) for size in category_sizes])
        self.category_bias = nn.Parameter(torch.empty(len(category_sizes), d_token))
        # Explicit shared initialization scale, fixed before any comparison.
        bound = 1 / math.sqrt(d_token)
        nn.init.uniform_(self.numeric_weight, -bound, bound)
        nn.init.uniform_(self.numeric_bias, -bound, bound)
        for weight in self.category_weights:
            nn.init.uniform_(weight, -bound, bound)
        nn.init.uniform_(self.category_bias, -bound, bound)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        if encoded.ndim != 2 or encoded.shape[1] != self.input_dim:
            raise ValueError(f"Expected encoded matrix with {self.input_dim} columns")
        numeric = encoded[:, :self.numeric_count, None] * self.numeric_weight + self.numeric_bias
        tokens = [numeric]
        offset = self.numeric_count
        for index, (size, weight) in enumerate(zip(self.category_sizes, self.category_weights)):
            embedding = encoded[:, offset:offset + size] @ weight + self.category_bias[index]
            tokens.append(embedding[:, None, :])
            offset += size
        return torch.cat(tokens, dim=1)


class PreNormTokenBlock(nn.Module):
    def __init__(self, d_token: int, heads: int, ffn_dim: int, dropout: float, attention: bool):
        super().__init__()
        self.has_attention = attention
        if attention:
            self.attention_norm = nn.LayerNorm(d_token)
            self.attention = nn.MultiheadAttention(d_token, heads, dropout=dropout, batch_first=True)
            self.attention_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(d_token)
        self.feedforward = nn.Sequential(nn.Linear(d_token, ffn_dim), nn.GELU(), nn.Dropout(dropout),
                                        nn.Linear(ffn_dim, d_token), nn.Dropout(dropout))

    def forward(self, tokens: torch.Tensor, *, return_attention: bool = False):
        attention_weights = None
        if self.has_attention:
            normalized = self.attention_norm(tokens)
            update, attention_weights = self.attention(normalized, normalized, normalized,
                                                        need_weights=return_attention, average_attn_weights=False)
            tokens = tokens + self.attention_dropout(update)
        tokens = tokens + self.feedforward(self.feedforward_norm(tokens))
        return (tokens, attention_weights) if return_attention else tokens


class FeatureTokenTransformer(nn.Module):
    def __init__(self, model_config: dict, input_dim: int, category_sizes: list[int]):
        super().__init__()
        self.model_config = canonical_model_config(model_config)
        cfg = self.model_config
        self.category_sizes = validate_dimensions(input_dim, category_sizes)
        self.input_dim = input_dim
        self.tokenizer = FeatureTokenizer(input_dim, category_sizes, cfg["d_token"])
        if cfg["pooling"] == "cls":
            self.cls_token = nn.Parameter(torch.empty(1, 1, cfg["d_token"]))
            nn.init.normal_(self.cls_token, std=.02)
        else:
            self.register_parameter("cls_token", None)
        self.blocks = nn.ModuleList([PreNormTokenBlock(cfg["d_token"], cfg["heads"], cfg["ffn_dim"],
                                                      cfg["dropout"], cfg["attention"]) for _ in range(cfg["blocks"])])
        self.final_norm = nn.LayerNorm(cfg["d_token"])
        self.head = nn.Linear(cfg["d_token"], 1)

    def encode_tokens(self, encoded: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(encoded)
        if self.cls_token is not None:
            tokens = torch.cat((self.cls_token.expand(len(encoded), -1, -1), tokens), dim=1)
        return tokens

    def _readout(self, tokens: torch.Tensor) -> torch.Tensor:
        # Both mean-pooling ablations aggregate the eight original feature groups.
        pooled = tokens[:, 0, :] if self.cls_token is not None else tokens.mean(dim=1)
        return self.head(self.final_norm(pooled)).squeeze(-1)

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_tokens(encoded)
        for block in self.blocks:
            tokens = block(tokens)
        return self._readout(tokens)

    def forward_with_attention(self, encoded: torch.Tensor):
        """Diagnostic only; attention is a network weight, not causal importance."""
        tokens = self.encode_tokens(encoded)
        weights = []
        for block in self.blocks:
            tokens, attention = block(tokens, return_attention=True)
            weights.append(attention)
        return self._readout(tokens), weights


class ResidualDenseBlock(nn.Module):
    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout),
                                    nn.Linear(width, width), nn.Dropout(dropout))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.layers(value)


class ResidualMLP(nn.Module):
    def __init__(self, model_config: dict, input_dim: int, category_sizes: list[int]):
        super().__init__()
        self.model_config = canonical_model_config(model_config)
        self.category_sizes = validate_dimensions(input_dim, category_sizes)
        self.input_dim = input_dim
        cfg = self.model_config
        self.input_layer = nn.Linear(input_dim, cfg["width"])
        self.blocks = nn.Sequential(*[ResidualDenseBlock(cfg["width"], cfg["dropout"]) for _ in range(cfg["blocks"])])
        self.head = nn.Sequential(nn.LayerNorm(cfg["width"]), nn.Linear(cfg["width"], 1))

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        if encoded.ndim != 2 or encoded.shape[1] != self.input_dim:
            raise ValueError(f"Expected encoded matrix with {self.input_dim} columns")
        return self.head(self.blocks(self.input_layer(encoded))).squeeze(-1)


def build_deep_model(config: dict[str, Any], input_dim: int, category_sizes: list[int]) -> nn.Module:
    """Factory shared by training, checkpoint loading and the teaching notebook."""
    config = canonical_model_config(config)
    category_sizes = validate_dimensions(input_dim, category_sizes)
    if config["kind"] == "ft_transformer":
        return FeatureTokenTransformer(config, input_dim, category_sizes)
    if config["kind"] == "residual_mlp":
        return ResidualMLP(config, input_dim, category_sizes)
    model = PriceMLP(input_dim)
    model.model_config = config
    model.input_dim = input_dim
    model.category_sizes = category_sizes
    return model
