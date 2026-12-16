import torch
import torch.nn as nn


class VariableAttentionEmbedding(nn.Module):
    def __init__(self, input_dim=7, d_model=24):
        super().__init__()
        self.num_heads = 2
        self.head_dim = 2
        inner_dim = self.num_heads * self.head_dim
        self.q_proj = nn.Linear(4, inner_dim, bias=False)
        self.k_proj = nn.Linear(4, inner_dim, bias=False)
        self.v_proj = nn.Linear(4, inner_dim, bias=False)
        self.output_proj = nn.Linear(inner_dim, 4, bias=False)
        self.conv1x1 = nn.Conv1d(input_dim, d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(d_model)

    def attention(self, x):
        b, s, v = x.shape
        x_feat = x.transpose(1, 2)
        q = self.q_proj(x_feat).reshape(b, v, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_feat).reshape(b, v, self.num_heads, self.head_dim).transpose(1, 2)
        values = self.v_proj(x_feat).reshape(b, v, self.num_heads, self.head_dim).transpose(1, 2)
        weights = torch.softmax(q @ k.transpose(-2, -1) / self.head_dim ** 0.5, dim=-1)
        return weights, values

    def forward(self, x):
        b, s, v = x.shape
        weights, values = self.attention(x)
        attended = (weights @ values).transpose(1, 2).reshape(b, v, -1)
        attended = self.output_proj(attended).transpose(1, 2)
        x = self.norm1(x + attended)
        return self.norm2(self.conv1x1(x.transpose(1, 2)).transpose(1, 2))

    def get_attention_weights(self, x):
        weights, _ = self.attention(x)
        return weights.mean(dim=1)


class ConvFFN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.conv = nn.Conv1d(input_dim, output_dim, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(input_dim, 4, batch_first=True)
        self.ffn = ConvFFN(input_dim, output_dim)
        self.norm1 = nn.LayerNorm(input_dim)
        self.norm2 = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        attended, _ = self.attn(x, x, x, need_weights=False)
        x = self.norm1(x + self.dropout(attended))
        return self.norm2(self.ffn(x))


class TransformerWithFeatureOut(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_labels = 4
        self.embedding = VariableAttentionEmbedding()
        self.pos_encoding = nn.Parameter(torch.randn(1, 4, 24))
        self.transformer_layers = nn.ModuleList([
            TransformerBlock(24, 24),
            TransformerBlock(24, 24),
            TransformerBlock(24, 32)
        ])
        self.label_heads = nn.ModuleList([nn.Linear(32, 1) for _ in range(4)])

    def forward(self, x):
        x = self.embedding(x) + self.pos_encoding
        for layer in self.transformer_layers:
            x = layer(x)
        features = x.mean(dim=1)
        logits = torch.cat([head(features) for head in self.label_heads], dim=-1)
        return logits, features
