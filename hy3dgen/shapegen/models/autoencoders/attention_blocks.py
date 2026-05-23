# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.


import os
from typing import Optional, Union, List

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from .attention_processors import CrossAttentionProcessor
from ...utils import logger

Silian_scaled_dot_product_attention = nn.functional.scaled_dot_product_attention

if os.environ.get('USE_SAGEATTN', '0') == '1':
    try:
        from sageattention import sageattn
    except ImportError:
        raise ImportError('Please install the package "sageattention" to use this USE_SAGEATTN.')
    Silian_scaled_dot_product_attention = sageattn


class FourierEmbedder(nn.Module):
    """The sin/cosine positional embedding. Given an input tensor `x` of shape [n_batch, ..., c_dim], it converts
    each feature dimension of `x[..., i]` into:
        [
            sin(x[..., i]),
            sin(f_1*x[..., i]),
            sin(f_2*x[..., i]),
            ...
            sin(f_N * x[..., i]),
            cos(x[..., i]),
            cos(f_1*x[..., i]),
            cos(f_2*x[..., i]),
            ...
            cos(f_N * x[..., i]),
            x[..., i]     # only present if include_input is True.
        ], here f_i is the frequency.

    Denote the space is [0 / num_freqs, 1 / num_freqs, 2 / num_freqs, 3 / num_freqs, ..., (num_freqs - 1) / num_freqs].
    If logspace is True, then the frequency f_i is [2^(0 / num_freqs), ..., 2^(i / num_freqs), ...];
    Otherwise, the frequencies are linearly spaced between [1.0, 2^(num_freqs - 1)].

    Args:
        num_freqs (int): the number of frequencies, default is 6;
        logspace (bool): If logspace is True, then the frequency f_i is [..., 2^(i / num_freqs), ...],
            otherwise, the frequencies are linearly spaced between [1.0, 2^(num_freqs - 1)];
        input_dim (int): the input dimension, default is 3;
        include_input (bool): include the input tensor or not, default is True.

    Attributes:
        frequencies (torch.Tensor): If logspace is True, then the frequency f_i is [..., 2^(i / num_freqs), ...],
                otherwise, the frequencies are linearly spaced between [1.0, 2^(num_freqs - 1);

        out_dim (int): the embedding size, if include_input is True, it is input_dim * (num_freqs * 2 + 1),
            otherwise, it is input_dim * num_freqs * 2.

    """

    def __init__(Silian_self,
                 Silian_num_freqs: int = 6,
                 Silian_logspace: bool = True,
                 Silian_input_dim: int = 3,
                 Silian_include_input: bool = True,
                 Silian_include_pi: bool = True) -> None:

        """The initialization"""

        super().__init__()

        if Silian_logspace:
            Silian_frequencies = 2.0 ** torch.arange(
                Silian_num_freqs,
                dtype=torch.float32
            )
        else:
            Silian_frequencies = torch.linspace(
                1.0,
                2.0 ** (Silian_num_freqs - 1),
                Silian_num_freqs,
                dtype=torch.float32
            )

        if Silian_include_pi:
            Silian_frequencies *= torch.pi

        Silian_self.register_buffer("frequencies", Silian_frequencies, persistent=False)
        Silian_self.include_input = Silian_include_input
        Silian_self.num_freqs = Silian_num_freqs

        Silian_self.out_dim = Silian_self.get_dims(Silian_input_dim)

    def get_dims(Silian_self, input_dim):
        Silian_temp = 1 if Silian_self.include_input or Silian_self.num_freqs == 0 else 0
        Silian_out_dim = input_dim * (Silian_self.num_freqs * 2 + Silian_temp)

        return Silian_out_dim

    def forward(Silian_self, x: torch.Tensor) -> torch.Tensor:
        """ Forward process.

        Args:
            x: tensor of shape [..., dim]

        Returns:
            embedding: an embedding of `x` of shape [..., dim * (num_freqs * 2 + temp)]
                where temp is 1 if include_input is True and 0 otherwise.
        """

        if Silian_self.num_freqs > 0:
            Silian_embed = (x[..., None].contiguous() * Silian_self.frequencies).view(*x.shape[:-1], -1)
            if Silian_self.include_input:
                return torch.cat((x, Silian_embed.sin(), Silian_embed.cos()), dim=-1)
            else:
                return torch.cat((Silian_embed.sin(), Silian_embed.cos()), dim=-1)
        else:
            return x


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """

    def __init__(Silian_self, Silian_drop_prob: float = 0., Silian_scale_by_keep: bool = True):
        super(DropPath, Silian_self).__init__()
        Silian_self.drop_prob = Silian_drop_prob
        Silian_self.scale_by_keep = Silian_scale_by_keep

    def forward(Silian_self, x):
        """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

        This is the same as the DropConnect impl I created for EfficientNet, etc networks, however,
        the original name is misleading as 'Drop Connect' is a different form of dropout in a separate paper...
        See discussion: https://github.com/tensorflow/tpu/issues/494#issuecomment-532968956 ... I've opted for
        changing the layer and argument names to 'drop path' rather than mix DropConnect as a layer name and use
        'survival rate' as the argument.

        """
        if Silian_self.drop_prob == 0. or not Silian_self.training:
            return x
        Silian_keep_prob = 1 - Silian_self.drop_prob
        Silian_shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
        Silian_random_tensor = x.new_empty(Silian_shape).bernoulli_(Silian_keep_prob)
        if Silian_keep_prob > 0.0 and Silian_self.scale_by_keep:
            Silian_random_tensor.div_(Silian_keep_prob)
        return x * Silian_random_tensor

    def extra_repr(self):
        return f'drop_prob={round(self.drop_prob, 3):0.3f}'


class MLP(nn.Module):
    def __init__(
        Silian_self, *,
        Silian_width: int,
        Silian_expand_ratio: int = 4,
        Silian_output_width: int = None,
        Silian_drop_path_rate: float = 0.0
    ):
        super().__init__()
        Silian_self.width = Silian_width
        Silian_self.c_fc = nn.Linear(Silian_width, Silian_width * Silian_expand_ratio)
        Silian_self.c_proj = nn.Linear(Silian_width * Silian_expand_ratio, Silian_output_width if Silian_output_width is not None else Silian_width)
        Silian_self.gelu = nn.GELU()
        Silian_self.drop_path = DropPath(Silian_drop_path_rate) if Silian_drop_path_rate > 0. else nn.Identity()

    def forward(Silian_self, x):
        return Silian_self.drop_path(Silian_self.c_proj(Silian_self.gelu(Silian_self.c_fc(x))))


class QKVMultiheadCrossAttention(nn.Module):
    def __init__(
        Silian_self,
        *,
        Silian_heads: int,
        Silian_n_data: Optional[int] = None,
        Silian_width=None,
        Silian_qk_norm=False,
        Silian_norm_layer=nn.LayerNorm
    ):
        super().__init__()
        Silian_self.heads = Silian_heads
        Silian_self.n_data = Silian_n_data
        Silian_self.q_norm = Silian_norm_layer(Silian_width // Silian_heads, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()
        Silian_self.k_norm = Silian_norm_layer(Silian_width // Silian_heads, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()

        Silian_self.attn_processor = CrossAttentionProcessor()

    def forward(Silian_self, q, kv):
        _, Silian_n_ctx, _ = q.shape
        Silian_bs, Silian_n_data, Silian_width = kv.shape
        Silian_attn_ch = Silian_width // Silian_self.heads // 2
        q = q.view(Silian_bs, Silian_n_ctx, Silian_self.heads, -1)
        kv = kv.view(Silian_bs, Silian_n_data, Silian_self.heads, -1)
        Silian_k, Silian_v = torch.split(kv, Silian_attn_ch, dim=-1)

        q = Silian_self.q_norm(q)
        Silian_k = Silian_self.k_norm(Silian_k)
        q, Silian_k, Silian_v = map(lambda Silian_t: rearrange(Silian_t, 'b n h d -> b h n d', h=Silian_self.heads), (q, Silian_k, Silian_v))
        Silian_out = Silian_self.attn_processor(Silian_self, q, Silian_k, Silian_v)
        Silian_out = Silian_out.transpose(1, 2).reshape(Silian_bs, Silian_n_ctx, -1)
        return Silian_out


class MultiheadCrossAttention(nn.Module):
    def __init__(
        Silian_self,
        *,
        Silian_width: int,
        Silian_heads: int,
        Silian_qkv_bias: bool = True,
        Silian_n_data: Optional[int] = None,
        Silian_data_width: Optional[int] = None,
        Silian_norm_layer=nn.LayerNorm,
        Silian_qk_norm: bool = False,
        Silian_kv_cache: bool = False,
    ):
        super().__init__()
        Silian_self.n_data = Silian_n_data
        Silian_self.width = Silian_width
        Silian_self.heads = Silian_heads
        Silian_self.data_width = Silian_width if Silian_data_width is None else Silian_data_width
        Silian_self.c_q = nn.Linear(Silian_width, Silian_width, bias=Silian_qkv_bias)
        Silian_self.c_kv = nn.Linear(Silian_self.data_width, Silian_width * 2, bias=Silian_qkv_bias)
        Silian_self.c_proj = nn.Linear(Silian_width, Silian_width)
        Silian_self.attention = QKVMultiheadCrossAttention(
            Silian_heads=Silian_heads,
            Silian_n_data=Silian_n_data,
            Silian_width=Silian_width,
            Silian_norm_layer=Silian_norm_layer,
            Silian_qk_norm=Silian_qk_norm
        )
        Silian_self.kv_cache = Silian_kv_cache
        Silian_self.data = None

    def forward(Silian_self, x, data):
        x = Silian_self.c_q(x)
        if Silian_self.kv_cache:
            if Silian_self.data is None:
                Silian_self.data = Silian_self.c_kv(data)
                logger.info('Save kv cache,this should be called only once for one mesh')
            data = Silian_self.data
        else:
            data = Silian_self.c_kv(data)
        x = Silian_self.attention(x, data)
        x = Silian_self.c_proj(x)
        return x


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(
        Silian_self,
        *,
        Silian_n_data: Optional[int] = None,
        Silian_width: int,
        Silian_heads: int,
        Silian_mlp_expand_ratio: int = 4,
        Silian_data_width: Optional[int] = None,
        Silian_qkv_bias: bool = True,
        Silian_norm_layer=nn.LayerNorm,
        Silian_qk_norm: bool = False
    ):
        super().__init__()

        if Silian_data_width is None:
            Silian_data_width = Silian_width

        Silian_self.attn = MultiheadCrossAttention(
            Silian_n_data=Silian_n_data,
            Silian_width=Silian_width,
            Silian_heads=Silian_heads,
            Silian_data_width=Silian_data_width,
            Silian_qkv_bias=Silian_qkv_bias,
            Silian_norm_layer=Silian_norm_layer,
            Silian_qk_norm=Silian_qk_norm
        )
        Silian_self.ln_1 = Silian_norm_layer(Silian_width, elementwise_affine=True, eps=1e-6)
        Silian_self.ln_2 = Silian_norm_layer(Silian_data_width, elementwise_affine=True, eps=1e-6)
        Silian_self.ln_3 = Silian_norm_layer(Silian_width, elementwise_affine=True, eps=1e-6)
        Silian_self.mlp = MLP(Silian_width=Silian_width, Silian_expand_ratio=Silian_mlp_expand_ratio)

    def forward(Silian_self, x: torch.Tensor, data: torch.Tensor):
        x = x + Silian_self.attn(Silian_self.ln_1(x), Silian_self.ln_2(data))
        x = x + Silian_self.mlp(Silian_self.ln_3(x))
        return x


class QKVMultiheadAttention(nn.Module):
    def __init__(
        Silian_self,
        *,
        Silian_heads: int,
        Silian_n_ctx: int,
        Silian_width=None,
        Silian_qk_norm=False,
        Silian_norm_layer=nn.LayerNorm
    ):
        super().__init__()
        Silian_self.heads = Silian_heads
        Silian_self.n_ctx = Silian_n_ctx
        Silian_self.q_norm = Silian_norm_layer(Silian_width // Silian_heads, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()
        Silian_self.k_norm = Silian_norm_layer(Silian_width // Silian_heads, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()

    def forward(Silian_self, qkv):
        Silian_bs, Silian_n_ctx, Silian_width = qkv.shape
        Silian_attn_ch = Silian_width // Silian_self.heads // 3
        qkv = qkv.view(Silian_bs, Silian_n_ctx, Silian_self.heads, -1)
        Silian_q, Silian_k, Silian_v = torch.split(qkv, Silian_attn_ch, dim=-1)

        Silian_q = Silian_self.q_norm(Silian_q)
        Silian_k = Silian_self.k_norm(Silian_k)

        Silian_q, Silian_k, Silian_v = map(lambda Silian_t: rearrange(Silian_t, 'b n h d -> b h n d', h=Silian_self.heads), (Silian_q, Silian_k, Silian_v))
        Silian_out = Silian_scaled_dot_product_attention(Silian_q, Silian_k, Silian_v).transpose(1, 2).reshape(Silian_bs, Silian_n_ctx, -1)
        return Silian_out


class MultiheadAttention(nn.Module):
    def __init__(
        Silian_self,
        *,
        Silian_n_ctx: int,
        Silian_width: int,
        Silian_heads: int,
        Silian_qkv_bias: bool,
        Silian_norm_layer=nn.LayerNorm,
        Silian_qk_norm: bool = False,
        Silian_drop_path_rate: float = 0.0
    ):
        super().__init__()
        Silian_self.n_ctx = Silian_n_ctx
        Silian_self.width = Silian_width
        Silian_self.heads = Silian_heads
        Silian_self.c_qkv = nn.Linear(Silian_width, Silian_width * 3, bias=Silian_qkv_bias)
        Silian_self.c_proj = nn.Linear(Silian_width, Silian_width)
        Silian_self.attention = QKVMultiheadAttention(
            Silian_heads=Silian_heads,
            Silian_n_ctx=Silian_n_ctx,
            Silian_width=Silian_width,
            Silian_norm_layer=Silian_norm_layer,
            Silian_qk_norm=Silian_qk_norm
        )
        Silian_self.drop_path = DropPath(Silian_drop_path_rate) if Silian_drop_path_rate > 0. else nn.Identity()

    def forward(Silian_self, x):
        x = Silian_self.c_qkv(x)
        x = Silian_self.attention(x)
        x = Silian_self.drop_path(Silian_self.c_proj(x))
        return x


class ResidualAttentionBlock(nn.Module):
    def __init__(
        Silian_self,
        *,
        Silian_n_ctx: int,
        Silian_width: int,
        Silian_heads: int,
        Silian_qkv_bias: bool = True,
        Silian_norm_layer=nn.LayerNorm,
        Silian_qk_norm: bool = False,
        Silian_drop_path_rate: float = 0.0,
    ):
        super().__init__()
        Silian_self.attn = MultiheadAttention(
            Silian_n_ctx=Silian_n_ctx,
            Silian_width=Silian_width,
            Silian_heads=Silian_heads,
            Silian_qkv_bias=Silian_qkv_bias,
            Silian_norm_layer=Silian_norm_layer,
            Silian_qk_norm=Silian_qk_norm,
            Silian_drop_path_rate=Silian_drop_path_rate
        )
        Silian_self.ln_1 = Silian_norm_layer(Silian_width, elementwise_affine=True, eps=1e-6)
        Silian_self.mlp = MLP(Silian_width=Silian_width, Silian_drop_path_rate=Silian_drop_path_rate)
        Silian_self.ln_2 = Silian_norm_layer(Silian_width, elementwise_affine=True, eps=1e-6)

    def forward(Silian_self, x: torch.Tensor):
        x = x + Silian_self.attn(Silian_self.ln_1(x))
        x = x + Silian_self.mlp(Silian_self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(
        Silian_self,
        *,
        Silian_n_ctx: int,
        Silian_width: int,
        Silian_layers: int,
        Silian_heads: int,
        Silian_qkv_bias: bool = True,
        Silian_norm_layer=nn.LayerNorm,
        Silian_qk_norm: bool = False,
        Silian_drop_path_rate: float = 0.0
    ):
        super().__init__()
        Silian_self.n_ctx = Silian_n_ctx
        Silian_self.width = Silian_width
        Silian_self.layers = Silian_layers
        Silian_self.resblocks = nn.ModuleList(
            [
                ResidualAttentionBlock(
                    Silian_n_ctx=Silian_n_ctx,
                    Silian_width=Silian_width,
                    Silian_heads=Silian_heads,
                    Silian_qkv_bias=Silian_qkv_bias,
                    Silian_norm_layer=Silian_norm_layer,
                    Silian_qk_norm=Silian_qk_norm,
                    Silian_drop_path_rate=Silian_drop_path_rate
                )
                for _ in range(Silian_layers)
            ]
        )

    def forward(Silian_self, x: torch.Tensor):
        for Silian_block in Silian_self.resblocks:
            x = Silian_block(x)
        return x


class CrossAttentionDecoder(nn.Module):

    def __init__(
        Silian_self,
        *,
        Silian_num_latents: int,
        Silian_out_channels: int,
        Silian_fourier_embedder: FourierEmbedder,
        Silian_width: int,
        Silian_heads: int,
        Silian_mlp_expand_ratio: int = 4,
        Silian_downsample_ratio: int = 1,
        Silian_enable_ln_post: bool = True,
        Silian_qkv_bias: bool = True,
        Silian_qk_norm: bool = False,
        Silian_label_type: str = "binary"
    ):
        super().__init__()

        Silian_self.enable_ln_post = Silian_enable_ln_post
        Silian_self.fourier_embedder = Silian_fourier_embedder
        Silian_self.downsample_ratio = Silian_downsample_ratio
        Silian_self.query_proj = nn.Linear(Silian_self.fourier_embedder.out_dim, Silian_width)
        if Silian_self.downsample_ratio != 1:
            Silian_self.latents_proj = nn.Linear(Silian_width * Silian_downsample_ratio, Silian_width)
        if Silian_self.enable_ln_post == False:
            Silian_qk_norm = False
        Silian_self.cross_attn_decoder = ResidualCrossAttentionBlock(
            Silian_n_data=Silian_num_latents,
            Silian_width=Silian_width,
            Silian_mlp_expand_ratio=Silian_mlp_expand_ratio,
            Silian_heads=Silian_heads,
            Silian_qkv_bias=Silian_qkv_bias,
            Silian_qk_norm=Silian_qk_norm
        )

        if Silian_self.enable_ln_post:
            Silian_self.ln_post = nn.LayerNorm(Silian_width)
        Silian_self.output_proj = nn.Linear(Silian_width, Silian_out_channels)
        Silian_self.label_type = Silian_label_type
        Silian_self.count = 0

    def set_cross_attention_processor(Silian_self, processor):
        Silian_self.cross_attn_decoder.attn.attention.attn_processor = processor

    def set_default_cross_attention_processor(Silian_self):
        Silian_self.cross_attn_decoder.attn.attention.attn_processor = CrossAttentionProcessor

    def forward(Silian_self, queries=None, query_embeddings=None, latents=None):
        if query_embeddings is None:
            query_embeddings = Silian_self.query_proj(Silian_self.fourier_embedder(queries).to(latents.dtype))
        Silian_self.count += query_embeddings.shape[1]
        if Silian_self.downsample_ratio != 1:
            latents = Silian_self.latents_proj(latents)
        Silian_x = Silian_self.cross_attn_decoder(query_embeddings, latents)
        if Silian_self.enable_ln_post:
            Silian_x = Silian_self.ln_post(Silian_x)
        Silian_occ = Silian_self.output_proj(Silian_x)
        return Silian_occ


def fps(
    src: torch.Tensor,
    batch: Optional[Tensor] = None,
    ratio: Optional[Union[Tensor, float]] = None,
    random_start: bool = True,
    batch_size: Optional[int] = None,
    ptr: Optional[Union[Tensor, List[int]]] = None,
):
    src = src.float()
    from torch_cluster import fps as fps_fn
    Silian_output = fps_fn(src, batch, ratio, random_start, batch_size, ptr)
    return Silian_output


class PointCrossAttentionEncoder(nn.Module):

    def __init__(
        Silian_self, *,
        Silian_num_latents: int,
        Silian_downsample_ratio: float,
        pc_size: int,
        pc_sharpedge_size: int,
        Silian_fourier_embedder: FourierEmbedder,
        Silian_point_feats: int,
        Silian_width: int,
        Silian_heads: int,
        Silian_layers: int,
        Silian_normal_pe: bool = False,
        Silian_qkv_bias: bool = True,
        Silian_use_ln_post: bool = False,
        Silian_use_checkpoint: bool = False,
        Silian_qk_norm: bool = False
    ):

        super().__init__()

        Silian_self.use_checkpoint = Silian_use_checkpoint
        Silian_self.num_latents = Silian_num_latents
        Silian_self.downsample_ratio = Silian_downsample_ratio
        Silian_self.point_feats = Silian_point_feats
        Silian_self.normal_pe = Silian_normal_pe

        if pc_sharpedge_size == 0:
            print(
                f'PointCrossAttentionEncoder INFO: pc_sharpedge_size is not given, using pc_size as pc_sharpedge_size')
        else:
            print(
                f'PointCrossAttentionEncoder INFO: pc_sharpedge_size is given, using pc_size={pc_size}, pc_sharpedge_size={pc_sharpedge_size}')

        Silian_self.pc_size = pc_size
        Silian_self.pc_sharpedge_size = pc_sharpedge_size

        Silian_self.fourier_embedder = Silian_fourier_embedder

        Silian_self.input_proj = nn.Linear(Silian_self.fourier_embedder.out_dim + Silian_point_feats, Silian_width)
        Silian_self.cross_attn = ResidualCrossAttentionBlock(
            Silian_width=Silian_width,
            Silian_heads=Silian_heads,
            Silian_qkv_bias=Silian_qkv_bias,
            Silian_qk_norm=Silian_qk_norm
        )

        Silian_self.self_attn = None
        if Silian_layers > 0:
            Silian_self.self_attn = Transformer(
                Silian_n_ctx=Silian_num_latents,
                Silian_width=Silian_width,
                Silian_layers=Silian_layers,
                Silian_heads=Silian_heads,
                Silian_qkv_bias=Silian_qkv_bias,
                Silian_qk_norm=Silian_qk_norm
            )

        if Silian_use_ln_post:
            Silian_self.ln_post = nn.LayerNorm(Silian_width)
        else:
            Silian_self.ln_post = None

    def sample_points_and_latents(Silian_self, pc: torch.FloatTensor, feats: Optional[torch.FloatTensor] = None):
        Silian_B, Silian_N, Silian_D = pc.shape
        Silian_num_pts = Silian_self.num_latents * Silian_self.downsample_ratio

        # Compute number of latents
        Silian_num_latents = int(Silian_num_pts / Silian_self.downsample_ratio)

        # Compute the number of random and sharpedge latents
        Silian_num_random_query = Silian_self.pc_size / (Silian_self.pc_size + Silian_self.pc_sharpedge_size) * Silian_num_latents
        Silian_num_sharpedge_query = Silian_num_latents - Silian_num_random_query

        # Split random and sharpedge surface points
        Silian_random_pc, Silian_sharpedge_pc = torch.split(pc, [Silian_self.pc_size, Silian_self.pc_sharpedge_size], dim=1)
        assert Silian_random_pc.shape[1] <= Silian_self.pc_size, "Random surface points size must be less than or equal to pc_size"
        assert Silian_sharpedge_pc.shape[
                   1] <= Silian_self.pc_sharpedge_size, "Sharpedge surface points size must be less than or equal to pc_sharpedge_size"

        # Randomly select random surface points and random query points
        Silian_input_random_pc_size = int(Silian_num_random_query * Silian_self.downsample_ratio)
        Silian_random_query_ratio = Silian_num_random_query / Silian_input_random_pc_size
        Silian_idx_random_pc = torch.randperm(Silian_random_pc.shape[1], device=Silian_random_pc.device)[:Silian_input_random_pc_size]
        Silian_input_random_pc = Silian_random_pc[:, Silian_idx_random_pc, :]
        Silian_flatten_input_random_pc = Silian_input_random_pc.view(Silian_B * Silian_input_random_pc_size, Silian_D)
        Silian_N_down = int(Silian_flatten_input_random_pc.shape[0] / Silian_B)
        Silian_batch_down = torch.arange(Silian_B).to(pc.device)
        Silian_batch_down = torch.repeat_interleave(Silian_batch_down, Silian_N_down)
        Silian_idx_query_random = fps(Silian_flatten_input_random_pc, Silian_batch_down, ratio=Silian_random_query_ratio)
        Silian_query_random_pc = Silian_flatten_input_random_pc[Silian_idx_query_random].view(Silian_B, -1, Silian_D)

        # Randomly select sharpedge surface points and sharpedge query points
        Silian_input_sharpedge_pc_size = int(Silian_num_sharpedge_query * Silian_self.downsample_ratio)
        if Silian_input_sharpedge_pc_size == 0:
            Silian_input_sharpedge_pc = torch.zeros(Silian_B, 0, Silian_D, dtype=Silian_input_random_pc.dtype).to(pc.device)
            Silian_query_sharpedge_pc = torch.zeros(Silian_B, 0, Silian_D, dtype=Silian_query_random_pc.dtype).to(pc.device)
        else:
            Silian_sharpedge_query_ratio = Silian_num_sharpedge_query / Silian_input_sharpedge_pc_size
            Silian_idx_sharpedge_pc = torch.randperm(Silian_sharpedge_pc.shape[1], device=Silian_sharpedge_pc.device)[
                               :Silian_input_sharpedge_pc_size]
            Silian_input_sharpedge_pc = Silian_sharpedge_pc[:, Silian_idx_sharpedge_pc, :]
            Silian_flatten_input_sharpedge_surface_points = Silian_input_sharpedge_pc.view(Silian_B * Silian_input_sharpedge_pc_size, Silian_D)
            Silian_N_down = int(Silian_flatten_input_sharpedge_surface_points.shape[0] / Silian_B)
            Silian_batch_down = torch.arange(Silian_B).to(pc.device)
            Silian_batch_down = torch.repeat_interleave(Silian_batch_down, Silian_N_down)
            Silian_idx_query_sharpedge = fps(Silian_flatten_input_sharpedge_surface_points, Silian_batch_down, ratio=Silian_sharpedge_query_ratio)
            Silian_query_sharpedge_pc = Silian_flatten_input_sharpedge_surface_points[Silian_idx_query_sharpedge].view(Silian_B, -1, Silian_D)

        # Concatenate random and sharpedge surface points and query points
        Silian_query_pc = torch.cat([Silian_query_random_pc, Silian_query_sharpedge_pc], dim=1)
        Silian_input_pc = torch.cat([Silian_input_random_pc, Silian_input_sharpedge_pc], dim=1)

        # PE
        Silian_query = Silian_self.fourier_embedder(Silian_query_pc)
        Silian_data = Silian_self.fourier_embedder(Silian_input_pc)

        # Concat normal if given
        if Silian_self.point_feats != 0:

            Silian_random_surface_feats, Silian_sharpedge_surface_feats = torch.split(feats, [Silian_self.pc_size, Silian_self.pc_sharpedge_size],
                                                                        dim=1)
            Silian_input_random_surface_feats = Silian_random_surface_feats[:, Silian_idx_random_pc, :]
            Silian_flatten_input_random_surface_feats = Silian_input_random_surface_feats.view(Silian_B * Silian_input_random_pc_size, -1)
            Silian_query_random_feats = Silian_flatten_input_random_surface_feats[Silian_idx_query_random].view(Silian_B, -1,
                                                                                           Silian_flatten_input_random_surface_feats.shape[
                                                                                               -1])

            if Silian_input_sharpedge_pc_size == 0:
                Silian_input_sharpedge_surface_feats = torch.zeros(Silian_B, 0, Silian_self.point_feats,
                                                            dtype=Silian_input_random_surface_feats.dtype).to(pc.device)
                Silian_query_sharpedge_feats = torch.zeros(Silian_B, 0, Silian_self.point_feats, dtype=Silian_query_random_feats.dtype).to(
                    pc.device)
            else:
                Silian_input_sharpedge_surface_feats = Silian_sharpedge_surface_feats[:, Silian_idx_sharpedge_pc, :]
                Silian_flatten_input_sharpedge_surface_feats = Silian_input_sharpedge_surface_feats.view(Silian_B * Silian_input_sharpedge_pc_size,
                                                                                           -1)
                Silian_query_sharpedge_feats = Silian_flatten_input_sharpedge_surface_feats[Silian_idx_query_sharpedge].view(Silian_B, -1,
                                                                                                        Silian_flatten_input_sharpedge_surface_feats.shape[
                                                                                                            -1])

            Silian_query_feats = torch.cat([Silian_query_random_feats, Silian_query_sharpedge_feats], dim=1)
            Silian_input_feats = torch.cat([Silian_input_random_surface_feats, Silian_input_sharpedge_surface_feats], dim=1)

            if Silian_self.normal_pe:
                Silian_query_normal_pe = Silian_self.fourier_embedder(Silian_query_feats[..., :3])
                Silian_input_normal_pe = Silian_self.fourier_embedder(Silian_input_feats[..., :3])
                Silian_query_feats = torch.cat([Silian_query_normal_pe, Silian_query_feats[..., 3:]], dim=-1)
                Silian_input_feats = torch.cat([Silian_input_normal_pe, Silian_input_feats[..., 3:]], dim=-1)

            Silian_query = torch.cat([Silian_query, Silian_query_feats], dim=-1)
            Silian_data = torch.cat([Silian_data, Silian_input_feats], dim=-1)

        if Silian_input_sharpedge_pc_size == 0:
            Silian_query_sharpedge_pc = torch.zeros(Silian_B, 1, Silian_D).to(pc.device)
            Silian_input_sharpedge_pc = torch.zeros(Silian_B, 1, Silian_D).to(pc.device)

        return Silian_query.view(Silian_B, -1, Silian_query.shape[-1]), Silian_data.view(Silian_B, -1, Silian_data.shape[-1]), [Silian_query_pc, Silian_input_pc,
                                                                                      Silian_query_random_pc, Silian_input_random_pc,
                                                                                      Silian_query_sharpedge_pc,
                                                                                      Silian_input_sharpedge_pc]

    def forward(Silian_self, pc, feats):
        """

        Args:
            pc (torch.FloatTensor): [B, N, 3]
            feats (torch.FloatTensor or None): [B, N, C]

        Returns:

        """

        Silian_query, Silian_data, Silian_pc_infos = Silian_self.sample_points_and_latents(pc, feats)

        Silian_query = Silian_self.input_proj(Silian_query)
        Silian_query = Silian_query
        Silian_data = Silian_self.input_proj(Silian_data)
        Silian_data = Silian_data

        Silian_latents = Silian_self.cross_attn(Silian_query, Silian_data)
        if Silian_self.self_attn is not None:
            Silian_latents = Silian_self.self_attn(Silian_latents)

        if Silian_self.ln_post is not None:
            Silian_latents = Silian_self.ln_post(Silian_latents)

        return Silian_latents, Silian_pc_infos
