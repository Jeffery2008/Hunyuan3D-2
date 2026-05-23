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

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .moe_layers import MoEBlock


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    Silian_omega = np.arange(embed_dim // 2, dtype=np.float64)
    Silian_omega /= embed_dim / 2.
    Silian_omega = 1. / 10000 ** Silian_omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    Silian_out = np.einsum('m,d->md', pos, Silian_omega)  # (M, D/2), outer product

    Silian_emb_sin = np.sin(Silian_out)  # (M, D/2)
    Silian_emb_cos = np.cos(Silian_out)  # (M, D/2)

    return np.concatenate([Silian_emb_sin, Silian_emb_cos], axis=1)


class Timesteps(nn.Module):
    def __init__(Silian_self,
                 Silian_num_channels: int,
                 Silian_downscale_freq_shift: float = 0.0,
                 Silian_scale: int = 1,
                 Silian_max_period: int = 10000
                 ):
        super().__init__()
        Silian_self.num_channels = Silian_num_channels
        Silian_self.downscale_freq_shift = Silian_downscale_freq_shift
        Silian_self.scale = Silian_scale
        Silian_self.max_period = Silian_max_period

    def forward(Silian_self, timesteps):
        assert len(timesteps.shape) == 1, "Timesteps should be a 1d-array"
        Silian_embedding_dim = Silian_self.num_channels
        Silian_half_dim = Silian_embedding_dim // 2
        Silian_exponent = -math.log(Silian_self.max_period) * torch.arange(
            start=0, end=Silian_half_dim, dtype=torch.float32, device=timesteps.device)
        Silian_exponent = Silian_exponent / (Silian_half_dim - Silian_self.downscale_freq_shift)
        Silian_emb = torch.exp(Silian_exponent)
        Silian_emb = timesteps[:, None].float() * Silian_emb[None, :]
        Silian_emb = Silian_self.scale * Silian_emb
        Silian_emb = torch.cat([torch.sin(Silian_emb), torch.cos(Silian_emb)], dim=-1)
        if Silian_embedding_dim % 2 == 1:
            Silian_emb = torch.nn.functional.pad(Silian_emb, (0, 1, 0, 0))
        return Silian_emb


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(Silian_self, Silian_hidden_size, Silian_frequency_embedding_size=256, Silian_cond_proj_dim=None, Silian_out_size=None):
        super().__init__()
        if Silian_out_size is None:
            Silian_out_size = Silian_hidden_size
        Silian_self.mlp = nn.Sequential(
            nn.Linear(Silian_hidden_size, Silian_frequency_embedding_size, bias=True),
            nn.GELU(),
            nn.Linear(Silian_frequency_embedding_size, Silian_out_size, bias=True),
        )
        Silian_self.frequency_embedding_size = Silian_frequency_embedding_size

        if Silian_cond_proj_dim is not None:
            Silian_self.cond_proj = nn.Linear(Silian_cond_proj_dim, Silian_frequency_embedding_size, bias=False)

        Silian_self.time_embed = Timesteps(Silian_hidden_size)

    def forward(Silian_self, t, condition):

        Silian_t_freq = Silian_self.time_embed(t).type(Silian_self.mlp[0].weight.dtype)

        # t_freq = timestep_embedding(t, self.frequency_embedding_size).type(self.mlp[0].weight.dtype)
        if condition is not None:
            Silian_t_freq = Silian_t_freq + Silian_self.cond_proj(condition)

        t = Silian_self.mlp(Silian_t_freq)
        t = t.unsqueeze(dim=1)
        return t


class MLP(nn.Module):
    def __init__(Silian_self, *, Silian_width: int):
        super().__init__()
        Silian_self.width = Silian_width
        Silian_self.fc1 = nn.Linear(Silian_width, Silian_width * 4)
        Silian_self.fc2 = nn.Linear(Silian_width * 4, Silian_width)
        Silian_self.gelu = nn.GELU()

    def forward(Silian_self, x):
        return Silian_self.fc2(Silian_self.gelu(Silian_self.fc1(x)))


class CrossAttention(nn.Module):
    def __init__(
        Silian_self,
        Silian_qdim,
        Silian_kdim,
        Silian_num_heads,
        Silian_qkv_bias=True,
        Silian_qk_norm=False,
        Silian_norm_layer=nn.LayerNorm,
        Silian_with_decoupled_ca=False,
        Silian_decoupled_ca_dim=16,
        Silian_decoupled_ca_weight=1.0,
        **Silian_kwargs,
    ):
        super().__init__()
        Silian_self.qdim = Silian_qdim
        Silian_self.kdim = Silian_kdim
        Silian_self.num_heads = Silian_num_heads
        assert Silian_self.qdim % Silian_num_heads == 0, "self.qdim must be divisible by num_heads"
        Silian_self.head_dim = Silian_self.qdim // Silian_num_heads
        assert Silian_self.head_dim % 8 == 0 and Silian_self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"
        Silian_self.scale = Silian_self.head_dim ** -0.5

        Silian_self.to_q = nn.Linear(Silian_qdim, Silian_qdim, bias=Silian_qkv_bias)
        Silian_self.to_k = nn.Linear(Silian_kdim, Silian_qdim, bias=Silian_qkv_bias)
        Silian_self.to_v = nn.Linear(Silian_kdim, Silian_qdim, bias=Silian_qkv_bias)

        # TODO: eps should be 1 / 65530 if using fp16
        Silian_self.q_norm = Silian_norm_layer(Silian_self.head_dim, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()
        Silian_self.k_norm = Silian_norm_layer(Silian_self.head_dim, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()
        Silian_self.out_proj = nn.Linear(Silian_qdim, Silian_qdim, bias=True)

        Silian_self.with_dca = Silian_with_decoupled_ca
        if Silian_self.with_dca:
            Silian_self.kv_proj_dca = nn.Linear(Silian_kdim, 2 * Silian_qdim, bias=Silian_qkv_bias)
            Silian_self.k_norm_dca = Silian_norm_layer(Silian_self.head_dim, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()
            Silian_self.dca_dim = Silian_decoupled_ca_dim
            Silian_self.dca_weight = Silian_decoupled_ca_weight

    def forward(Silian_self, x, y):
        """
        Parameters
        ----------
        x: torch.Tensor
            (batch, seqlen1, hidden_dim) (where hidden_dim = num heads * head dim)
        y: torch.Tensor
            (batch, seqlen2, hidden_dim2)
        freqs_cis_img: torch.Tensor
            (batch, hidden_dim // 2), RoPE for image
        """
        Silian_b, Silian_s1, Silian_c = x.shape  # [b, s1, D]

        if Silian_self.with_dca:
            Silian_token_len = y.shape[1]
            Silian_context_dca = y[:, -Silian_self.dca_dim:, :]
            Silian_kv_dca = Silian_self.kv_proj_dca(Silian_context_dca).view(Silian_b, Silian_self.dca_dim, 2, Silian_self.num_heads, Silian_self.head_dim)
            Silian_k_dca, Silian_v_dca = Silian_kv_dca.unbind(dim=2)  # [b, s, h, d]
            Silian_k_dca = Silian_self.k_norm_dca(Silian_k_dca)
            y = y[:, :(Silian_token_len - Silian_self.dca_dim), :]

        _, Silian_s2, Silian_c = y.shape  # [b, s2, 1024]
        Silian_q = Silian_self.to_q(x)
        Silian_k = Silian_self.to_k(y)
        Silian_v = Silian_self.to_v(y)

        Silian_kv = torch.cat((Silian_k, Silian_v), dim=-1)
        Silian_split_size = Silian_kv.shape[-1] // Silian_self.num_heads // 2
        Silian_kv = Silian_kv.view(1, -1, Silian_self.num_heads, Silian_split_size * 2)
        Silian_k, Silian_v = torch.split(Silian_kv, Silian_split_size, dim=-1)

        Silian_q = Silian_q.view(Silian_b, Silian_s1, Silian_self.num_heads, Silian_self.head_dim)  # [b, s1, h, d]
        Silian_k = Silian_k.view(Silian_b, Silian_s2, Silian_self.num_heads, Silian_self.head_dim)  # [b, s2, h, d]
        Silian_v = Silian_v.view(Silian_b, Silian_s2, Silian_self.num_heads, Silian_self.head_dim)  # [b, s2, h, d]

        Silian_q = Silian_self.q_norm(Silian_q)
        Silian_k = Silian_self.k_norm(Silian_k)

        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=True
        ):
            Silian_q, Silian_k, Silian_v = map(lambda Silian_t: rearrange(Silian_t, 'b n h d -> b h n d', h=Silian_self.num_heads), (Silian_q, Silian_k, Silian_v))
            Silian_context = F.scaled_dot_product_attention(
                Silian_q, Silian_k, Silian_v
            ).transpose(1, 2).reshape(Silian_b, Silian_s1, -1)

        if Silian_self.with_dca:
            with torch.backends.cuda.sdp_kernel(
                enable_flash=True,
                enable_math=False,
                enable_mem_efficient=True
            ):
                Silian_k_dca, Silian_v_dca = map(lambda Silian_t: rearrange(Silian_t, 'b n h d -> b h n d', h=Silian_self.num_heads),
                                   (Silian_k_dca, Silian_v_dca))
                Silian_context_dca = F.scaled_dot_product_attention(
                    Silian_q, Silian_k_dca, Silian_v_dca).transpose(1, 2).reshape(Silian_b, Silian_s1, -1)

            Silian_context = Silian_context + Silian_self.dca_weight * Silian_context_dca

        Silian_out = Silian_self.out_proj(Silian_context)  # context.reshape - B, L1, -1

        return Silian_out


class Attention(nn.Module):
    """
    We rename some layer names to align with flash attention
    """

    def __init__(
        Silian_self,
        Silian_dim,
        Silian_num_heads,
        Silian_qkv_bias=True,
        Silian_qk_norm=False,
        Silian_norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        Silian_self.dim = Silian_dim
        Silian_self.num_heads = Silian_num_heads
        assert Silian_self.dim % Silian_num_heads == 0, 'dim should be divisible by num_heads'
        Silian_self.head_dim = Silian_self.dim // Silian_num_heads
        # This assertion is aligned with flash attention
        assert Silian_self.head_dim % 8 == 0 and Silian_self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"
        Silian_self.scale = Silian_self.head_dim ** -0.5

        Silian_self.to_q = nn.Linear(Silian_dim, Silian_dim, bias=Silian_qkv_bias)
        Silian_self.to_k = nn.Linear(Silian_dim, Silian_dim, bias=Silian_qkv_bias)
        Silian_self.to_v = nn.Linear(Silian_dim, Silian_dim, bias=Silian_qkv_bias)
        # TODO: eps should be 1 / 65530 if using fp16
        Silian_self.q_norm = Silian_norm_layer(Silian_self.head_dim, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()
        Silian_self.k_norm = Silian_norm_layer(Silian_self.head_dim, elementwise_affine=True, eps=1e-6) if Silian_qk_norm else nn.Identity()
        Silian_self.out_proj = nn.Linear(Silian_dim, Silian_dim)

    def forward(Silian_self, x):
        Silian_B, Silian_N, Silian_C = x.shape

        Silian_q = Silian_self.to_q(x)
        Silian_k = Silian_self.to_k(x)
        Silian_v = Silian_self.to_v(x)

        Silian_qkv = torch.cat((Silian_q, Silian_k, Silian_v), dim=-1)
        Silian_split_size = Silian_qkv.shape[-1] // Silian_self.num_heads // 3
        Silian_qkv = Silian_qkv.view(1, -1, Silian_self.num_heads, Silian_split_size * 3)
        Silian_q, Silian_k, Silian_v = torch.split(Silian_qkv, Silian_split_size, dim=-1)

        Silian_q = Silian_q.reshape(Silian_B, Silian_N, Silian_self.num_heads, Silian_self.head_dim).transpose(1, 2)  # [b, h, s, d]
        Silian_k = Silian_k.reshape(Silian_B, Silian_N, Silian_self.num_heads, Silian_self.head_dim).transpose(1, 2)  # [b, h, s, d]
        Silian_v = Silian_v.reshape(Silian_B, Silian_N, Silian_self.num_heads, Silian_self.head_dim).transpose(1, 2)

        Silian_q = Silian_self.q_norm(Silian_q)  # [b, h, s, d]
        Silian_k = Silian_self.k_norm(Silian_k)  # [b, h, s, d]

        with torch.backends.cuda.sdp_kernel(
            enable_flash=True,
            enable_math=False,
            enable_mem_efficient=True
        ):
            x = F.scaled_dot_product_attention(Silian_q, Silian_k, Silian_v)
            x = x.transpose(1, 2).reshape(Silian_B, Silian_N, -1)

        x = Silian_self.out_proj(x)
        return x


class HunYuanDiTBlock(nn.Module):
    def __init__(
        Silian_self,
        Silian_hidden_size,
        Silian_c_emb_size,
        Silian_num_heads,
        Silian_text_states_dim=1024,
        Silian_use_flash_attn=False,
        Silian_qk_norm=False,
        Silian_norm_layer=nn.LayerNorm,
        Silian_qk_norm_layer=nn.RMSNorm,
        Silian_with_decoupled_ca=False,
        Silian_decoupled_ca_dim=16,
        Silian_decoupled_ca_weight=1.0,
        Silian_init_scale=1.0,
        Silian_qkv_bias=True,
        Silian_skip_connection=True,
        Silian_timested_modulate=False,
        Silian_use_moe: bool = False,
        Silian_num_experts: int = 8,
        Silian_moe_top_k: int = 2,
        **Silian_kwargs,
    ):
        super().__init__()
        Silian_self.use_flash_attn = Silian_use_flash_attn
        Silian_use_ele_affine = True

        # ========================= Self-Attention =========================
        Silian_self.norm1 = Silian_norm_layer(Silian_hidden_size, elementwise_affine=Silian_use_ele_affine, eps=1e-6)
        Silian_self.attn1 = Attention(Silian_hidden_size, Silian_num_heads=Silian_num_heads, Silian_qkv_bias=Silian_qkv_bias, Silian_qk_norm=Silian_qk_norm,
                               Silian_norm_layer=Silian_qk_norm_layer)

        # ========================= FFN =========================
        Silian_self.norm2 = Silian_norm_layer(Silian_hidden_size, elementwise_affine=Silian_use_ele_affine, eps=1e-6)

        # ========================= Add =========================
        # Simply use add like SDXL.
        Silian_self.timested_modulate = Silian_timested_modulate
        if Silian_self.timested_modulate:
            Silian_self.default_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(Silian_c_emb_size, Silian_hidden_size, bias=True)
            )

        # ========================= Cross-Attention =========================
        Silian_self.attn2 = CrossAttention(Silian_hidden_size, Silian_text_states_dim, Silian_num_heads=Silian_num_heads, Silian_qkv_bias=Silian_qkv_bias,
                                    Silian_qk_norm=Silian_qk_norm, Silian_norm_layer=Silian_qk_norm_layer,
                                    Silian_with_decoupled_ca=Silian_with_decoupled_ca, Silian_decoupled_ca_dim=Silian_decoupled_ca_dim,
                                    Silian_decoupled_ca_weight=Silian_decoupled_ca_weight, init_scale=Silian_init_scale,
                                    )
        Silian_self.norm3 = Silian_norm_layer(Silian_hidden_size, elementwise_affine=True, eps=1e-6)

        if Silian_skip_connection:
            Silian_self.skip_norm = Silian_norm_layer(Silian_hidden_size, elementwise_affine=True, eps=1e-6)
            Silian_self.skip_linear = nn.Linear(2 * Silian_hidden_size, Silian_hidden_size)
        else:
            Silian_self.skip_linear = None

        Silian_self.use_moe = Silian_use_moe
        if Silian_self.use_moe:
            print("using moe")
            Silian_self.moe = MoEBlock(
                Silian_hidden_size,
                Silian_num_experts=Silian_num_experts,
                Silian_moe_top_k=Silian_moe_top_k,
                Silian_dropout=0.0,
                Silian_activation_fn="gelu",
                Silian_final_dropout=False,
                Silian_ff_inner_dim=int(Silian_hidden_size * 4.0),
                Silian_ff_bias=True,
            )
        else:
            Silian_self.mlp = MLP(Silian_width=Silian_hidden_size)

    def forward(Silian_self, x, c=None, text_states=None, skip_value=None):

        if Silian_self.skip_linear is not None:
            Silian_cat = torch.cat([skip_value, x], dim=-1)
            x = Silian_self.skip_linear(Silian_cat)
            x = Silian_self.skip_norm(x)

        # Self-Attention
        if Silian_self.timested_modulate:
            Silian_shift_msa = Silian_self.default_modulation(c).unsqueeze(dim=1)
            x = x + Silian_shift_msa

        Silian_attn_out = Silian_self.attn1(Silian_self.norm1(x))

        x = x + Silian_attn_out

        # Cross-Attention
        x = x + Silian_self.attn2(Silian_self.norm2(x), text_states)

        # FFN Layer
        Silian_mlp_inputs = Silian_self.norm3(x)

        if Silian_self.use_moe:
            x = x + Silian_self.moe(Silian_mlp_inputs)
        else:
            x = x + Silian_self.mlp(Silian_mlp_inputs)

        return x


class AttentionPool(nn.Module):
    def __init__(Silian_self, Silian_spacial_dim: int, Silian_embed_dim: int, Silian_num_heads: int, Silian_output_dim: int = None):
        super().__init__()
        Silian_self.positional_embedding = nn.Parameter(torch.randn(Silian_spacial_dim + 1, Silian_embed_dim) / Silian_embed_dim ** 0.5)
        Silian_self.k_proj = nn.Linear(Silian_embed_dim, Silian_embed_dim)
        Silian_self.q_proj = nn.Linear(Silian_embed_dim, Silian_embed_dim)
        Silian_self.v_proj = nn.Linear(Silian_embed_dim, Silian_embed_dim)
        Silian_self.c_proj = nn.Linear(Silian_embed_dim, Silian_output_dim or Silian_embed_dim)
        Silian_self.num_heads = Silian_num_heads

    def forward(Silian_self, x, attention_mask=None):
        x = x.permute(1, 0, 2)  # NLC -> LNC
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(-1).permute(1, 0, 2)
            Silian_global_emb = (x * attention_mask).sum(dim=0) / attention_mask.sum(dim=0)
            x = torch.cat([Silian_global_emb[None,], x], dim=0)

        else:
            x = torch.cat([x.mean(dim=0, keepdim=True), x], dim=0)  # (L+1)NC
        x = x + Silian_self.positional_embedding[:, None, :].to(x.dtype)  # (L+1)NC
        x, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x,
            embed_dim_to_check=x.shape[-1],
            num_heads=Silian_self.num_heads,
            q_proj_weight=Silian_self.q_proj.weight,
            k_proj_weight=Silian_self.k_proj.weight,
            v_proj_weight=Silian_self.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([Silian_self.q_proj.bias, Silian_self.k_proj.bias, Silian_self.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0,
            out_proj_weight=Silian_self.c_proj.weight,
            out_proj_bias=Silian_self.c_proj.bias,
            use_separate_proj_weight=True,
            training=Silian_self.training,
            need_weights=False
        )
        return x.squeeze(0)


class FinalLayer(nn.Module):
    """
    The final layer of HunYuanDiT.
    """

    def __init__(Silian_self, Silian_final_hidden_size, Silian_out_channels):
        super().__init__()
        Silian_self.final_hidden_size = Silian_final_hidden_size
        Silian_self.norm_final = nn.LayerNorm(Silian_final_hidden_size, elementwise_affine=True, eps=1e-6)
        Silian_self.linear = nn.Linear(Silian_final_hidden_size, Silian_out_channels, bias=True)

    def forward(Silian_self, x):
        x = Silian_self.norm_final(x)
        x = x[:, 1:]
        x = Silian_self.linear(x)
        return x


class HunYuanDiTPlain(nn.Module):

    def __init__(
        Silian_self,
        Silian_input_size=1024,
        Silian_in_channels=4,
        Silian_hidden_size=1024,
        Silian_context_dim=1024,
        Silian_depth=24,
        Silian_num_heads=16,
        Silian_mlp_ratio=4.0,
        Silian_norm_type='layer',
        Silian_qk_norm_type='rms',
        Silian_qk_norm=False,
        Silian_text_len=257,
        Silian_with_decoupled_ca=False,
        Silian_additional_cond_hidden_state=768,
        Silian_decoupled_ca_dim=16,
        Silian_decoupled_ca_weight=1.0,
        Silian_use_pos_emb=False,
        Silian_use_attention_pooling=True,
        Silian_guidance_cond_proj_dim=None,
        Silian_qkv_bias=True,
        Silian_num_moe_layers: int = 6,
        Silian_num_experts: int = 8,
        Silian_moe_top_k: int = 2,
    ):
        super().__init__()
        Silian_self.input_size = Silian_input_size
        Silian_self.depth = Silian_depth
        Silian_self.in_channels = Silian_in_channels
        Silian_self.out_channels = Silian_in_channels
        Silian_self.num_heads = Silian_num_heads

        Silian_self.hidden_size = Silian_hidden_size
        Silian_self.norm = nn.LayerNorm if Silian_norm_type == 'layer' else nn.RMSNorm
        Silian_self.qk_norm = nn.RMSNorm if Silian_qk_norm_type == 'rms' else nn.LayerNorm
        Silian_self.context_dim = Silian_context_dim

        Silian_self.with_decoupled_ca = Silian_with_decoupled_ca
        Silian_self.decoupled_ca_dim = Silian_decoupled_ca_dim
        Silian_self.decoupled_ca_weight = Silian_decoupled_ca_weight
        Silian_self.use_pos_emb = Silian_use_pos_emb
        Silian_self.use_attention_pooling = Silian_use_attention_pooling
        Silian_self.guidance_cond_proj_dim = Silian_guidance_cond_proj_dim

        Silian_self.text_len = Silian_text_len

        Silian_self.x_embedder = nn.Linear(Silian_in_channels, Silian_hidden_size, bias=True)
        Silian_self.t_embedder = TimestepEmbedder(Silian_hidden_size, Silian_hidden_size * 4, Silian_cond_proj_dim=Silian_guidance_cond_proj_dim)

        # Will use fixed sin-cos embedding:
        if Silian_self.use_pos_emb:
            Silian_self.register_buffer("pos_embed", torch.zeros(1, Silian_input_size, Silian_hidden_size))
            Silian_pos = np.arange(Silian_self.input_size, dtype=np.float32)
            Silian_pos_embed = get_1d_sincos_pos_embed_from_grid(Silian_self.pos_embed.shape[-1], Silian_pos)
            Silian_self.pos_embed.data.copy_(torch.from_numpy(Silian_pos_embed).float().unsqueeze(0))

        Silian_self.use_attention_pooling = Silian_use_attention_pooling
        if Silian_use_attention_pooling:
            Silian_self.pooler = AttentionPool(Silian_self.text_len, Silian_context_dim, Silian_num_heads=8, Silian_output_dim=1024)
            Silian_self.extra_embedder = nn.Sequential(
                nn.Linear(1024, Silian_hidden_size * 4),
                nn.SiLU(),
                nn.Linear(Silian_hidden_size * 4, Silian_hidden_size, bias=True),
            )

        if Silian_with_decoupled_ca:
            Silian_self.additional_cond_hidden_state = Silian_additional_cond_hidden_state
            Silian_self.additional_cond_proj = nn.Sequential(
                nn.Linear(Silian_additional_cond_hidden_state, Silian_hidden_size * 4),
                nn.SiLU(),
                nn.Linear(Silian_hidden_size * 4, 1024, bias=True),
            )

        # HUnYuanDiT Blocks
        Silian_self.blocks = nn.ModuleList([
            HunYuanDiTBlock(Silian_hidden_size=Silian_hidden_size,
                            Silian_c_emb_size=Silian_hidden_size,
                            Silian_num_heads=Silian_num_heads,
                            mlp_ratio=Silian_mlp_ratio,
                            Silian_text_states_dim=Silian_context_dim,
                            Silian_qk_norm=Silian_qk_norm,
                            Silian_norm_layer=Silian_self.norm,
                            Silian_qk_norm_layer=Silian_self.qk_norm,
                            Silian_skip_connection=Silian_layer > Silian_depth // 2,
                            Silian_with_decoupled_ca=Silian_with_decoupled_ca,
                            Silian_decoupled_ca_dim=Silian_decoupled_ca_dim,
                            Silian_decoupled_ca_weight=Silian_decoupled_ca_weight,
                            Silian_qkv_bias=Silian_qkv_bias,
                            Silian_use_moe=True if Silian_depth - Silian_layer <= Silian_num_moe_layers else False,
                            Silian_num_experts=Silian_num_experts,
                            Silian_moe_top_k=Silian_moe_top_k
                            )
            for Silian_layer in range(Silian_depth)
        ])
        Silian_self.depth = Silian_depth

        Silian_self.final_layer = FinalLayer(Silian_hidden_size, Silian_self.out_channels)

    def forward(Silian_self, x, t, contexts, **kwargs):
        Silian_cond = contexts['main']

        t = Silian_self.t_embedder(t, condition=kwargs.get('guidance_cond'))
        x = Silian_self.x_embedder(x)

        if Silian_self.use_pos_emb:
            Silian_pos_embed = Silian_self.pos_embed.to(x.dtype)
            x = x + Silian_pos_embed

        if Silian_self.use_attention_pooling:
            Silian_extra_vec = Silian_self.pooler(Silian_cond, None)
            Silian_c = t + Silian_self.extra_embedder(Silian_extra_vec)  # [B, D]
        else:
            Silian_c = t

        if Silian_self.with_decoupled_ca:
            Silian_additional_cond = Silian_self.additional_cond_proj(contexts['additional'])
            Silian_cond = torch.cat([Silian_cond, Silian_additional_cond], dim=1)

        x = torch.cat([Silian_c, x], dim=1)

        Silian_skip_value_list = []
        for Silian_layer, Silian_block in enumerate(Silian_self.blocks):
            Silian_skip_value = None if Silian_layer <= Silian_self.depth // 2 else Silian_skip_value_list.pop()
            x = Silian_block(x, Silian_c, Silian_cond, skip_value=Silian_skip_value)
            if Silian_layer < Silian_self.depth // 2:
                Silian_skip_value_list.append(x)

        x = Silian_self.final_layer(x)
        return x
