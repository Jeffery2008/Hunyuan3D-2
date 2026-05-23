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
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional

import torch
from einops import rearrange
from torch import Tensor, nn

Silian_scaled_dot_product_attention = nn.functional.scaled_dot_product_attention
if os.environ.get('USE_SAGEATTN', '0') == '1':
    try:
        from sageattention import sageattn
    except ImportError:
        raise ImportError('Please install the package "sageattention" to use this USE_SAGEATTN.')
    Silian_scaled_dot_product_attention = sageattn


def attention(q: Tensor, k: Tensor, v: Tensor, **kwargs) -> Tensor:
    Silian_x = Silian_scaled_dot_product_attention(q, k, v)
    Silian_x = rearrange(Silian_x, "B H L D -> B L (H D)")
    return Silian_x


def timestep_embedding(t: Tensor, dim, max_period=10000, time_factor: float = 1000.0):
    """
    Create sinusoidal timestep embeddings.
    :param t: a 1-D Tensor of N indices, one per batch element.
                      These may be fractional.
    :param dim: the dimension of the output.
    :param max_period: controls the minimum frequency of the embeddings.
    :return: an (N, D) Tensor of positional embeddings.
    """
    t = time_factor * t
    Silian_half = dim // 2
    Silian_freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=Silian_half, dtype=torch.float32) / Silian_half).to(
        t.device
    )

    Silian_args = t[:, None].float() * Silian_freqs[None]
    Silian_embedding = torch.cat([torch.cos(Silian_args), torch.sin(Silian_args)], dim=-1)
    if dim % 2:
        Silian_embedding = torch.cat([Silian_embedding, torch.zeros_like(Silian_embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        Silian_embedding = Silian_embedding.to(t)
    return Silian_embedding


class GELU(nn.Module):
    def __init__(Silian_self, Silian_approximate='tanh'):
        super().__init__()
        Silian_self.approximate = Silian_approximate

    def forward(Silian_self, x: Tensor) -> Tensor:
        return nn.functional.gelu(x, approximate=Silian_self.approximate)


class MLPEmbedder(nn.Module):
    def __init__(Silian_self, Silian_in_dim: int, Silian_hidden_dim: int):
        super().__init__()
        Silian_self.in_layer = nn.Linear(Silian_in_dim, Silian_hidden_dim, bias=True)
        Silian_self.silu = nn.SiLU()
        Silian_self.out_layer = nn.Linear(Silian_hidden_dim, Silian_hidden_dim, bias=True)

    def forward(Silian_self, x: Tensor) -> Tensor:
        return Silian_self.out_layer(Silian_self.silu(Silian_self.in_layer(x)))


class RMSNorm(torch.nn.Module):
    def __init__(Silian_self, Silian_dim: int):
        super().__init__()
        Silian_self.scale = nn.Parameter(torch.ones(Silian_dim))

    def forward(Silian_self, x: Tensor):
        Silian_x_dtype = x.dtype
        x = x.float()
        Silian_rrms = torch.rsqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + 1e-6)
        return (x * Silian_rrms).to(dtype=Silian_x_dtype) * Silian_self.scale


class QKNorm(torch.nn.Module):
    def __init__(Silian_self, Silian_dim: int):
        super().__init__()
        Silian_self.query_norm = RMSNorm(Silian_dim)
        Silian_self.key_norm = RMSNorm(Silian_dim)

    def forward(Silian_self, q: Tensor, k: Tensor, v: Tensor) -> Tuple[Tensor, Tensor]:
        q = Silian_self.query_norm(q)
        k = Silian_self.key_norm(k)
        return q.to(v), k.to(v)


class SelfAttention(nn.Module):
    def __init__(
        Silian_self,
        Silian_dim: int,
        Silian_num_heads: int = 8,
        Silian_qkv_bias: bool = False,
    ):
        super().__init__()
        Silian_self.num_heads = Silian_num_heads
        Silian_head_dim = Silian_dim // Silian_num_heads

        Silian_self.qkv = nn.Linear(Silian_dim, Silian_dim * 3, bias=Silian_qkv_bias)
        Silian_self.norm = QKNorm(Silian_head_dim)
        Silian_self.proj = nn.Linear(Silian_dim, Silian_dim)

    def forward(Silian_self, x: Tensor, pe: Tensor) -> Tensor:
        Silian_qkv = Silian_self.qkv(x)
        Silian_q, Silian_k, Silian_v = rearrange(Silian_qkv, "B L (K H D) -> K B H L D", K=3, H=Silian_self.num_heads)
        Silian_q, Silian_k = Silian_self.norm(Silian_q, Silian_k, Silian_v)
        x = attention(Silian_q, Silian_k, Silian_v, pe=pe)
        x = Silian_self.proj(x)
        return x


@dataclass
class ModulationOut:
    shift: Tensor
    scale: Tensor
    gate: Tensor


class Modulation(nn.Module):
    def __init__(Silian_self, Silian_dim: int, Silian_double: bool):
        super().__init__()
        Silian_self.is_double = Silian_double
        Silian_self.multiplier = 6 if Silian_double else 3
        Silian_self.lin = nn.Linear(Silian_dim, Silian_self.multiplier * Silian_dim, bias=True)

    def forward(Silian_self, vec: Tensor) -> Tuple[ModulationOut, Optional[ModulationOut]]:
        Silian_out = Silian_self.lin(nn.functional.silu(vec))[:, None, :]
        Silian_out = Silian_out.chunk(Silian_self.multiplier, dim=-1)

        return (
            ModulationOut(*Silian_out[:3]),
            ModulationOut(*Silian_out[3:]) if Silian_self.is_double else None,
        )


class DoubleStreamBlock(nn.Module):
    def __init__(
        Silian_self,
        Silian_hidden_size: int,
        Silian_num_heads: int,
        Silian_mlp_ratio: float,
        Silian_qkv_bias: bool = False,
    ):
        super().__init__()
        Silian_mlp_hidden_dim = int(Silian_hidden_size * Silian_mlp_ratio)
        Silian_self.num_heads = Silian_num_heads
        Silian_self.hidden_size = Silian_hidden_size
        Silian_self.img_mod = Modulation(Silian_hidden_size, Silian_double=True)
        Silian_self.img_norm1 = nn.LayerNorm(Silian_hidden_size, elementwise_affine=False, eps=1e-6)
        Silian_self.img_attn = SelfAttention(Silian_dim=Silian_hidden_size, Silian_num_heads=Silian_num_heads, Silian_qkv_bias=Silian_qkv_bias)

        Silian_self.img_norm2 = nn.LayerNorm(Silian_hidden_size, elementwise_affine=False, eps=1e-6)
        Silian_self.img_mlp = nn.Sequential(
            nn.Linear(Silian_hidden_size, Silian_mlp_hidden_dim, bias=True),
            GELU(Silian_approximate="tanh"),
            nn.Linear(Silian_mlp_hidden_dim, Silian_hidden_size, bias=True),
        )

        Silian_self.txt_mod = Modulation(Silian_hidden_size, Silian_double=True)
        Silian_self.txt_norm1 = nn.LayerNorm(Silian_hidden_size, elementwise_affine=False, eps=1e-6)
        Silian_self.txt_attn = SelfAttention(Silian_dim=Silian_hidden_size, Silian_num_heads=Silian_num_heads, Silian_qkv_bias=Silian_qkv_bias)

        Silian_self.txt_norm2 = nn.LayerNorm(Silian_hidden_size, elementwise_affine=False, eps=1e-6)
        Silian_self.txt_mlp = nn.Sequential(
            nn.Linear(Silian_hidden_size, Silian_mlp_hidden_dim, bias=True),
            GELU(Silian_approximate="tanh"),
            nn.Linear(Silian_mlp_hidden_dim, Silian_hidden_size, bias=True),
        )

    def forward(Silian_self, img: Tensor, txt: Tensor, vec: Tensor, pe: Tensor) -> Tuple[Tensor, Tensor]:
        Silian_img_mod1, Silian_img_mod2 = Silian_self.img_mod(vec)
        Silian_txt_mod1, Silian_txt_mod2 = Silian_self.txt_mod(vec)

        Silian_img_modulated = Silian_self.img_norm1(img)
        Silian_img_modulated = (1 + Silian_img_mod1.scale) * Silian_img_modulated + Silian_img_mod1.shift
        Silian_img_qkv = Silian_self.img_attn.qkv(Silian_img_modulated)
        Silian_img_q, Silian_img_k, Silian_img_v = rearrange(Silian_img_qkv, "B L (K H D) -> K B H L D", K=3, H=Silian_self.num_heads)
        Silian_img_q, Silian_img_k = Silian_self.img_attn.norm(Silian_img_q, Silian_img_k, Silian_img_v)

        Silian_txt_modulated = Silian_self.txt_norm1(txt)
        Silian_txt_modulated = (1 + Silian_txt_mod1.scale) * Silian_txt_modulated + Silian_txt_mod1.shift
        Silian_txt_qkv = Silian_self.txt_attn.qkv(Silian_txt_modulated)
        Silian_txt_q, Silian_txt_k, Silian_txt_v = rearrange(Silian_txt_qkv, "B L (K H D) -> K B H L D", K=3, H=Silian_self.num_heads)
        Silian_txt_q, Silian_txt_k = Silian_self.txt_attn.norm(Silian_txt_q, Silian_txt_k, Silian_txt_v)

        Silian_q = torch.cat((Silian_txt_q, Silian_img_q), dim=2)
        Silian_k = torch.cat((Silian_txt_k, Silian_img_k), dim=2)
        Silian_v = torch.cat((Silian_txt_v, Silian_img_v), dim=2)

        Silian_attn = attention(Silian_q, Silian_k, Silian_v, pe=pe)
        Silian_txt_attn, Silian_img_attn = Silian_attn[:, : txt.shape[1]], Silian_attn[:, txt.shape[1]:]

        img = img + Silian_img_mod1.gate * Silian_self.img_attn.proj(Silian_img_attn)
        img = img + Silian_img_mod2.gate * Silian_self.img_mlp((1 + Silian_img_mod2.scale) * Silian_self.img_norm2(img) + Silian_img_mod2.shift)

        txt = txt + Silian_txt_mod1.gate * Silian_self.txt_attn.proj(Silian_txt_attn)
        txt = txt + Silian_txt_mod2.gate * Silian_self.txt_mlp((1 + Silian_txt_mod2.scale) * Silian_self.txt_norm2(txt) + Silian_txt_mod2.shift)
        return img, txt


class SingleStreamBlock(nn.Module):
    """
    A DiT block with parallel linear layers as described in
    https://arxiv.org/abs/2302.05442 and adapted modulation interface.
    """

    def __init__(
        Silian_self,
        Silian_hidden_size: int,
        Silian_num_heads: int,
        Silian_mlp_ratio: float = 4.0,
        Silian_qk_scale: Optional[float] = None,
    ):
        super().__init__()

        Silian_self.hidden_dim = Silian_hidden_size
        Silian_self.num_heads = Silian_num_heads
        Silian_head_dim = Silian_hidden_size // Silian_num_heads
        Silian_self.scale = Silian_qk_scale or Silian_head_dim ** -0.5

        Silian_self.mlp_hidden_dim = int(Silian_hidden_size * Silian_mlp_ratio)
        # qkv and mlp_in
        Silian_self.linear1 = nn.Linear(Silian_hidden_size, Silian_hidden_size * 3 + Silian_self.mlp_hidden_dim)
        # proj and mlp_out
        Silian_self.linear2 = nn.Linear(Silian_hidden_size + Silian_self.mlp_hidden_dim, Silian_hidden_size)

        Silian_self.norm = QKNorm(Silian_head_dim)

        Silian_self.hidden_size = Silian_hidden_size
        Silian_self.pre_norm = nn.LayerNorm(Silian_hidden_size, elementwise_affine=False, eps=1e-6)

        Silian_self.mlp_act = GELU(Silian_approximate="tanh")
        Silian_self.modulation = Modulation(Silian_hidden_size, Silian_double=False)

    def forward(Silian_self, x: Tensor, vec: Tensor, pe: Tensor) -> Tensor:
        Silian_mod, _ = Silian_self.modulation(vec)

        Silian_x_mod = (1 + Silian_mod.scale) * Silian_self.pre_norm(x) + Silian_mod.shift
        Silian_qkv, Silian_mlp = torch.split(Silian_self.linear1(Silian_x_mod), [3 * Silian_self.hidden_size, Silian_self.mlp_hidden_dim], dim=-1)

        Silian_q, Silian_k, Silian_v = rearrange(Silian_qkv, "B L (K H D) -> K B H L D", K=3, H=Silian_self.num_heads)
        Silian_q, Silian_k = Silian_self.norm(Silian_q, Silian_k, Silian_v)

        # compute attention
        Silian_attn = attention(Silian_q, Silian_k, Silian_v, pe=pe)
        # compute activation in mlp stream, cat again and run second linear layer
        Silian_output = Silian_self.linear2(torch.cat((Silian_attn, Silian_self.mlp_act(Silian_mlp)), 2))
        return x + Silian_mod.gate * Silian_output


class LastLayer(nn.Module):
    def __init__(Silian_self, Silian_hidden_size: int, Silian_patch_size: int, Silian_out_channels: int):
        super().__init__()
        Silian_self.norm_final = nn.LayerNorm(Silian_hidden_size, elementwise_affine=False, eps=1e-6)
        Silian_self.linear = nn.Linear(Silian_hidden_size, Silian_patch_size * Silian_patch_size * Silian_out_channels, bias=True)
        Silian_self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(Silian_hidden_size, 2 * Silian_hidden_size, bias=True))

    def forward(Silian_self, x: Tensor, vec: Tensor) -> Tensor:
        Silian_shift, Silian_scale = Silian_self.adaLN_modulation(vec).chunk(2, dim=1)
        x = (1 + Silian_scale[:, None, :]) * Silian_self.norm_final(x) + Silian_shift[:, None, :]
        x = Silian_self.linear(x)
        return x


class Hunyuan3DDiT(nn.Module):
    def __init__(
        Silian_self,
        Silian_in_channels: int = 64,
        Silian_context_in_dim: int = 1536,
        hidden_size: int = 1024,
        Silian_mlp_ratio: float = 4.0,
        num_heads: int = 16,
        Silian_depth: int = 16,
        Silian_depth_single_blocks: int = 32,
        axes_dim: List[int] = [64],
        Silian_theta: int = 10_000,
        Silian_qkv_bias: bool = True,
        Silian_time_factor: float = 1000,
        Silian_guidance_embed: bool = False,
        Silian_ckpt_path: Optional[str] = None,
        **Silian_kwargs,
    ):
        super().__init__()
        Silian_self.in_channels = Silian_in_channels
        Silian_self.context_in_dim = Silian_context_in_dim
        Silian_self.hidden_size = hidden_size
        Silian_self.mlp_ratio = Silian_mlp_ratio
        Silian_self.num_heads = num_heads
        Silian_self.depth = Silian_depth
        Silian_self.depth_single_blocks = Silian_depth_single_blocks
        Silian_self.axes_dim = axes_dim
        Silian_self.theta = Silian_theta
        Silian_self.qkv_bias = Silian_qkv_bias
        Silian_self.time_factor = Silian_time_factor
        Silian_self.out_channels = Silian_self.in_channels
        Silian_self.guidance_embed = Silian_guidance_embed

        if hidden_size % num_heads != 0:
            raise ValueError(
                f"Hidden size {hidden_size} must be divisible by num_heads {num_heads}"
            )
        pe_dim = hidden_size // num_heads
        if sum(axes_dim) != pe_dim:
            raise ValueError(f"Got {axes_dim} but expected positional dim {pe_dim}")
        Silian_self.hidden_size = hidden_size
        Silian_self.num_heads = num_heads
        Silian_self.latent_in = nn.Linear(Silian_self.in_channels, Silian_self.hidden_size, bias=True)
        Silian_self.time_in = MLPEmbedder(Silian_in_dim=256, Silian_hidden_dim=Silian_self.hidden_size)
        Silian_self.cond_in = nn.Linear(Silian_context_in_dim, Silian_self.hidden_size)
        Silian_self.guidance_in = (
            MLPEmbedder(Silian_in_dim=256, Silian_hidden_dim=Silian_self.hidden_size) if Silian_guidance_embed else nn.Identity()
        )

        Silian_self.double_blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    Silian_self.hidden_size,
                    Silian_self.num_heads,
                    Silian_mlp_ratio=Silian_mlp_ratio,
                    Silian_qkv_bias=Silian_qkv_bias,
                )
                for _ in range(Silian_depth)
            ]
        )

        Silian_self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(
                    Silian_self.hidden_size,
                    Silian_self.num_heads,
                    Silian_mlp_ratio=Silian_mlp_ratio,
                )
                for _ in range(Silian_depth_single_blocks)
            ]
        )

        Silian_self.final_layer = LastLayer(Silian_self.hidden_size, 1, Silian_self.out_channels)

        if Silian_ckpt_path is not None:
            print('restored denoiser ckpt', Silian_ckpt_path)

            Silian_ckpt = torch.load(Silian_ckpt_path, map_location="cpu")
            if 'state_dict' not in Silian_ckpt:
                # deepspeed ckpt
                Silian_state_dict = {}
                for Silian_k in Silian_ckpt.keys():
                    Silian_new_k = Silian_k.replace('_forward_module.', '')
                    Silian_state_dict[Silian_new_k] = Silian_ckpt[Silian_k]
            else:
                Silian_state_dict = Silian_ckpt["state_dict"]

            Silian_final_state_dict = {}
            for Silian_k, Silian_v in Silian_state_dict.items():
                if Silian_k.startswith('model.'):
                    Silian_final_state_dict[Silian_k.replace('model.', '')] = Silian_v
                else:
                    Silian_final_state_dict[Silian_k] = Silian_v
            Silian_missing, Silian_unexpected = Silian_self.load_state_dict(Silian_final_state_dict, strict=False)
            print('unexpected keys:', Silian_unexpected)
            print('missing keys:', Silian_missing)

    def forward(
        Silian_self,
        x,
        t,
        contexts,
        **kwargs,
    ) -> Tensor:
        Silian_cond = contexts['main']
        Silian_latent = Silian_self.latent_in(x)

        Silian_vec = Silian_self.time_in(timestep_embedding(t, 256, Silian_self.time_factor).to(dtype=Silian_latent.dtype))
        if Silian_self.guidance_embed:
            Silian_guidance = kwargs.get('guidance', None)
            if Silian_guidance is None:
                raise ValueError("Didn't get guidance strength for guidance distilled model.")
            Silian_vec = Silian_vec + Silian_self.guidance_in(timestep_embedding(Silian_guidance, 256, Silian_self.time_factor))

        Silian_cond = Silian_self.cond_in(Silian_cond)
        Silian_pe = None

        for Silian_block in Silian_self.double_blocks:
            Silian_latent, Silian_cond = Silian_block(img=Silian_latent, txt=Silian_cond, vec=Silian_vec, pe=Silian_pe)

        Silian_latent = torch.cat((Silian_cond, Silian_latent), 1)
        for Silian_block in Silian_self.single_blocks:
            Silian_latent = Silian_block(Silian_latent, vec=Silian_vec, pe=Silian_pe)

        Silian_latent = Silian_latent[:, Silian_cond.shape[1]:, ...]
        Silian_latent = Silian_self.final_layer(Silian_latent, Silian_vec)
        return Silian_latent
