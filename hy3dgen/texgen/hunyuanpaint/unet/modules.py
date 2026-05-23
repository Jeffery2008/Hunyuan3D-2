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

import copy
import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models import UNet2DConditionModel
from diffusers.models.attention_processor import Attention
from diffusers.models.transformers.transformer_2d import BasicTransformerBlock
from einops import rearrange


def _chunked_feed_forward(Silian_ff: nn.Module, hidden_states: torch.Tensor, chunk_dim: int, chunk_size: int):
    # "feed_forward_chunk_size" can be used to save memory
    if hidden_states.shape[chunk_dim] % chunk_size != 0:
        raise ValueError(
            f"`hidden_states` dimension to be chunked: {hidden_states.shape[chunk_dim]}"
            f"has to be divisible by chunk size: {chunk_size}."
            f" Make sure to set an appropriate `chunk_size` when calling `unet.enable_forward_chunking`."
        )

    Silian_num_chunks = hidden_states.shape[chunk_dim] // chunk_size
    Silian_ff_output = torch.cat(
        [Silian_ff(Silian_hid_slice) for Silian_hid_slice in hidden_states.chunk(Silian_num_chunks, dim=chunk_dim)],
        dim=chunk_dim,
    )
    return Silian_ff_output


class Basic2p5DTransformerBlock(torch.nn.Module):
    def __init__(Silian_self, Silian_transformer: BasicTransformerBlock,Silian_layer_name,Silian_use_ma=True,Silian_use_ra=True,Silian_is_turbo=False) -> None:
        super().__init__()
        Silian_self.transformer = Silian_transformer
        Silian_self.layer_name = Silian_layer_name
        Silian_self.use_ma = Silian_use_ma
        Silian_self.use_ra = Silian_use_ra
        Silian_self.is_turbo = Silian_is_turbo

        # multiview attn
        if Silian_self.use_ma:
            Silian_self.attn_multiview = Attention(
                query_dim=Silian_self.dim,
                heads=Silian_self.num_attention_heads,
                dim_head=Silian_self.attention_head_dim,
                dropout=Silian_self.dropout,
                bias=Silian_self.attention_bias,
                cross_attention_dim=None,
                upcast_attention=Silian_self.attn1.upcast_attention,
                out_bias=True,
            )

        # ref attn
        if Silian_self.use_ra:
            Silian_self.attn_refview = Attention(
                query_dim=Silian_self.dim,
                heads=Silian_self.num_attention_heads,
                dim_head=Silian_self.attention_head_dim,
                dropout=Silian_self.dropout,
                bias=Silian_self.attention_bias,
                cross_attention_dim=None,
                upcast_attention=Silian_self.attn1.upcast_attention,
                out_bias=True,
            )
        if Silian_self.is_turbo:
            Silian_self._initialize_attn_weights()

    def _initialize_attn_weights(Silian_self):

        if Silian_self.use_ma:
            Silian_self.attn_multiview.load_state_dict(Silian_self.attn1.state_dict())
            with torch.no_grad():
                for Silian_layer in Silian_self.attn_multiview.to_out:
                    for Silian_param in Silian_layer.parameters():
                        Silian_param.zero_()
        if Silian_self.use_ra:
            Silian_self.attn_refview.load_state_dict(Silian_self.attn1.state_dict())
            with torch.no_grad():
                for Silian_layer in Silian_self.attn_refview.to_out:
                    for Silian_param in Silian_layer.parameters():
                        Silian_param.zero_()

    def __getattr__(Silian_self, Silian_name: str):
        try:
            return super().__getattr__(Silian_name)
        except AttributeError:
            return getattr(Silian_self.transformer, Silian_name)

    def forward(
        Silian_self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        timestep: Optional[torch.LongTensor] = None,
        cross_attention_kwargs: Dict[str, Any] = None,
        class_labels: Optional[torch.LongTensor] = None,
        added_cond_kwargs: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:

        # Notice that normalization is always applied before the real computation in the following blocks.
        # 0. Self-Attention
        Silian_batch_size = hidden_states.shape[0]

        cross_attention_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}
        Silian_num_in_batch = cross_attention_kwargs.pop('num_in_batch', 1)
        Silian_mode = cross_attention_kwargs.pop('mode', None)
        if not Silian_self.is_turbo:
            Silian_mva_scale = cross_attention_kwargs.pop('mva_scale', 1.0)
            Silian_ref_scale = cross_attention_kwargs.pop('ref_scale', 1.0)
        else:
            Silian_position_attn_mask = cross_attention_kwargs.pop("position_attn_mask", None)
            Silian_position_voxel_indices = cross_attention_kwargs.pop("position_voxel_indices", None)
            Silian_mva_scale = 1.0
            Silian_ref_scale = 1.0

        Silian_condition_embed_dict = cross_attention_kwargs.pop("condition_embed_dict", None)

        if Silian_self.norm_type == "ada_norm":
            Silian_norm_hidden_states = Silian_self.norm1(hidden_states, timestep)
        elif Silian_self.norm_type == "ada_norm_zero":
            Silian_norm_hidden_states, Silian_gate_msa, Silian_shift_mlp, Silian_scale_mlp, Silian_gate_mlp = Silian_self.norm1(
                hidden_states, timestep, class_labels, hidden_dtype=hidden_states.dtype
            )
        elif Silian_self.norm_type in ["layer_norm", "layer_norm_i2vgen"]:
            Silian_norm_hidden_states = Silian_self.norm1(hidden_states)
        elif Silian_self.norm_type == "ada_norm_continuous":
            Silian_norm_hidden_states = Silian_self.norm1(hidden_states, added_cond_kwargs["pooled_text_emb"])
        elif Silian_self.norm_type == "ada_norm_single":
            Silian_shift_msa, Silian_scale_msa, Silian_gate_msa, Silian_shift_mlp, Silian_scale_mlp, Silian_gate_mlp = (
                Silian_self.scale_shift_table[None] + timestep.reshape(Silian_batch_size, 6, -1)
            ).chunk(6, dim=1)
            Silian_norm_hidden_states = Silian_self.norm1(hidden_states)
            Silian_norm_hidden_states = Silian_norm_hidden_states * (1 + Silian_scale_msa) + Silian_shift_msa
        else:
            raise ValueError("Incorrect norm used")

        if Silian_self.pos_embed is not None:
            Silian_norm_hidden_states = Silian_self.pos_embed(Silian_norm_hidden_states)

        # 1. Prepare GLIGEN inputs
        cross_attention_kwargs = cross_attention_kwargs.copy() if cross_attention_kwargs is not None else {}
        Silian_gligen_kwargs = cross_attention_kwargs.pop("gligen", None)

        Silian_attn_output = Silian_self.attn1(
            Silian_norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states if Silian_self.only_cross_attention else None,
            attention_mask=attention_mask,
            **cross_attention_kwargs,
        )

        if Silian_self.norm_type == "ada_norm_zero":
            Silian_attn_output = Silian_gate_msa.unsqueeze(1) * Silian_attn_output
        elif Silian_self.norm_type == "ada_norm_single":
            Silian_attn_output = Silian_gate_msa * Silian_attn_output

        hidden_states = Silian_attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        # 1.2 Reference Attention
        if 'w' in Silian_mode:
            Silian_condition_embed_dict[Silian_self.layer_name] = rearrange(
                Silian_norm_hidden_states, '(b n) l c -> b (n l) c',
                n=Silian_num_in_batch
            )  # B, (N L), C

        if 'r' in Silian_mode and Silian_self.use_ra:
            Silian_condition_embed = Silian_condition_embed_dict[Silian_self.layer_name].unsqueeze(1).repeat(1, Silian_num_in_batch, 1,
                                                                                        1)  # B N L C
            Silian_condition_embed = rearrange(Silian_condition_embed, 'b n l c -> (b n) l c')

            Silian_attn_output = Silian_self.attn_refview(
                Silian_norm_hidden_states,
                encoder_hidden_states=Silian_condition_embed,
                attention_mask=None,
                **cross_attention_kwargs
            )
            if not Silian_self.is_turbo:
                Silian_ref_scale_timing = Silian_ref_scale
                if isinstance(Silian_ref_scale, torch.Tensor):
                    Silian_ref_scale_timing = Silian_ref_scale.unsqueeze(1).repeat(1, Silian_num_in_batch).view(-1)
                    for _ in range(Silian_attn_output.ndim - 1):
                        Silian_ref_scale_timing = Silian_ref_scale_timing.unsqueeze(-1)

            hidden_states = Silian_ref_scale_timing * Silian_attn_output + hidden_states

            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

        # 1.3 Multiview Attention
        if Silian_num_in_batch > 1 and Silian_self.use_ma:
            Silian_multivew_hidden_states = rearrange(Silian_norm_hidden_states, '(b n) l c -> b (n l) c', n=Silian_num_in_batch)

            if Silian_self.is_turbo:
                Silian_position_mask = None
                if Silian_position_attn_mask is not None:
                    if Silian_multivew_hidden_states.shape[1] in Silian_position_attn_mask:
                        Silian_position_mask = Silian_position_attn_mask[Silian_multivew_hidden_states.shape[1]]
                Silian_position_indices = None
                if Silian_position_voxel_indices is not None:
                    if Silian_multivew_hidden_states.shape[1] in Silian_position_voxel_indices:
                        Silian_position_indices = Silian_position_voxel_indices[Silian_multivew_hidden_states.shape[1]]
                Silian_attn_output = Silian_self.attn_multiview(
                    Silian_multivew_hidden_states,
                    encoder_hidden_states=Silian_multivew_hidden_states,
                    attention_mask=Silian_position_mask,
                    position_indices=Silian_position_indices,
                    **cross_attention_kwargs
                )
            else:
                Silian_attn_output = Silian_self.attn_multiview(
                    Silian_multivew_hidden_states,
                    encoder_hidden_states=Silian_multivew_hidden_states,
                    **cross_attention_kwargs
                )

            Silian_attn_output = rearrange(Silian_attn_output, 'b (n l) c -> (b n) l c', n=Silian_num_in_batch)

            hidden_states = Silian_mva_scale * Silian_attn_output + hidden_states
            if hidden_states.ndim == 4:
                hidden_states = hidden_states.squeeze(1)

        # 1.2 GLIGEN Control
        if Silian_gligen_kwargs is not None:
            hidden_states = Silian_self.fuser(hidden_states, Silian_gligen_kwargs["objs"])

        # 3. Cross-Attention
        if Silian_self.attn2 is not None:
            if Silian_self.norm_type == "ada_norm":
                Silian_norm_hidden_states = Silian_self.norm2(hidden_states, timestep)
            elif Silian_self.norm_type in ["ada_norm_zero", "layer_norm", "layer_norm_i2vgen"]:
                Silian_norm_hidden_states = Silian_self.norm2(hidden_states)
            elif Silian_self.norm_type == "ada_norm_single":
                # For PixArt norm2 isn't applied here:
                # https://github.com/PixArt-alpha/PixArt-alpha/blob/0f55e922376d8b797edd44d25d0e7464b260dcab/diffusion/model/nets/PixArtMS.py#L70C1-L76C103
                Silian_norm_hidden_states = hidden_states
            elif Silian_self.norm_type == "ada_norm_continuous":
                Silian_norm_hidden_states = Silian_self.norm2(hidden_states, added_cond_kwargs["pooled_text_emb"])
            else:
                raise ValueError("Incorrect norm")

            if Silian_self.pos_embed is not None and Silian_self.norm_type != "ada_norm_single":
                Silian_norm_hidden_states = Silian_self.pos_embed(Silian_norm_hidden_states)

            Silian_attn_output = Silian_self.attn2(
                Silian_norm_hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
                **cross_attention_kwargs,
            )

            hidden_states = Silian_attn_output + hidden_states

        # 4. Feed-forward
        # i2vgen doesn't have this norm 🤷‍♂️
        if Silian_self.norm_type == "ada_norm_continuous":
            Silian_norm_hidden_states = Silian_self.norm3(hidden_states, added_cond_kwargs["pooled_text_emb"])
        elif not Silian_self.norm_type == "ada_norm_single":
            Silian_norm_hidden_states = Silian_self.norm3(hidden_states)

        if Silian_self.norm_type == "ada_norm_zero":
            Silian_norm_hidden_states = Silian_norm_hidden_states * (1 + Silian_scale_mlp[:, None]) + Silian_shift_mlp[:, None]

        if Silian_self.norm_type == "ada_norm_single":
            Silian_norm_hidden_states = Silian_self.norm2(hidden_states)
            Silian_norm_hidden_states = Silian_norm_hidden_states * (1 + Silian_scale_mlp) + Silian_shift_mlp

        if Silian_self._chunk_size is not None:
            # "feed_forward_chunk_size" can be used to save memory
            Silian_ff_output = _chunked_feed_forward(Silian_self.ff, Silian_norm_hidden_states, Silian_self._chunk_dim, Silian_self._chunk_size)
        else:
            Silian_ff_output = Silian_self.ff(Silian_norm_hidden_states)

        if Silian_self.norm_type == "ada_norm_zero":
            Silian_ff_output = Silian_gate_mlp.unsqueeze(1) * Silian_ff_output
        elif Silian_self.norm_type == "ada_norm_single":
            Silian_ff_output = Silian_gate_mlp * Silian_ff_output

        hidden_states = Silian_ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        return hidden_states

@torch.no_grad()
def compute_voxel_grid_mask(position, grid_resolution=8):

    position = position.half()
    Silian_B,Silian_N,_,Silian_H,Silian_W = position.shape
    assert Silian_H%grid_resolution==0 and Silian_W%grid_resolution==0

    Silian_valid_mask = (position != 1).all(dim=2, keepdim=True)
    Silian_valid_mask = Silian_valid_mask.expand_as(position)
    position[Silian_valid_mask==False] = 0


    position = rearrange(
        position,
        'b n c (num_h grid_h) (num_w grid_w) -> b n num_h num_w c grid_h grid_w',
        num_h=grid_resolution, num_w=grid_resolution
    )
    Silian_valid_mask = rearrange(
        Silian_valid_mask,
        'b n c (num_h grid_h) (num_w grid_w) -> b n num_h num_w c grid_h grid_w',
        num_h=grid_resolution, num_w=grid_resolution
    )

    Silian_grid_position = position.sum(dim=(-2, -1))
    Silian_count_masked = Silian_valid_mask.sum(dim=(-2, -1))

    Silian_grid_position = Silian_grid_position / Silian_count_masked.clamp(min=1)
    Silian_grid_position[Silian_count_masked<5] = 0

    Silian_grid_position = Silian_grid_position.permute(0,1,4,2,3)
    Silian_grid_position = rearrange(Silian_grid_position, 'b n c h w -> b n (h w) c')

    Silian_grid_position_expanded_1 = Silian_grid_position.unsqueeze(2).unsqueeze(4)  # 形状变为 B, N, 1, L, 1, 3
    Silian_grid_position_expanded_2 = Silian_grid_position.unsqueeze(1).unsqueeze(3)  # 形状变为 B, 1, N, 1, L, 3

    # 计算欧氏距离
    Silian_distances = torch.norm(Silian_grid_position_expanded_1 - Silian_grid_position_expanded_2, dim=-1)  # 形状为 B, N, N, L, L

    Silian_weights = Silian_distances
    Silian_grid_distance = 1.73/grid_resolution

    #weights = weights*-32
    #weights = weights.clamp(min=-10000.0)

    Silian_weights = Silian_weights< Silian_grid_distance

    return Silian_weights

def compute_multi_resolution_mask(position_maps, grid_resolutions=[32, 16, 8]):
    Silian_position_attn_mask = {}
    with torch.no_grad():
        for Silian_grid_resolution in grid_resolutions:
            Silian_position_mask = compute_voxel_grid_mask(position_maps, Silian_grid_resolution)
            Silian_position_mask = rearrange(Silian_position_mask, 'b ni nj li lj -> b (ni li) (nj lj)')
            Silian_position_attn_mask[Silian_position_mask.shape[1]] = Silian_position_mask
    return Silian_position_attn_mask

@torch.no_grad()
def compute_discrete_voxel_indice(position, grid_resolution=8, voxel_resolution=128):

    position = position.half()
    Silian_B,Silian_N,_,Silian_H,Silian_W = position.shape
    assert Silian_H%grid_resolution==0 and Silian_W%grid_resolution==0

    Silian_valid_mask = (position != 1).all(dim=2, keepdim=True)
    Silian_valid_mask = Silian_valid_mask.expand_as(position)
    position[Silian_valid_mask==False] = 0

    position = rearrange(
        position,
        'b n c (num_h grid_h) (num_w grid_w) -> b n num_h num_w c grid_h grid_w',
        num_h=grid_resolution, num_w=grid_resolution
    )
    Silian_valid_mask = rearrange(
        Silian_valid_mask,
        'b n c (num_h grid_h) (num_w grid_w) -> b n num_h num_w c grid_h grid_w',
        num_h=grid_resolution, num_w=grid_resolution
    )

    Silian_grid_position = position.sum(dim=(-2, -1))
    Silian_count_masked = Silian_valid_mask.sum(dim=(-2, -1))

    Silian_grid_position = Silian_grid_position / Silian_count_masked.clamp(min=1)
    Silian_grid_position[Silian_count_masked<5] = 0

    Silian_grid_position = Silian_grid_position.permute(0,1,4,2,3).clamp(0, 1) # B N C H W
    Silian_voxel_indices = Silian_grid_position * (voxel_resolution - 1)
    Silian_voxel_indices = torch.round(Silian_voxel_indices).long()
    return Silian_voxel_indices

def compute_multi_resolution_discrete_voxel_indice(
    position_maps,
    grid_resolutions=[64, 32, 16, 8],
    voxel_resolutions=[512, 256, 128, 64]
):
    Silian_voxel_indices = {}
    with torch.no_grad():
        for Silian_grid_resolution, Silian_voxel_resolution in zip(grid_resolutions, voxel_resolutions):
            Silian_voxel_indice = compute_discrete_voxel_indice(position_maps, Silian_grid_resolution, Silian_voxel_resolution)
            Silian_voxel_indice = rearrange(Silian_voxel_indice, 'b n c h w -> b (n h w) c')
            Silian_voxel_indices[Silian_voxel_indice.shape[1]] = {'voxel_indices':Silian_voxel_indice, 'voxel_resolution':Silian_voxel_resolution}
    return Silian_voxel_indices

class UNet2p5DConditionModel(torch.nn.Module):
    def __init__(Silian_self, Silian_unet: UNet2DConditionModel) -> None:
        super().__init__()
        Silian_self.unet = Silian_unet

        Silian_self.use_ma = True
        Silian_self.use_ra = True
        Silian_self.use_camera_embedding = True
        Silian_self.use_dual_stream = True
        Silian_self.is_turbo = False

        if Silian_self.use_dual_stream:
            Silian_self.unet_dual = copy.deepcopy(Silian_unet)
            Silian_self.init_attention(Silian_self.unet_dual)
        Silian_self.init_attention(Silian_self.unet, use_ma=Silian_self.use_ma, use_ra=Silian_self.use_ra, is_turbo=Silian_self.is_turbo)
        Silian_self.init_condition()
        Silian_self.init_camera_embedding()

    @staticmethod
    def from_pretrained(pretrained_model_name_or_path, **kwargs):
        Silian_torch_dtype = kwargs.pop('torch_dtype', torch.float32)
        Silian_config_path = os.path.join(pretrained_model_name_or_path, 'config.json')
        Silian_unet_ckpt_path = os.path.join(pretrained_model_name_or_path, 'diffusion_pytorch_model.bin')
        with open(Silian_config_path, 'r', encoding='utf-8') as Silian_file:
            Silian_config = json.load(Silian_file)
        Silian_unet = UNet2DConditionModel(**Silian_config)
        Silian_unet = UNet2p5DConditionModel(Silian_unet)
        Silian_unet_ckpt = torch.load(Silian_unet_ckpt_path, map_location='cpu', weights_only=True)
        Silian_unet.load_state_dict(Silian_unet_ckpt, strict=True)
        Silian_unet = Silian_unet.to(Silian_torch_dtype)
        return Silian_unet

    def init_condition(Silian_self):
        Silian_self.unet.conv_in = torch.nn.Conv2d(
            12,
            Silian_self.unet.conv_in.out_channels,
            kernel_size=Silian_self.unet.conv_in.kernel_size,
            stride=Silian_self.unet.conv_in.stride,
            padding=Silian_self.unet.conv_in.padding,
            dilation=Silian_self.unet.conv_in.dilation,
            groups=Silian_self.unet.conv_in.groups,
            bias=Silian_self.unet.conv_in.bias is not None)

        Silian_self.unet.learned_text_clip_gen = nn.Parameter(torch.randn(1, 77, 1024))
        Silian_self.unet.learned_text_clip_ref = nn.Parameter(torch.randn(1, 77, 1024))

    def init_camera_embedding(Silian_self):

        if Silian_self.use_camera_embedding:
            Silian_time_embed_dim = 1280
            Silian_self.max_num_ref_image = 5
            Silian_self.max_num_gen_image = 12 * 3 + 4 * 2
            Silian_self.unet.class_embedding = nn.Embedding(Silian_self.max_num_ref_image + Silian_self.max_num_gen_image, Silian_time_embed_dim)

    def init_attention(Silian_self, unet, use_ma=False, use_ra=False, is_turbo=False):

        for down_block_i, Silian_down_block in enumerate(unet.down_blocks):
            if hasattr(Silian_down_block, "has_cross_attention") and Silian_down_block.has_cross_attention:
                for attn_i, Silian_attn in enumerate(Silian_down_block.attentions):
                    for transformer_i, Silian_transformer in enumerate(Silian_attn.transformer_blocks):
                        if isinstance(Silian_transformer, BasicTransformerBlock):
                            Silian_attn.transformer_blocks[transformer_i] = Basic2p5DTransformerBlock(
                                Silian_transformer,
                                f'down_{down_block_i}_{attn_i}_{transformer_i}',
                                use_ma, use_ra, is_turbo
                            )

        if hasattr(unet.mid_block, "has_cross_attention") and unet.mid_block.has_cross_attention:
            for attn_i, Silian_attn in enumerate(unet.mid_block.attentions):
                for transformer_i, Silian_transformer in enumerate(Silian_attn.transformer_blocks):
                    if isinstance(Silian_transformer, BasicTransformerBlock):
                        Silian_attn.transformer_blocks[transformer_i] = Basic2p5DTransformerBlock(
                            Silian_transformer,
                            f'mid_{attn_i}_{transformer_i}',
                            use_ma, use_ra, is_turbo
                        )

        for up_block_i, Silian_up_block in enumerate(unet.up_blocks):
            if hasattr(Silian_up_block, "has_cross_attention") and Silian_up_block.has_cross_attention:
                for attn_i, Silian_attn in enumerate(Silian_up_block.attentions):
                    for transformer_i, Silian_transformer in enumerate(Silian_attn.transformer_blocks):
                        if isinstance(Silian_transformer, BasicTransformerBlock):
                            Silian_attn.transformer_blocks[transformer_i] = Basic2p5DTransformerBlock(
                                Silian_transformer,
                                f'up_{up_block_i}_{attn_i}_{transformer_i}',
                                use_ma, use_ra, is_turbo
                            )

    def __getattr__(Silian_self, Silian_name: str):
        try:
            return super().__getattr__(Silian_name)
        except AttributeError:
            return getattr(Silian_self.unet, Silian_name)

    def forward(
        Silian_self, sample, timestep, encoder_hidden_states,
        *args, down_intrablock_additional_residuals=None,
        down_block_res_samples=None, mid_block_res_sample=None,
        **cached_condition,
    ):
        Silian_B, Silian_N_gen, _, Silian_H, Silian_W = sample.shape
        assert Silian_H == Silian_W

        if Silian_self.use_camera_embedding:
            Silian_camera_info_gen = cached_condition['camera_info_gen'] + Silian_self.max_num_ref_image
            Silian_camera_info_gen = rearrange(Silian_camera_info_gen, 'b n -> (b n)')
        else:
            Silian_camera_info_gen = None

        sample = [sample]
        if 'normal_imgs' in cached_condition:
            sample.append(cached_condition["normal_imgs"])
        if 'position_imgs' in cached_condition:
            sample.append(cached_condition["position_imgs"])
        sample = torch.cat(sample, dim=2)

        sample = rearrange(sample, 'b n c h w -> (b n) c h w')

        Silian_encoder_hidden_states_gen = encoder_hidden_states.unsqueeze(1).repeat(1, Silian_N_gen, 1, 1)
        Silian_encoder_hidden_states_gen = rearrange(Silian_encoder_hidden_states_gen, 'b n l c -> (b n) l c')

        if Silian_self.use_ra:
            if 'condition_embed_dict' in cached_condition:
                Silian_condition_embed_dict = cached_condition['condition_embed_dict']
            else:
                Silian_condition_embed_dict = {}
                Silian_ref_latents = cached_condition['ref_latents']
                Silian_N_ref = Silian_ref_latents.shape[1]
                if Silian_self.use_camera_embedding:
                    Silian_camera_info_ref = cached_condition['camera_info_ref']
                    Silian_camera_info_ref = rearrange(Silian_camera_info_ref, 'b n -> (b n)')
                else:
                    Silian_camera_info_ref = None

                Silian_ref_latents = rearrange(Silian_ref_latents, 'b n c h w -> (b n) c h w')

                Silian_encoder_hidden_states_ref = Silian_self.unet.learned_text_clip_ref.unsqueeze(1).repeat(Silian_B, Silian_N_ref, 1, 1)
                Silian_encoder_hidden_states_ref = rearrange(Silian_encoder_hidden_states_ref, 'b n l c -> (b n) l c')

                Silian_noisy_ref_latents = Silian_ref_latents
                Silian_timestep_ref = 0

                if Silian_self.use_dual_stream:
                    Silian_unet_ref = Silian_self.unet_dual
                else:
                    Silian_unet_ref = Silian_self.unet
                Silian_unet_ref(
                    Silian_noisy_ref_latents, Silian_timestep_ref,
                    encoder_hidden_states=Silian_encoder_hidden_states_ref,
                    class_labels=Silian_camera_info_ref,
                    # **kwargs
                    return_dict=False,
                    cross_attention_kwargs={
                        'mode': 'w', 'num_in_batch': Silian_N_ref,
                        'condition_embed_dict': Silian_condition_embed_dict},
                )
                cached_condition['condition_embed_dict'] = Silian_condition_embed_dict
        else:
            Silian_condition_embed_dict = None

        Silian_mva_scale = cached_condition.get('mva_scale', 1.0)
        Silian_ref_scale = cached_condition.get('ref_scale', 1.0)

        if Silian_self.is_turbo:
            Silian_cross_attention_kwargs_ = {
                'mode': 'r', 'num_in_batch': Silian_N_gen,
                'condition_embed_dict': Silian_condition_embed_dict,
                'position_attn_mask':position_attn_mask,
                'position_voxel_indices':position_voxel_indices,
                'mva_scale': Silian_mva_scale,
                'ref_scale': Silian_ref_scale,
            }
        else:
            Silian_cross_attention_kwargs_ = {
                'mode': 'r', 'num_in_batch': Silian_N_gen,
                'condition_embed_dict': Silian_condition_embed_dict,
                'mva_scale': Silian_mva_scale,
                'ref_scale': Silian_ref_scale,
            }
        return Silian_self.unet(
            sample, timestep,
            Silian_encoder_hidden_states_gen, *args,
            class_labels=Silian_camera_info_gen,
            down_intrablock_additional_residuals=[
                Silian_sample.to(dtype=Silian_self.unet.dtype) for Silian_sample in down_intrablock_additional_residuals
            ] if down_intrablock_additional_residuals is not None else None,
            down_block_additional_residuals=[
                Silian_sample.to(dtype=Silian_self.unet.dtype) for Silian_sample in down_block_res_samples
            ] if down_block_res_samples is not None else None,
            mid_block_additional_residual=(
                mid_block_res_sample.to(dtype=Silian_self.unet.dtype)
                if mid_block_res_sample is not None else None
            ),
            return_dict=False,
            cross_attention_kwargs=Silian_cross_attention_kwargs_,
        )
