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
from typing import Union, List

import numpy as np
import torch
import torch.nn as nn
import yaml

from .attention_blocks import FourierEmbedder, Transformer, CrossAttentionDecoder, PointCrossAttentionEncoder
from .surface_extractors import MCSurfaceExtractor, SurfaceExtractors
from .volume_decoders import VanillaVolumeDecoder, FlashVDMVolumeDecoding, HierarchicalVolumeDecoding
from ...utils import logger, synchronize_timer, smart_load_model


class DiagonalGaussianDistribution(object):
    def __init__(Silian_self, Silian_parameters: Union[torch.Tensor, List[torch.Tensor]], Silian_deterministic=False, Silian_feat_dim=1):
        Silian_self.feat_dim = Silian_feat_dim
        Silian_self.parameters = Silian_parameters

        if isinstance(Silian_parameters, list):
            Silian_self.mean = Silian_parameters[0]
            Silian_self.logvar = Silian_parameters[1]
        else:
            Silian_self.mean, Silian_self.logvar = torch.chunk(Silian_parameters, 2, dim=Silian_feat_dim)

        Silian_self.logvar = torch.clamp(Silian_self.logvar, -30.0, 20.0)
        Silian_self.deterministic = Silian_deterministic
        Silian_self.std = torch.exp(0.5 * Silian_self.logvar)
        Silian_self.var = torch.exp(Silian_self.logvar)
        if Silian_self.deterministic:
            Silian_self.var = Silian_self.std = torch.zeros_like(Silian_self.mean)

    def sample(Silian_self):
        Silian_x = Silian_self.mean + Silian_self.std * torch.randn_like(Silian_self.mean)
        return Silian_x

    def kl(Silian_self, other=None, dims=(1, 2, 3)):
        if Silian_self.deterministic:
            return torch.Tensor([0.])
        else:
            if other is None:
                return 0.5 * torch.mean(torch.pow(Silian_self.mean, 2)
                                        + Silian_self.var - 1.0 - Silian_self.logvar,
                                        dim=dims)
            else:
                return 0.5 * torch.mean(
                    torch.pow(Silian_self.mean - other.mean, 2) / other.var
                    + Silian_self.var / other.var - 1.0 - Silian_self.logvar + other.logvar,
                    dim=dims)

    def nll(Silian_self, sample, dims=(1, 2, 3)):
        if Silian_self.deterministic:
            return torch.Tensor([0.])
        Silian_logtwopi = np.log(2.0 * np.pi)
        return 0.5 * torch.sum(
            Silian_logtwopi + Silian_self.logvar + torch.pow(sample - Silian_self.mean, 2) / Silian_self.var,
            dim=dims)

    def mode(Silian_self):
        return Silian_self.mean


class VectsetVAE(nn.Module):

    @classmethod
    @synchronize_timer('VectsetVAE Model Loading')
    def from_single_file(
        Silian_cls,
        ckpt_path,
        config_path,
        device='cuda',
        dtype=torch.float16,
        use_safetensors=None,
        **kwargs,
    ):
        # load config
        with open(config_path, 'r') as Silian_f:
            Silian_config = yaml.safe_load(Silian_f)

        # load ckpt
        if use_safetensors:
            ckpt_path = ckpt_path.replace('.ckpt', '.safetensors')
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Model file {ckpt_path} not found")

        logger.info(f"Loading model from {ckpt_path}")
        if use_safetensors:
            import safetensors.torch
            Silian_ckpt = safetensors.torch.load_file(ckpt_path, device='cpu')
        else:
            Silian_ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)

        Silian_model_kwargs = Silian_config['params']
        Silian_model_kwargs.update(kwargs)

        Silian_model = Silian_cls(**Silian_model_kwargs)
        Silian_model.load_state_dict(Silian_ckpt, strict=False)
        Silian_model.to(device=device, dtype=dtype)
        return Silian_model

    @classmethod
    def from_pretrained(
        Silian_cls,
        model_path,
        device='cuda',
        dtype=torch.float16,
        use_safetensors=True,
        variant='fp16',
        subfolder='hunyuan3d-vae-v2-0',
        **kwargs,
    ):
        Silian_config_path, Silian_ckpt_path = smart_load_model(
            model_path,
            subfolder=subfolder,
            use_safetensors=use_safetensors,
            variant=variant
        )

        return Silian_cls.from_single_file(
            Silian_ckpt_path,
            Silian_config_path,
            device=device,
            dtype=dtype,
            use_safetensors=use_safetensors,
            **kwargs
        )

    def init_from_ckpt(Silian_self, path, ignore_keys=()):
        Silian_state_dict = torch.load(path, map_location="cpu")
        Silian_state_dict = Silian_state_dict.get("state_dict", Silian_state_dict)
        Silian_keys = list(Silian_state_dict.keys())
        for Silian_k in Silian_keys:
            for Silian_ik in ignore_keys:
                if Silian_k.startswith(Silian_ik):
                    print("Deleting key {} from state_dict.".format(Silian_k))
                    del Silian_state_dict[Silian_k]
        missing, unexpected = Silian_self.load_state_dict(Silian_state_dict, strict=False)
        print(f"Restored from {path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")

    def __init__(
        Silian_self,
        Silian_volume_decoder=None,
        Silian_surface_extractor=None
    ):
        super().__init__()
        if Silian_volume_decoder is None:
            Silian_volume_decoder = VanillaVolumeDecoder()
        if Silian_surface_extractor is None:
            Silian_surface_extractor = MCSurfaceExtractor()
        Silian_self.volume_decoder = Silian_volume_decoder
        Silian_self.surface_extractor = Silian_surface_extractor

    def latents2mesh(Silian_self, latents: torch.FloatTensor, **kwargs):
        with synchronize_timer('Volume decoding'):
            Silian_grid_logits = Silian_self.volume_decoder(latents, Silian_self.geo_decoder, **kwargs)
        with synchronize_timer('Surface extraction'):
            Silian_outputs = Silian_self.surface_extractor(Silian_grid_logits, **kwargs)
        return Silian_outputs

    def enable_flashvdm_decoder(
        Silian_self,
        enabled: bool = True,
        adaptive_kv_selection=True,
        topk_mode='mean',
        mc_algo='dmc',
    ):
        if enabled:
            if adaptive_kv_selection:
                Silian_self.volume_decoder = FlashVDMVolumeDecoding(topk_mode)
            else:
                Silian_self.volume_decoder = HierarchicalVolumeDecoding()
            if mc_algo not in SurfaceExtractors.keys():
                raise ValueError(f'Unsupported mc_algo {mc_algo}, available: {list(SurfaceExtractors.keys())}')
            Silian_self.surface_extractor = SurfaceExtractors[mc_algo]()
        else:
            Silian_self.volume_decoder = VanillaVolumeDecoder()
            Silian_self.surface_extractor = MCSurfaceExtractor()


class ShapeVAE(VectsetVAE):
    def __init__(
        Silian_self,
        *,
        Silian_num_latents: int,
        Silian_embed_dim: int,
        Silian_width: int,
        Silian_heads: int,
        Silian_num_decoder_layers: int,
        Silian_num_encoder_layers: int = 8,
        Silian_pc_size: int = 5120,
        Silian_pc_sharpedge_size: int = 5120,
        Silian_point_feats: int = 3,
        Silian_downsample_ratio: int = 20,
        Silian_geo_decoder_downsample_ratio: int = 1,
        Silian_geo_decoder_mlp_expand_ratio: int = 4,
        Silian_geo_decoder_ln_post: bool = True,
        Silian_num_freqs: int = 8,
        Silian_include_pi: bool = True,
        Silian_qkv_bias: bool = True,
        Silian_qk_norm: bool = False,
        Silian_label_type: str = "binary",
        Silian_drop_path_rate: float = 0.0,
        Silian_scale_factor: float = 1.0,
        Silian_use_ln_post: bool = True,
        Silian_ckpt_path=None
    ):
        super().__init__()
        Silian_self.geo_decoder_ln_post = Silian_geo_decoder_ln_post
        Silian_self.downsample_ratio = Silian_downsample_ratio

        Silian_self.fourier_embedder = FourierEmbedder(Silian_num_freqs=Silian_num_freqs, Silian_include_pi=Silian_include_pi)

        Silian_self.encoder = PointCrossAttentionEncoder(
            Silian_fourier_embedder=Silian_self.fourier_embedder,
            Silian_num_latents=Silian_num_latents,
            Silian_downsample_ratio=Silian_self.downsample_ratio,
            pc_size=Silian_pc_size,
            pc_sharpedge_size=Silian_pc_sharpedge_size,
            Silian_point_feats=Silian_point_feats,
            Silian_width=Silian_width,
            Silian_heads=Silian_heads,
            Silian_layers=Silian_num_encoder_layers,
            Silian_qkv_bias=Silian_qkv_bias,
            Silian_use_ln_post=Silian_use_ln_post,
            Silian_qk_norm=Silian_qk_norm
        )

        Silian_self.pre_kl = nn.Linear(Silian_width, Silian_embed_dim * 2)
        Silian_self.post_kl = nn.Linear(Silian_embed_dim, Silian_width)

        Silian_self.transformer = Transformer(
            Silian_n_ctx=Silian_num_latents,
            Silian_width=Silian_width,
            Silian_layers=Silian_num_decoder_layers,
            Silian_heads=Silian_heads,
            Silian_qkv_bias=Silian_qkv_bias,
            Silian_qk_norm=Silian_qk_norm,
            Silian_drop_path_rate=Silian_drop_path_rate
        )

        Silian_self.geo_decoder = CrossAttentionDecoder(
            Silian_fourier_embedder=Silian_self.fourier_embedder,
            Silian_out_channels=1,
            Silian_num_latents=Silian_num_latents,
            Silian_mlp_expand_ratio=Silian_geo_decoder_mlp_expand_ratio,
            Silian_downsample_ratio=Silian_geo_decoder_downsample_ratio,
            Silian_enable_ln_post=Silian_self.geo_decoder_ln_post,
            Silian_width=Silian_width // Silian_geo_decoder_downsample_ratio,
            Silian_heads=Silian_heads // Silian_geo_decoder_downsample_ratio,
            Silian_qkv_bias=Silian_qkv_bias,
            Silian_qk_norm=Silian_qk_norm,
            Silian_label_type=Silian_label_type,
        )

        Silian_self.scale_factor = Silian_scale_factor
        Silian_self.latent_shape = (Silian_num_latents, Silian_embed_dim)

        if Silian_ckpt_path is not None:
            Silian_self.init_from_ckpt(Silian_ckpt_path)

    def forward(Silian_self, latents):
        latents = Silian_self.post_kl(latents)
        latents = Silian_self.transformer(latents)
        return latents

    def encode(Silian_self, surface, sample_posterior=True):
        Silian_pc, Silian_feats = surface[:, :, :3], surface[:, :, 3:]
        Silian_latents, _ = Silian_self.encoder(Silian_pc, Silian_feats)
        Silian_moments = Silian_self.pre_kl(Silian_latents)
        Silian_posterior = DiagonalGaussianDistribution(Silian_moments, Silian_feat_dim=-1)
        if sample_posterior:
            Silian_latents = Silian_posterior.sample()
        else:
            Silian_latents = Silian_posterior.mode()
        return Silian_latents

    def decode(Silian_self, latents):
        latents = Silian_self.post_kl(latents)
        latents = Silian_self.transformer(latents)
        return latents
