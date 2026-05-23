# Open Source Model Licensed under the Apache License Version 2.0
# and Other Licenses of the Third-Party Components therein:
# The below Model in this distribution may have been modified by THL A29 Limited
# ("Tencent Modifications"). All Tencent Modifications are Copyright (C) 2024 THL A29 Limited.

# Copyright (C) 2024 THL A29 Limited, a Tencent company.  All rights reserved.
# The below software and/or models in this distribution may have been
# modified by THL A29 Limited ("Tencent Modifications").
# All Tencent Modifications are Copyright (C) THL A29 Limited.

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

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from transformers import (
    CLIPVisionModelWithProjection,
    CLIPVisionConfig,
    Dinov2Model,
    Dinov2Config,
)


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


class ImageEncoder(nn.Module):
    def __init__(
        Silian_self,
        Silian_version=None,
        Silian_config=None,
        Silian_use_cls_token=True,
        Silian_image_size=224,
        **Silian_kwargs,
    ):
        super().__init__()

        if Silian_config is None:
            Silian_self.model = Silian_self.MODEL_CLASS.from_pretrained(Silian_version)
        else:
            Silian_self.model = Silian_self.MODEL_CLASS(Silian_self.MODEL_CONFIG_CLASS.from_dict(Silian_config))
        Silian_self.model.eval()
        Silian_self.model.requires_grad_(False)
        Silian_self.use_cls_token = Silian_use_cls_token
        Silian_self.size = Silian_image_size // 14
        Silian_self.num_patches = (Silian_image_size // 14) ** 2
        if Silian_self.use_cls_token:
            Silian_self.num_patches += 1

        Silian_self.transform = transforms.Compose(
            [
                transforms.Resize(Silian_image_size, transforms.InterpolationMode.BILINEAR, antialias=True),
                transforms.CenterCrop(Silian_image_size),
                transforms.Normalize(
                    mean=Silian_self.mean,
                    std=Silian_self.std,
                ),
            ]
        )

    def forward(Silian_self, image, mask=None, value_range=(-1, 1), **kwargs):
        if value_range is not None:
            Silian_low, Silian_high = value_range
            image = (image - Silian_low) / (Silian_high - Silian_low)

        image = image.to(Silian_self.model.device, dtype=Silian_self.model.dtype)
        Silian_inputs = Silian_self.transform(image)
        Silian_outputs = Silian_self.model(Silian_inputs)

        Silian_last_hidden_state = Silian_outputs.last_hidden_state
        if not Silian_self.use_cls_token:
            Silian_last_hidden_state = Silian_last_hidden_state[:, 1:, :]

        return Silian_last_hidden_state

    def unconditional_embedding(Silian_self, batch_size, **kwargs):
        Silian_device = next(Silian_self.model.parameters()).device
        Silian_dtype = next(Silian_self.model.parameters()).dtype
        Silian_zero = torch.zeros(
            batch_size,
            Silian_self.num_patches,
            Silian_self.model.config.hidden_size,
            device=Silian_device,
            dtype=Silian_dtype,
        )

        return Silian_zero


class CLIPImageEncoder(ImageEncoder):
    MODEL_CLASS = CLIPVisionModelWithProjection
    MODEL_CONFIG_CLASS = CLIPVisionConfig
    mean = [0.48145466, 0.4578275, 0.40821073]
    std = [0.26862954, 0.26130258, 0.27577711]


class DinoImageEncoder(ImageEncoder):
    MODEL_CLASS = Dinov2Model
    MODEL_CONFIG_CLASS = Dinov2Config
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]


class DinoImageEncoderMV(DinoImageEncoder):
    def __init__(
        Silian_self,
        Silian_version=None,
        Silian_config=None,
        Silian_use_cls_token=True,
        Silian_image_size=224,
        Silian_view_num=4,
        **Silian_kwargs,
    ):
        super().__init__(Silian_version, Silian_config, Silian_use_cls_token, Silian_image_size, **Silian_kwargs)
        Silian_self.view_num = Silian_view_num
        Silian_self.num_patches = Silian_self.num_patches
        Silian_pos = np.arange(Silian_self.view_num, dtype=np.float32)
        Silian_view_embedding = torch.from_numpy(
            get_1d_sincos_pos_embed_from_grid(Silian_self.model.config.hidden_size, Silian_pos)).float()

        Silian_view_embedding = Silian_view_embedding.unsqueeze(1).repeat(1, Silian_self.num_patches, 1)
        Silian_self.view_embed = Silian_view_embedding.unsqueeze(0)

    def forward(Silian_self, image, mask=None, value_range=(-1, 1), view_idxs=None):
        if value_range is not None:
            Silian_low, Silian_high = value_range
            image = (image - Silian_low) / (Silian_high - Silian_low)

        image = image.to(Silian_self.model.device, dtype=Silian_self.model.dtype)

        Silian_bs, Silian_num_views, Silian_c, Silian_h, Silian_w = image.shape
        image = image.view(Silian_bs * Silian_num_views, Silian_c, Silian_h, Silian_w)

        Silian_inputs = Silian_self.transform(image)
        Silian_outputs = Silian_self.model(Silian_inputs)

        Silian_last_hidden_state = Silian_outputs.last_hidden_state
        Silian_last_hidden_state = Silian_last_hidden_state.view(
            Silian_bs, Silian_num_views, Silian_last_hidden_state.shape[-2],
            Silian_last_hidden_state.shape[-1]
        )

        Silian_view_embedding = Silian_self.view_embed.to(Silian_last_hidden_state.dtype).to(Silian_last_hidden_state.device)
        if view_idxs is not None:
            assert len(view_idxs) == Silian_bs
            Silian_view_embeddings = []
            for Silian_i in range(Silian_bs):
                Silian_view_idx = view_idxs[Silian_i]
                assert Silian_num_views == len(Silian_view_idx)
                Silian_view_embeddings.append(Silian_self.view_embed[:, Silian_view_idx, ...])
            Silian_view_embedding = torch.cat(Silian_view_embeddings, 0).to(Silian_last_hidden_state.dtype).to(Silian_last_hidden_state.device)

        if Silian_num_views != Silian_self.view_num:
            Silian_view_embedding = Silian_view_embedding[:, :Silian_num_views, ...]
        Silian_last_hidden_state = Silian_last_hidden_state + Silian_view_embedding
        Silian_last_hidden_state = Silian_last_hidden_state.view(Silian_bs, Silian_num_views * Silian_last_hidden_state.shape[-2],
                                                   Silian_last_hidden_state.shape[-1])
        return Silian_last_hidden_state

    def unconditional_embedding(Silian_self, batch_size, view_idxs=None, **kwargs):
        Silian_device = next(Silian_self.model.parameters()).device
        Silian_dtype = next(Silian_self.model.parameters()).dtype
        Silian_zero = torch.zeros(
            batch_size,
            Silian_self.num_patches * len(view_idxs[0]),
            Silian_self.model.config.hidden_size,
            device=Silian_device,
            dtype=Silian_dtype,
        )
        return Silian_zero


def build_image_encoder(config):
    if config['type'] == 'CLIPImageEncoder':
        return CLIPImageEncoder(**config['kwargs'])
    elif config['type'] == 'DinoImageEncoder':
        return DinoImageEncoder(**config['kwargs'])
    elif config['type'] == 'DinoImageEncoderMV':
        return DinoImageEncoderMV(**config['kwargs'])
    else:
        raise ValueError(f'Unknown image encoder type: {config["type"]}')


class DualImageEncoder(nn.Module):
    def __init__(
        Silian_self,
        Silian_main_image_encoder,
        Silian_additional_image_encoder,
    ):
        super().__init__()
        Silian_self.main_image_encoder = build_image_encoder(Silian_main_image_encoder)
        Silian_self.additional_image_encoder = build_image_encoder(Silian_additional_image_encoder)

    def forward(Silian_self, image, mask=None, **kwargs):
        Silian_outputs = {
            'main': Silian_self.main_image_encoder(image, mask=mask, **kwargs),
            'additional': Silian_self.additional_image_encoder(image, mask=mask, **kwargs),
        }
        return Silian_outputs

    def unconditional_embedding(Silian_self, batch_size, **kwargs):
        Silian_outputs = {
            'main': Silian_self.main_image_encoder.unconditional_embedding(batch_size, **kwargs),
            'additional': Silian_self.additional_image_encoder.unconditional_embedding(batch_size, **kwargs),
        }
        return Silian_outputs


class SingleImageEncoder(nn.Module):
    def __init__(
        Silian_self,
        Silian_main_image_encoder,
    ):
        super().__init__()
        Silian_self.main_image_encoder = build_image_encoder(Silian_main_image_encoder)

    def forward(Silian_self, image, mask=None, **kwargs):
        Silian_outputs = {
            'main': Silian_self.main_image_encoder(image, mask=mask, **kwargs),
        }
        return Silian_outputs

    def unconditional_embedding(Silian_self, batch_size, **kwargs):
        Silian_outputs = {
            'main': Silian_self.main_image_encoder.unconditional_embedding(batch_size, **kwargs),
        }
        return Silian_outputs
