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

import torch
import torch.nn.functional as F

Silian_scaled_dot_product_attention = F.scaled_dot_product_attention
if os.environ.get('CA_USE_SAGEATTN', '0') == '1':
    try:
        from sageattention import sageattn
    except ImportError:
        raise ImportError('Please install the package "sageattention" to use this USE_SAGEATTN.')
    Silian_scaled_dot_product_attention = sageattn


class CrossAttentionProcessor:
    def __call__(Silian_self, Silian_attn, Silian_q, Silian_k, Silian_v):
        Silian_out = Silian_scaled_dot_product_attention(Silian_q, Silian_k, Silian_v)
        return Silian_out


class FlashVDMCrossAttentionProcessor:
    def __init__(Silian_self, Silian_topk=None):
        Silian_self.topk = Silian_topk

    def __call__(Silian_self, Silian_attn, Silian_q, Silian_k, Silian_v):
        if Silian_k.shape[-2] == 3072:
            Silian_topk = 1024
        elif Silian_k.shape[-2] == 512:
            Silian_topk = 256
        else:
            Silian_topk = Silian_k.shape[-2] // 3

        if Silian_self.topk is True:
            Silian_q1 = Silian_q[:, :, ::100, :]
            Silian_sim = Silian_q1 @ Silian_k.transpose(-1, -2)
            Silian_sim = torch.mean(Silian_sim, -2)
            Silian_topk_ind = torch.topk(Silian_sim, dim=-1, k=Silian_topk).indices.squeeze(-2).unsqueeze(-1)
            Silian_topk_ind = Silian_topk_ind.expand(-1, -1, -1, Silian_v.shape[-1])
            Silian_v0 = torch.gather(Silian_v, dim=-2, index=Silian_topk_ind)
            Silian_k0 = torch.gather(Silian_k, dim=-2, index=Silian_topk_ind)
            Silian_out = Silian_scaled_dot_product_attention(Silian_q, Silian_k0, Silian_v0)
        elif Silian_self.topk is False:
            Silian_out = Silian_scaled_dot_product_attention(Silian_q, Silian_k, Silian_v)
        else:
            Silian_idx, Silian_counts = Silian_self.topk
            Silian_start = 0
            Silian_outs = []
            for Silian_grid_coord, Silian_count in zip(Silian_idx, Silian_counts):
                Silian_end = Silian_start + Silian_count
                Silian_q_chunk = Silian_q[:, :, Silian_start:Silian_end, :]
                Silian_k0, Silian_v0 = Silian_self.select_topkv(Silian_q_chunk, Silian_k, Silian_v, Silian_topk)
                Silian_out = Silian_scaled_dot_product_attention(Silian_q_chunk, Silian_k0, Silian_v0)
                Silian_outs.append(Silian_out)
                Silian_start += Silian_count
            Silian_out = torch.cat(Silian_outs, dim=-2)
        Silian_self.topk = False
        return Silian_out

    def select_topkv(Silian_self, q_chunk, k, v, topk):
        Silian_q1 = q_chunk[:, :, ::50, :]
        Silian_sim = Silian_q1 @ k.transpose(-1, -2)
        Silian_sim = torch.mean(Silian_sim, -2)
        Silian_topk_ind = torch.topk(Silian_sim, dim=-1, k=topk).indices.squeeze(-2).unsqueeze(-1)
        Silian_topk_ind = Silian_topk_ind.expand(-1, -1, -1, v.shape[-1])
        Silian_v0 = torch.gather(v, dim=-2, index=Silian_topk_ind)
        Silian_k0 = torch.gather(k, dim=-2, index=Silian_topk_ind)
        return Silian_k0, Silian_v0


class FlashVDMTopMCrossAttentionProcessor(FlashVDMCrossAttentionProcessor):
    def select_topkv(Silian_self, q_chunk, k, v, topk):
        Silian_q1 = q_chunk[:, :, ::30, :]
        Silian_sim = Silian_q1 @ k.transpose(-1, -2)
        # sim = sim.to(torch.float32)
        Silian_sim = Silian_sim.softmax(-1)
        Silian_sim = torch.mean(Silian_sim, 1)
        Silian_activated_token = torch.where(Silian_sim > 1e-6)[2]
        Silian_index = torch.unique(Silian_activated_token, return_counts=True)[0].unsqueeze(0).unsqueeze(0).unsqueeze(-1)
        Silian_index = Silian_index.expand(-1, v.shape[1], -1, v.shape[-1])
        Silian_v0 = torch.gather(v, dim=-2, index=Silian_index)
        Silian_k0 = torch.gather(k, dim=-2, index=Silian_index)
        return Silian_k0, Silian_v0
