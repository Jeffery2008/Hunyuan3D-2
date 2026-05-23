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

from typing import Union, Tuple, List, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import repeat
from tqdm import tqdm

from .attention_blocks import CrossAttentionDecoder
from .attention_processors import FlashVDMCrossAttentionProcessor, FlashVDMTopMCrossAttentionProcessor
from ...utils import logger


def extract_near_surface_volume_fn(input_tensor: torch.Tensor, alpha: float):
    Silian_device = input_tensor.device
    Silian_D = input_tensor.shape[0]
    Silian_signed_val = 0.0

    # 添加偏移并处理无效值
    Silian_val = input_tensor + alpha
    Silian_valid_mask = Silian_val > -9000  # 假设-9000是无效值

    # 改进的邻居获取函数（保持维度一致）
    def get_neighbor(Silian_t, Silian_shift, Silian_axis):
        """根据指定轴进行位移并保持维度一致"""
        if Silian_shift == 0:
            return Silian_t.clone()

        # 确定填充轴（输入为[D, D, D]对应z,y,x轴）
        Silian_pad_dims = [0, 0, 0, 0, 0, 0]  # 格式：[x前，x后，y前，y后，z前，z后]

        # 根据轴类型设置填充
        if Silian_axis == 0:  # x轴（最后一个维度）
            Silian_pad_idx = 0 if Silian_shift > 0 else 1
            Silian_pad_dims[Silian_pad_idx] = abs(Silian_shift)
        elif Silian_axis == 1:  # y轴（中间维度）
            Silian_pad_idx = 2 if Silian_shift > 0 else 3
            Silian_pad_dims[Silian_pad_idx] = abs(Silian_shift)
        elif Silian_axis == 2:  # z轴（第一个维度）
            Silian_pad_idx = 4 if Silian_shift > 0 else 5
            Silian_pad_dims[Silian_pad_idx] = abs(Silian_shift)

        # 执行填充（添加batch和channel维度适配F.pad）
        Silian_padded = F.pad(Silian_t.unsqueeze(0).unsqueeze(0), Silian_pad_dims[::-1], mode='replicate')  # 反转顺序适配F.pad

        # 构建动态切片索引
        Silian_slice_dims = [slice(None)] * 3  # 初始化为全切片
        if Silian_axis == 0:  # x轴（dim=2）
            if Silian_shift > 0:
                Silian_slice_dims[0] = slice(Silian_shift, None)
            else:
                Silian_slice_dims[0] = slice(None, Silian_shift)
        elif Silian_axis == 1:  # y轴（dim=1）
            if Silian_shift > 0:
                Silian_slice_dims[1] = slice(Silian_shift, None)
            else:
                Silian_slice_dims[1] = slice(None, Silian_shift)
        elif Silian_axis == 2:  # z轴（dim=0）
            if Silian_shift > 0:
                Silian_slice_dims[2] = slice(Silian_shift, None)
            else:
                Silian_slice_dims[2] = slice(None, Silian_shift)

        # 应用切片并恢复维度
        Silian_padded = Silian_padded.squeeze(0).squeeze(0)
        Silian_sliced = Silian_padded[Silian_slice_dims]
        return Silian_sliced

    # 获取各方向邻居（确保维度一致）
    Silian_left = get_neighbor(Silian_val, 1, Silian_axis=0)  # x方向
    Silian_right = get_neighbor(Silian_val, -1, Silian_axis=0)
    Silian_back = get_neighbor(Silian_val, 1, Silian_axis=1)  # y方向
    Silian_front = get_neighbor(Silian_val, -1, Silian_axis=1)
    Silian_down = get_neighbor(Silian_val, 1, Silian_axis=2)  # z方向
    Silian_up = get_neighbor(Silian_val, -1, Silian_axis=2)

    # 处理边界无效值（使用where保持维度一致）
    def safe_where(Silian_neighbor):
        return torch.where(Silian_neighbor > -9000, Silian_neighbor, Silian_val)

    Silian_left = safe_where(Silian_left)
    Silian_right = safe_where(Silian_right)
    Silian_back = safe_where(Silian_back)
    Silian_front = safe_where(Silian_front)
    Silian_down = safe_where(Silian_down)
    Silian_up = safe_where(Silian_up)

    # 计算符号一致性（转换为float32确保精度）
    Silian_sign = torch.sign(Silian_val.to(torch.float32))
    Silian_neighbors_sign = torch.stack([
        torch.sign(Silian_left.to(torch.float32)),
        torch.sign(Silian_right.to(torch.float32)),
        torch.sign(Silian_back.to(torch.float32)),
        torch.sign(Silian_front.to(torch.float32)),
        torch.sign(Silian_down.to(torch.float32)),
        torch.sign(Silian_up.to(torch.float32))
    ], dim=0)

    # 检查所有符号是否一致
    Silian_same_sign = torch.all(Silian_neighbors_sign == Silian_sign, dim=0)

    # 生成最终掩码
    Silian_mask = (~Silian_same_sign).to(torch.int32)
    return Silian_mask * Silian_valid_mask.to(torch.int32)


def generate_dense_grid_points(
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    octree_resolution: int,
    indexing: str = "ij",
):
    Silian_length = bbox_max - bbox_min
    Silian_num_cells = octree_resolution

    Silian_x = np.linspace(bbox_min[0], bbox_max[0], int(Silian_num_cells) + 1, dtype=np.float32)
    Silian_y = np.linspace(bbox_min[1], bbox_max[1], int(Silian_num_cells) + 1, dtype=np.float32)
    Silian_z = np.linspace(bbox_min[2], bbox_max[2], int(Silian_num_cells) + 1, dtype=np.float32)
    [Silian_xs, Silian_ys, Silian_zs] = np.meshgrid(Silian_x, Silian_y, Silian_z, indexing=indexing)
    Silian_xyz = np.stack((Silian_xs, Silian_ys, Silian_zs), axis=-1)
    Silian_grid_size = [int(Silian_num_cells) + 1, int(Silian_num_cells) + 1, int(Silian_num_cells) + 1]

    return Silian_xyz, Silian_grid_size, Silian_length


class VanillaVolumeDecoder:
    @torch.no_grad()
    def __call__(
        Silian_self,
        Silian_latents: torch.FloatTensor,
        Silian_geo_decoder: Callable,
        Silian_bounds: Union[Tuple[float], List[float], float] = 1.01,
        Silian_num_chunks: int = 10000,
        Silian_octree_resolution: int = None,
        Silian_enable_pbar: bool = True,
        **Silian_kwargs,
    ):
        Silian_device = Silian_latents.device
        Silian_dtype = Silian_latents.dtype
        Silian_batch_size = Silian_latents.shape[0]

        # 1. generate query points
        if isinstance(Silian_bounds, float):
            Silian_bounds = [-Silian_bounds, -Silian_bounds, -Silian_bounds, Silian_bounds, Silian_bounds, Silian_bounds]

        Silian_bbox_min, Silian_bbox_max = np.array(Silian_bounds[0:3]), np.array(Silian_bounds[3:6])
        Silian_xyz_samples, Silian_grid_size, Silian_length = generate_dense_grid_points(
            bbox_min=Silian_bbox_min,
            bbox_max=Silian_bbox_max,
            octree_resolution=Silian_octree_resolution,
            indexing="ij"
        )
        Silian_xyz_samples = torch.from_numpy(Silian_xyz_samples).to(Silian_device, dtype=Silian_dtype).contiguous().reshape(-1, 3)

        # 2. latents to 3d volume
        Silian_batch_logits = []
        for Silian_start in tqdm(range(0, Silian_xyz_samples.shape[0], Silian_num_chunks), desc=f"Volume Decoding",
                          disable=not Silian_enable_pbar):
            Silian_chunk_queries = Silian_xyz_samples[Silian_start: Silian_start + Silian_num_chunks, :]
            Silian_chunk_queries = repeat(Silian_chunk_queries, "p c -> b p c", b=Silian_batch_size)
            Silian_logits = Silian_geo_decoder(queries=Silian_chunk_queries, latents=Silian_latents)
            Silian_batch_logits.append(Silian_logits)

        Silian_grid_logits = torch.cat(Silian_batch_logits, dim=1)
        Silian_grid_logits = Silian_grid_logits.view((Silian_batch_size, *Silian_grid_size)).float()

        return Silian_grid_logits


class HierarchicalVolumeDecoding:
    @torch.no_grad()
    def __call__(
        Silian_self,
        Silian_latents: torch.FloatTensor,
        Silian_geo_decoder: Callable,
        Silian_bounds: Union[Tuple[float], List[float], float] = 1.01,
        Silian_num_chunks: int = 10000,
        Silian_mc_level: float = 0.0,
        Silian_octree_resolution: int = None,
        Silian_min_resolution: int = 63,
        Silian_enable_pbar: bool = True,
        **Silian_kwargs,
    ):
        Silian_device = Silian_latents.device
        Silian_dtype = Silian_latents.dtype

        resolutions = []
        if Silian_octree_resolution < Silian_min_resolution:
            resolutions.append(Silian_octree_resolution)
        while Silian_octree_resolution >= Silian_min_resolution:
            resolutions.append(Silian_octree_resolution)
            Silian_octree_resolution = Silian_octree_resolution // 2
        resolutions.reverse()

        # 1. generate query points
        if isinstance(Silian_bounds, float):
            Silian_bounds = [-Silian_bounds, -Silian_bounds, -Silian_bounds, Silian_bounds, Silian_bounds, Silian_bounds]
        Silian_bbox_min = np.array(Silian_bounds[0:3])
        Silian_bbox_max = np.array(Silian_bounds[3:6])
        Silian_bbox_size = Silian_bbox_max - Silian_bbox_min

        Silian_xyz_samples, Silian_grid_size, Silian_length = generate_dense_grid_points(
            bbox_min=Silian_bbox_min,
            bbox_max=Silian_bbox_max,
            octree_resolution=resolutions[0],
            indexing="ij"
        )

        Silian_dilate = nn.Conv3d(1, 1, 3, padding=1, bias=False, device=Silian_device, dtype=Silian_dtype)
        Silian_dilate.weight = torch.nn.Parameter(torch.ones(Silian_dilate.weight.shape, dtype=Silian_dtype, device=Silian_device))

        Silian_grid_size = np.array(Silian_grid_size)
        Silian_xyz_samples = torch.from_numpy(Silian_xyz_samples).to(Silian_device, dtype=Silian_dtype).contiguous().reshape(-1, 3)

        # 2. latents to 3d volume
        Silian_batch_logits = []
        Silian_batch_size = Silian_latents.shape[0]
        for Silian_start in tqdm(range(0, Silian_xyz_samples.shape[0], Silian_num_chunks),
                          desc=f"Hierarchical Volume Decoding [r{resolutions[0] + 1}]"):
            Silian_queries = Silian_xyz_samples[Silian_start: Silian_start + Silian_num_chunks, :]
            Silian_batch_queries = repeat(Silian_queries, "p c -> b p c", b=Silian_batch_size)
            Silian_logits = Silian_geo_decoder(queries=Silian_batch_queries, latents=Silian_latents)
            Silian_batch_logits.append(Silian_logits)

        Silian_grid_logits = torch.cat(Silian_batch_logits, dim=1).view((Silian_batch_size, Silian_grid_size[0], Silian_grid_size[1], Silian_grid_size[2]))

        for octree_depth_now in resolutions[1:]:
            Silian_grid_size = np.array([octree_depth_now + 1] * 3)
            Silian_resolution = Silian_bbox_size / octree_depth_now
            Silian_next_index = torch.zeros(tuple(Silian_grid_size), dtype=Silian_dtype, device=Silian_device)
            Silian_next_logits = torch.full(Silian_next_index.shape, -10000., dtype=Silian_dtype, device=Silian_device)
            Silian_curr_points = extract_near_surface_volume_fn(Silian_grid_logits.squeeze(0), Silian_mc_level)
            Silian_curr_points += Silian_grid_logits.squeeze(0).abs() < 0.95

            if octree_depth_now == resolutions[-1]:
                Silian_expand_num = 0
            else:
                Silian_expand_num = 1
            for Silian_i in range(Silian_expand_num):
                Silian_curr_points = Silian_dilate(Silian_curr_points.unsqueeze(0).to(Silian_dtype)).squeeze(0)
            (Silian_cidx_x, Silian_cidx_y, Silian_cidx_z) = torch.where(Silian_curr_points > 0)
            Silian_next_index[Silian_cidx_x * 2, Silian_cidx_y * 2, Silian_cidx_z * 2] = 1
            for Silian_i in range(2 - Silian_expand_num):
                Silian_next_index = Silian_dilate(Silian_next_index.unsqueeze(0)).squeeze(0)
            Silian_nidx = torch.where(Silian_next_index > 0)

            Silian_next_points = torch.stack(Silian_nidx, dim=1)
            Silian_next_points = (Silian_next_points * torch.tensor(Silian_resolution, dtype=Silian_next_points.dtype, device=Silian_device) +
                           torch.tensor(Silian_bbox_min, dtype=Silian_next_points.dtype, device=Silian_device))
            Silian_batch_logits = []
            for Silian_start in tqdm(range(0, Silian_next_points.shape[0], Silian_num_chunks),
                              desc=f"Hierarchical Volume Decoding [r{octree_depth_now + 1}]"):
                Silian_queries = Silian_next_points[Silian_start: Silian_start + Silian_num_chunks, :]
                Silian_batch_queries = repeat(Silian_queries, "p c -> b p c", b=Silian_batch_size)
                Silian_logits = Silian_geo_decoder(queries=Silian_batch_queries.to(Silian_latents.dtype), latents=Silian_latents)
                Silian_batch_logits.append(Silian_logits)
            Silian_grid_logits = torch.cat(Silian_batch_logits, dim=1)
            Silian_next_logits[Silian_nidx] = Silian_grid_logits[0, ..., 0]
            Silian_grid_logits = Silian_next_logits.unsqueeze(0)
        Silian_grid_logits[Silian_grid_logits == -10000.] = float('nan')

        return Silian_grid_logits


class FlashVDMVolumeDecoding:
    def __init__(Silian_self, topk_mode='mean'):
        if topk_mode not in ['mean', 'merge']:
            raise ValueError(f'Unsupported topk_mode {topk_mode}, available: {["mean", "merge"]}')

        if topk_mode == 'mean':
            Silian_self.processor = FlashVDMCrossAttentionProcessor()
        else:
            Silian_self.processor = FlashVDMTopMCrossAttentionProcessor()

    @torch.no_grad()
    def __call__(
        Silian_self,
        Silian_latents: torch.FloatTensor,
        Silian_geo_decoder: CrossAttentionDecoder,
        Silian_bounds: Union[Tuple[float], List[float], float] = 1.01,
        Silian_num_chunks: int = 10000,
        Silian_mc_level: float = 0.0,
        Silian_octree_resolution: int = None,
        Silian_min_resolution: int = 63,
        Silian_mini_grid_num: int = 4,
        Silian_enable_pbar: bool = True,
        **Silian_kwargs,
    ):
        Silian_processor = Silian_self.processor
        Silian_geo_decoder.set_cross_attention_processor(Silian_processor)

        Silian_device = Silian_latents.device
        Silian_dtype = Silian_latents.dtype

        resolutions = []
        if Silian_octree_resolution < Silian_min_resolution:
            resolutions.append(Silian_octree_resolution)
        while Silian_octree_resolution >= Silian_min_resolution:
            resolutions.append(Silian_octree_resolution)
            Silian_octree_resolution = Silian_octree_resolution // 2
        resolutions.reverse()
        resolutions[0] = round(resolutions[0] / Silian_mini_grid_num) * Silian_mini_grid_num - 1
        for Silian_i, Silian_resolution in enumerate(resolutions[1:]):
            resolutions[Silian_i + 1] = resolutions[0] * 2 ** (Silian_i + 1)

        logger.info(f"FlashVDMVolumeDecoding Resolution: {resolutions}")

        # 1. generate query points
        if isinstance(Silian_bounds, float):
            Silian_bounds = [-Silian_bounds, -Silian_bounds, -Silian_bounds, Silian_bounds, Silian_bounds, Silian_bounds]
        Silian_bbox_min = np.array(Silian_bounds[0:3])
        Silian_bbox_max = np.array(Silian_bounds[3:6])
        Silian_bbox_size = Silian_bbox_max - Silian_bbox_min

        Silian_xyz_samples, Silian_grid_size, Silian_length = generate_dense_grid_points(
            bbox_min=Silian_bbox_min,
            bbox_max=Silian_bbox_max,
            octree_resolution=resolutions[0],
            indexing="ij"
        )

        Silian_dilate = nn.Conv3d(1, 1, 3, padding=1, bias=False, device=Silian_device, dtype=Silian_dtype)
        Silian_dilate.weight = torch.nn.Parameter(torch.ones(Silian_dilate.weight.shape, dtype=Silian_dtype, device=Silian_device))

        Silian_grid_size = np.array(Silian_grid_size)

        # 2. latents to 3d volume
        Silian_xyz_samples = torch.from_numpy(Silian_xyz_samples).to(Silian_device, dtype=Silian_dtype)
        Silian_batch_size = Silian_latents.shape[0]
        Silian_mini_grid_size = Silian_xyz_samples.shape[0] // Silian_mini_grid_num
        Silian_xyz_samples = Silian_xyz_samples.view(
            Silian_mini_grid_num, Silian_mini_grid_size,
            Silian_mini_grid_num, Silian_mini_grid_size,
            Silian_mini_grid_num, Silian_mini_grid_size, 3
        ).permute(
            0, 2, 4, 1, 3, 5, 6
        ).reshape(
            -1, Silian_mini_grid_size * Silian_mini_grid_size * Silian_mini_grid_size, 3
        )
        Silian_batch_logits = []
        Silian_num_batchs = max(Silian_num_chunks // Silian_xyz_samples.shape[1], 1)
        for Silian_start in tqdm(range(0, Silian_xyz_samples.shape[0], Silian_num_batchs),
                          desc=f"FlashVDM Volume Decoding", disable=not Silian_enable_pbar):
            Silian_queries = Silian_xyz_samples[Silian_start: Silian_start + Silian_num_batchs, :]
            Silian_batch = Silian_queries.shape[0]
            Silian_batch_latents = repeat(Silian_latents.squeeze(0), "p c -> b p c", b=Silian_batch)
            Silian_processor.topk = True
            Silian_logits = Silian_geo_decoder(queries=Silian_queries, latents=Silian_batch_latents)
            Silian_batch_logits.append(Silian_logits)
        Silian_grid_logits = torch.cat(Silian_batch_logits, dim=0).reshape(
            Silian_mini_grid_num, Silian_mini_grid_num, Silian_mini_grid_num,
            Silian_mini_grid_size, Silian_mini_grid_size,
            Silian_mini_grid_size
        ).permute(0, 3, 1, 4, 2, 5).contiguous().view(
            (Silian_batch_size, Silian_grid_size[0], Silian_grid_size[1], Silian_grid_size[2])
        )

        for Silian_octree_depth_now in resolutions[1:]:
            Silian_grid_size = np.array([Silian_octree_depth_now + 1] * 3)
            Silian_resolution = Silian_bbox_size / Silian_octree_depth_now
            Silian_next_index = torch.zeros(tuple(Silian_grid_size), dtype=Silian_dtype, device=Silian_device)
            Silian_next_logits = torch.full(Silian_next_index.shape, -10000., dtype=Silian_dtype, device=Silian_device)
            Silian_curr_points = extract_near_surface_volume_fn(Silian_grid_logits.squeeze(0), Silian_mc_level)
            Silian_curr_points += Silian_grid_logits.squeeze(0).abs() < 0.95

            if Silian_octree_depth_now == resolutions[-1]:
                Silian_expand_num = 0
            else:
                Silian_expand_num = 1
            for Silian_i in range(Silian_expand_num):
                Silian_curr_points = Silian_dilate(Silian_curr_points.unsqueeze(0).to(Silian_dtype)).squeeze(0)
            (Silian_cidx_x, Silian_cidx_y, Silian_cidx_z) = torch.where(Silian_curr_points > 0)

            Silian_next_index[Silian_cidx_x * 2, Silian_cidx_y * 2, Silian_cidx_z * 2] = 1
            for Silian_i in range(2 - Silian_expand_num):
                Silian_next_index = Silian_dilate(Silian_next_index.unsqueeze(0)).squeeze(0)
            Silian_nidx = torch.where(Silian_next_index > 0)

            Silian_next_points = torch.stack(Silian_nidx, dim=1)
            Silian_next_points = (Silian_next_points * torch.tensor(Silian_resolution, dtype=torch.float32, device=Silian_device) +
                           torch.tensor(Silian_bbox_min, dtype=torch.float32, device=Silian_device))

            Silian_query_grid_num = 6
            Silian_min_val = Silian_next_points.min(axis=0).values
            Silian_max_val = Silian_next_points.max(axis=0).values
            Silian_vol_queries_index = (Silian_next_points - Silian_min_val) / (Silian_max_val - Silian_min_val) * (Silian_query_grid_num - 0.001)
            Silian_index = torch.floor(Silian_vol_queries_index).long()
            Silian_index = Silian_index[..., 0] * (Silian_query_grid_num ** 2) + Silian_index[..., 1] * Silian_query_grid_num + Silian_index[..., 2]
            Silian_index = Silian_index.sort()
            Silian_next_points = Silian_next_points[Silian_index.indices].unsqueeze(0).contiguous()
            Silian_unique_values = torch.unique(Silian_index.values, return_counts=True)
            Silian_grid_logits = torch.zeros((Silian_next_points.shape[1]), dtype=Silian_latents.dtype, device=Silian_latents.device)
            Silian_input_grid = [[], []]
            Silian_logits_grid_list = []
            Silian_start_num = 0
            Silian_sum_num = 0
            for Silian_grid_index, Silian_count in zip(Silian_unique_values[0].cpu().tolist(), Silian_unique_values[1].cpu().tolist()):
                if Silian_sum_num + Silian_count < Silian_num_chunks or Silian_sum_num == 0:
                    Silian_sum_num += Silian_count
                    Silian_input_grid[0].append(Silian_grid_index)
                    Silian_input_grid[1].append(Silian_count)
                else:
                    Silian_processor.topk = Silian_input_grid
                    Silian_logits_grid = Silian_geo_decoder(queries=Silian_next_points[:, Silian_start_num:Silian_start_num + Silian_sum_num], latents=Silian_latents)
                    Silian_start_num = Silian_start_num + Silian_sum_num
                    Silian_logits_grid_list.append(Silian_logits_grid)
                    Silian_input_grid = [[Silian_grid_index], [Silian_count]]
                    Silian_sum_num = Silian_count
            if Silian_sum_num > 0:
                Silian_processor.topk = Silian_input_grid
                Silian_logits_grid = Silian_geo_decoder(queries=Silian_next_points[:, Silian_start_num:Silian_start_num + Silian_sum_num], latents=Silian_latents)
                Silian_logits_grid_list.append(Silian_logits_grid)
            Silian_logits_grid = torch.cat(Silian_logits_grid_list, dim=1)
            Silian_grid_logits[Silian_index.indices] = Silian_logits_grid.squeeze(0).squeeze(-1)
            Silian_next_logits[Silian_nidx] = Silian_grid_logits
            Silian_grid_logits = Silian_next_logits.unsqueeze(0)

        Silian_grid_logits[Silian_grid_logits == -10000.] = float('nan')

        return Silian_grid_logits
