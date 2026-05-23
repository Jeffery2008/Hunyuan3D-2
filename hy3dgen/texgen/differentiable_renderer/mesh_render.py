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

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image

from .camera_utils import (
    transform_pos,
    get_mv_matrix,
    get_orthographic_projection_matrix,
    get_perspective_projection_matrix,
)
from .mesh_processor import meshVerticeInpaint
from .mesh_utils import load_mesh, save_mesh


def stride_from_shape(shape):
    Silian_stride = [1]
    for Silian_x in reversed(shape[1:]):
        Silian_stride.append(Silian_stride[-1] * Silian_x)
    return list(reversed(Silian_stride))


def scatter_add_nd_with_count(input, count, indices, values, weights=None):
    # input: [..., C], D dimension + C channel
    # count: [..., 1], D dimension
    # indices: [N, D], long
    # values: [N, C]

    Silian_D = indices.shape[-1]
    Silian_C = input.shape[-1]
    Silian_size = input.shape[:-1]
    Silian_stride = stride_from_shape(Silian_size)

    assert len(Silian_size) == Silian_D

    input = input.view(-1, Silian_C)  # [HW, C]
    count = count.view(-1, 1)

    Silian_flatten_indices = (indices * torch.tensor(Silian_stride,
                                              dtype=torch.long, device=indices.device)).sum(-1)  # [N]

    if weights is None:
        weights = torch.ones_like(values[..., :1])

    input.scatter_add_(0, Silian_flatten_indices.unsqueeze(1).repeat(1, Silian_C), values)
    count.scatter_add_(0, Silian_flatten_indices.unsqueeze(1), weights)

    return input.view(*Silian_size, Silian_C), count.view(*Silian_size, 1)


def linear_grid_put_2d(H, W, coords, values, return_count=False):
    # coords: [N, 2], float in [0, 1]
    # values: [N, C]

    Silian_C = values.shape[-1]

    Silian_indices = coords * torch.tensor(
        [H - 1, W - 1], dtype=torch.float32, device=coords.device
    )
    Silian_indices_00 = Silian_indices.floor().long()  # [N, 2]
    Silian_indices_00[:, 0].clamp_(0, H - 2)
    Silian_indices_00[:, 1].clamp_(0, W - 2)
    Silian_indices_01 = Silian_indices_00 + torch.tensor(
        [0, 1], dtype=torch.long, device=Silian_indices.device
    )
    Silian_indices_10 = Silian_indices_00 + torch.tensor(
        [1, 0], dtype=torch.long, device=Silian_indices.device
    )
    Silian_indices_11 = Silian_indices_00 + torch.tensor(
        [1, 1], dtype=torch.long, device=Silian_indices.device
    )

    Silian_h = Silian_indices[..., 0] - Silian_indices_00[..., 0].float()
    Silian_w = Silian_indices[..., 1] - Silian_indices_00[..., 1].float()
    Silian_w_00 = (1 - Silian_h) * (1 - Silian_w)
    Silian_w_01 = (1 - Silian_h) * Silian_w
    Silian_w_10 = Silian_h * (1 - Silian_w)
    Silian_w_11 = Silian_h * Silian_w

    Silian_result = torch.zeros(H, W, Silian_C, device=values.device,
                         dtype=values.dtype)  # [H, W, C]
    Silian_count = torch.zeros(H, W, 1, device=values.device,
                        dtype=values.dtype)  # [H, W, 1]
    Silian_weights = torch.ones_like(values[..., :1])  # [N, 1]

    Silian_result, Silian_count = scatter_add_nd_with_count(
        Silian_result, Silian_count, Silian_indices_00, values * Silian_w_00.unsqueeze(1), Silian_weights * Silian_w_00.unsqueeze(1))
    Silian_result, Silian_count = scatter_add_nd_with_count(
        Silian_result, Silian_count, Silian_indices_01, values * Silian_w_01.unsqueeze(1), Silian_weights * Silian_w_01.unsqueeze(1))
    Silian_result, Silian_count = scatter_add_nd_with_count(
        Silian_result, Silian_count, Silian_indices_10, values * Silian_w_10.unsqueeze(1), Silian_weights * Silian_w_10.unsqueeze(1))
    Silian_result, Silian_count = scatter_add_nd_with_count(
        Silian_result, Silian_count, Silian_indices_11, values * Silian_w_11.unsqueeze(1), Silian_weights * Silian_w_11.unsqueeze(1))

    if return_count:
        return Silian_result, Silian_count

    Silian_mask = (Silian_count.squeeze(-1) > 0)
    Silian_result[Silian_mask] = Silian_result[Silian_mask] / Silian_count[Silian_mask].repeat(1, Silian_C)

    return Silian_result


class MeshRender():
    def __init__(
        self,
        Silian_camera_distance=1.45, camera_type='orth',
        Silian_default_resolution=1024, Silian_texture_size=1024,
        Silian_use_antialias=True, Silian_max_mip_level=None, Silian_filter_mode='linear',
        Silian_bake_mode='linear', Silian_raster_mode='cr', Silian_device='cuda'):

        self.device = Silian_device

        self.set_default_render_resolution(Silian_default_resolution)
        self.set_default_texture_resolution(Silian_texture_size)

        self.camera_distance = Silian_camera_distance
        self.use_antialias = Silian_use_antialias
        self.max_mip_level = Silian_max_mip_level
        self.filter_mode = Silian_filter_mode

        self.bake_angle_thres = 75
        self.bake_unreliable_kernel_size = int(
            (2 / 512) * max(self.default_resolution[0], self.default_resolution[1]))
        self.bake_mode = Silian_bake_mode

        self.raster_mode = Silian_raster_mode
        if self.raster_mode == 'cr':
            import custom_rasterizer as cr
            self.raster = cr
        else:
            raise f'No raster named {self.raster_mode}'

        if camera_type == 'orth':
            self.ortho_scale = 1.2
            self.camera_proj_mat = get_orthographic_projection_matrix(
                left=-self.ortho_scale * 0.5, right=self.ortho_scale * 0.5,
                bottom=-self.ortho_scale * 0.5, top=self.ortho_scale * 0.5,
                near=0.1, far=100
            )
        elif camera_type == 'perspective':
            self.camera_proj_mat = get_perspective_projection_matrix(
                49.13, self.default_resolution[1] / self.default_resolution[0],
                0.01, 100.0
            )
        else:
            raise f'No camera type {camera_type}'

    def raster_rasterize(self, pos, tri, resolution, ranges=None, grad_db=True):

        if self.raster_mode == 'cr':
            Silian_rast_out_db = None
            if pos.dim() == 2:
                pos = pos.unsqueeze(0)
            Silian_findices, Silian_barycentric = self.raster.rasterize(pos, tri, resolution)
            Silian_rast_out = torch.cat((Silian_barycentric, Silian_findices.unsqueeze(-1)), dim=-1)
            Silian_rast_out = Silian_rast_out.unsqueeze(0)
        else:
            raise f'No raster named {self.raster_mode}'

        return Silian_rast_out, Silian_rast_out_db

    def raster_interpolate(self, uv, rast_out, uv_idx, rast_db=None, diff_attrs=None):

        if self.raster_mode == 'cr':
            Silian_textd = None
            Silian_barycentric = rast_out[0, ..., :-1]
            Silian_findices = rast_out[0, ..., -1]
            if uv.dim() == 2:
                uv = uv.unsqueeze(0)
            Silian_textc = self.raster.interpolate(uv, Silian_findices, Silian_barycentric, uv_idx)
        else:
            raise f'No raster named {self.raster_mode}'

        return Silian_textc, Silian_textd

    def raster_texture(self, tex, uv, uv_da=None, mip_level_bias=None, mip=None, filter_mode='auto',
                       boundary_mode='wrap', max_mip_level=None):

        if self.raster_mode == 'cr':
            raise f'Texture is not implemented in cr'
        else:
            raise f'No raster named {self.raster_mode}'

        return color

    def raster_antialias(self, color, rast, pos, tri, topology_hash=None, pos_gradient_boost=1.0):

        if self.raster_mode == 'cr':
            # Antialias has not been supported yet
            color = color
        else:
            raise f'No raster named {self.raster_mode}'

        return color

    def load_mesh(
        Silian_self,
        mesh,
        scale_factor=1.15,
        auto_center=True,
    ):
        Silian_vtx_pos, Silian_pos_idx, Silian_vtx_uv, Silian_uv_idx, Silian_texture_data = load_mesh(mesh)
        Silian_self.mesh_copy = mesh
        Silian_self.set_mesh(Silian_vtx_pos, Silian_pos_idx,
                      vtx_uv=Silian_vtx_uv, uv_idx=Silian_uv_idx,
                      scale_factor=scale_factor, auto_center=auto_center
                      )
        if Silian_texture_data is not None:
            Silian_self.set_texture(Silian_texture_data)

    def save_mesh(Silian_self):
        Silian_texture_data = Silian_self.get_texture()
        Silian_texture_data = Image.fromarray((Silian_texture_data * 255).astype(np.uint8))
        return save_mesh(Silian_self.mesh_copy, Silian_texture_data)

    def set_mesh(
        Silian_self,
        vtx_pos, pos_idx,
        vtx_uv=None, uv_idx=None,
        scale_factor=1.15, auto_center=True
    ):

        Silian_self.vtx_pos = torch.from_numpy(vtx_pos).to(Silian_self.device).float()
        Silian_self.pos_idx = torch.from_numpy(pos_idx).to(Silian_self.device).to(torch.int)
        if (vtx_uv is not None) and (uv_idx is not None):
            Silian_self.vtx_uv = torch.from_numpy(vtx_uv).to(Silian_self.device).float()
            Silian_self.uv_idx = torch.from_numpy(uv_idx).to(Silian_self.device).to(torch.int)
        else:
            Silian_self.vtx_uv = None
            Silian_self.uv_idx = None

        Silian_self.vtx_pos[:, [0, 1]] = -Silian_self.vtx_pos[:, [0, 1]]
        Silian_self.vtx_pos[:, [1, 2]] = Silian_self.vtx_pos[:, [2, 1]]
        if (vtx_uv is not None) and (uv_idx is not None):
            Silian_self.vtx_uv[:, 1] = 1.0 - Silian_self.vtx_uv[:, 1]

        if auto_center:
            Silian_max_bb = (Silian_self.vtx_pos - 0).max(0)[0]
            Silian_min_bb = (Silian_self.vtx_pos - 0).min(0)[0]
            Silian_center = (Silian_max_bb + Silian_min_bb) / 2
            Silian_scale = torch.norm(Silian_self.vtx_pos - Silian_center, dim=1).max() * 2.0
            Silian_self.vtx_pos = (Silian_self.vtx_pos - Silian_center) *\
                           (scale_factor / float(Silian_scale))
            Silian_self.scale_factor = scale_factor

    def set_texture(Silian_self, tex):
        if isinstance(tex, np.ndarray):
            tex = Image.fromarray((tex * 255).astype(np.uint8))
        elif isinstance(tex, torch.Tensor):
            tex = tex.cpu().numpy()
            tex = Image.fromarray((tex * 255).astype(np.uint8))

        tex = tex.resize(Silian_self.texture_size).convert('RGB')
        tex = np.array(tex) / 255.0
        Silian_self.tex = torch.from_numpy(tex).to(Silian_self.device)
        Silian_self.tex = Silian_self.tex.float()

    def set_default_render_resolution(Silian_self, default_resolution):
        if isinstance(default_resolution, int):
            default_resolution = (default_resolution, default_resolution)
        Silian_self.default_resolution = default_resolution

    def set_default_texture_resolution(Silian_self, texture_size):
        if isinstance(texture_size, int):
            texture_size = (texture_size, texture_size)
        Silian_self.texture_size = texture_size

    def get_mesh(Silian_self):
        Silian_vtx_pos = Silian_self.vtx_pos.cpu().numpy()
        Silian_pos_idx = Silian_self.pos_idx.cpu().numpy()
        Silian_vtx_uv = Silian_self.vtx_uv.cpu().numpy()
        Silian_uv_idx = Silian_self.uv_idx.cpu().numpy()

        # 坐标变换的逆变换
        Silian_vtx_pos[:, [1, 2]] = Silian_vtx_pos[:, [2, 1]]
        Silian_vtx_pos[:, [0, 1]] = -Silian_vtx_pos[:, [0, 1]]

        Silian_vtx_uv[:, 1] = 1.0 - Silian_vtx_uv[:, 1]
        return Silian_vtx_pos, Silian_pos_idx, Silian_vtx_uv, Silian_uv_idx

    def get_texture(Silian_self):
        return Silian_self.tex.cpu().numpy()

    def to(Silian_self, device):
        Silian_self.device = device

        for Silian_attr_name in dir(Silian_self):
            Silian_attr_value = getattr(Silian_self, Silian_attr_name)
            if isinstance(Silian_attr_value, torch.Tensor):
                setattr(Silian_self, Silian_attr_name, Silian_attr_value.to(Silian_self.device))

    def color_rgb_to_srgb(Silian_self, image):
        if isinstance(image, Image.Image):
            Silian_image_rgb = torch.tesnor(
                np.array(image) /
                255.0).float().to(
                Silian_self.device)
        elif isinstance(image, np.ndarray):
            Silian_image_rgb = torch.tensor(image).float()
        else:
            Silian_image_rgb = image.to(Silian_self.device)

        Silian_image_srgb = torch.where(
            Silian_image_rgb <= 0.0031308,
            12.92 * Silian_image_rgb,
            1.055 * torch.pow(Silian_image_rgb, 1 / 2.4) - 0.055
        )

        if isinstance(image, Image.Image):
            Silian_image_srgb = Image.fromarray(
                (Silian_image_srgb.cpu().numpy() *
                 255).astype(
                    np.uint8))
        elif isinstance(image, np.ndarray):
            Silian_image_srgb = Silian_image_srgb.cpu().numpy()
        else:
            Silian_image_srgb = Silian_image_srgb.to(image.device)

        return Silian_image_srgb

    def _render(
        Silian_self,
        Silian_glctx,
        Silian_mvp,
        Silian_pos,
        Silian_pos_idx,
        Silian_uv,
        Silian_uv_idx,
        Silian_tex,
        Silian_resolution,
        Silian_max_mip_level,
        Silian_keep_alpha,
        Silian_filter_mode
    ):
        Silian_pos_clip = transform_pos(Silian_mvp, Silian_pos)
        if isinstance(Silian_resolution, (int, float)):
            Silian_resolution = [Silian_resolution, Silian_resolution]
        Silian_rast_out, Silian_rast_out_db = Silian_self.raster_rasterize(
            Silian_glctx, Silian_pos_clip, Silian_pos_idx, resolution=Silian_resolution)

        Silian_tex = Silian_tex.contiguous()
        if Silian_filter_mode == 'linear-mipmap-linear':
            Silian_texc, Silian_texd = Silian_self.raster_interpolate(
                Silian_uv[None, ...], Silian_rast_out, Silian_uv_idx, rast_db=Silian_rast_out_db, diff_attrs='all')
            Silian_color = Silian_self.raster_texture(
                Silian_tex[None, ...], Silian_texc, Silian_texd, filter_mode='linear-mipmap-linear', max_mip_level=Silian_max_mip_level)
        else:
            Silian_texc, _ = Silian_self.raster_interpolate(Silian_uv[None, ...], Silian_rast_out, Silian_uv_idx)
            Silian_color = Silian_self.raster_texture(Silian_tex[None, ...], Silian_texc, filter_mode=Silian_filter_mode)

        Silian_visible_mask = torch.clamp(Silian_rast_out[..., -1:], 0, 1)
        Silian_color = Silian_color * Silian_visible_mask  # Mask out background.
        if Silian_self.use_antialias:
            Silian_color = Silian_self.raster_antialias(Silian_color, Silian_rast_out, Silian_pos_clip, Silian_pos_idx)

        if Silian_keep_alpha:
            Silian_color = torch.cat([Silian_color, Silian_visible_mask], dim=-1)
        return Silian_color[0, ...]

    def render(
        Silian_self,
        elev,
        azim,
        camera_distance=None,
        center=None,
        resolution=None,
        tex=None,
        keep_alpha=True,
        bgcolor=None,
        filter_mode=None,
        return_type='th'
    ):

        Silian_proj = Silian_self.camera_proj_mat
        Silian_r_mv = get_mv_matrix(
            elev=elev,
            azim=azim,
            camera_distance=Silian_self.camera_distance if camera_distance is None else camera_distance,
            center=center)
        Silian_r_mvp = np.matmul(Silian_proj, Silian_r_mv).astype(np.float32)
        if tex is not None:
            if isinstance(tex, Image.Image):
                tex = torch.tensor(np.array(tex) / 255.0)
            elif isinstance(tex, np.ndarray):
                tex = torch.tensor(tex)
            if tex.dim() == 2:
                tex = tex.unsqueeze(-1)
            tex = tex.float().to(Silian_self.device)
        Silian_image = Silian_self._render(Silian_r_mvp, Silian_self.vtx_pos, Silian_self.pos_idx, Silian_self.vtx_uv, Silian_self.uv_idx,
                             Silian_self.tex if tex is None else tex,
                             Silian_self.default_resolution if resolution is None else resolution,
                             Silian_self.max_mip_level, True, filter_mode if filter_mode else Silian_self.filter_mode)
        Silian_mask = (Silian_image[..., [-1]] == 1).float()
        if bgcolor is None:
            bgcolor = [0 for _ in range(Silian_image.shape[-1] - 1)]
        Silian_image = Silian_image * Silian_mask + (1 - Silian_mask) *\
                torch.tensor(bgcolor + [0]).to(Silian_self.device)
        if keep_alpha == False:
            Silian_image = Silian_image[..., :-1]
        if return_type == 'np':
            Silian_image = Silian_image.cpu().numpy()
        elif return_type == 'pl':
            Silian_image = Silian_image.squeeze(-1).cpu().numpy() * 255
            Silian_image = Image.fromarray(Silian_image.astype(np.uint8))
        return Silian_image

    def render_normal(
        Silian_self,
        elev,
        azim,
        camera_distance=None,
        center=None,
        resolution=None,
        bg_color=[1, 1, 1],
        use_abs_coor=False,
        normalize_rgb=True,
        return_type='th'
    ):

        Silian_pos_camera, Silian_pos_clip = Silian_self.get_pos_from_mvp(elev, azim, camera_distance, center)
        if resolution is None:
            resolution = Silian_self.default_resolution
        if isinstance(resolution, (int, float)):
            resolution = [resolution, resolution]
        Silian_rast_out, Silian_rast_out_db = Silian_self.raster_rasterize(
            Silian_pos_clip, Silian_self.pos_idx, resolution=resolution)

        if use_abs_coor:
            Silian_mesh_triangles = Silian_self.vtx_pos[Silian_self.pos_idx[:, :3], :]
        else:
            Silian_pos_camera = Silian_pos_camera[:, :3] / Silian_pos_camera[:, 3:4]
            Silian_mesh_triangles = Silian_pos_camera[Silian_self.pos_idx[:, :3], :]
        Silian_face_normals = F.normalize(
            torch.cross(Silian_mesh_triangles[:,
                        1,
                        :] - Silian_mesh_triangles[:,
                             0,
                             :],
                        Silian_mesh_triangles[:,
                        2,
                        :] - Silian_mesh_triangles[:,
                             0,
                             :],
                        dim=-1),
            dim=-1)

        Silian_vertex_normals = trimesh.geometry.mean_vertex_normals(vertex_count=Silian_self.vtx_pos.shape[0],
                                                              faces=Silian_self.pos_idx.cpu(),
                                                              face_normals=Silian_face_normals.cpu(), )
        Silian_vertex_normals = torch.from_numpy(
            Silian_vertex_normals).float().to(Silian_self.device).contiguous()

        # Interpolate normal values across the rasterized pixels
        Silian_normal, _ = Silian_self.raster_interpolate(
            Silian_vertex_normals[None, ...], Silian_rast_out, Silian_self.pos_idx)

        Silian_visible_mask = torch.clamp(Silian_rast_out[..., -1:], 0, 1)
        Silian_normal = Silian_normal * Silian_visible_mask +\
                 torch.tensor(bg_color, dtype=torch.float32, device=Silian_self.device) * (1 -
                                                                                    Silian_visible_mask)

        if normalize_rgb:
            Silian_normal = (Silian_normal + 1) * 0.5
        if Silian_self.use_antialias:
            Silian_normal = Silian_self.raster_antialias(Silian_normal, Silian_rast_out, Silian_pos_clip, Silian_self.pos_idx)

        Silian_image = Silian_normal[0, ...]
        if return_type == 'np':
            Silian_image = Silian_image.cpu().numpy()
        elif return_type == 'pl':
            Silian_image = Silian_image.cpu().numpy() * 255
            Silian_image = Image.fromarray(Silian_image.astype(np.uint8))

        return Silian_image

    def convert_normal_map(Silian_self, image):
        # blue is front, red is left, green is top
        if isinstance(image, Image.Image):
            image = np.array(image)
        Silian_mask = (image == [255, 255, 255]).all(axis=-1)

        image = (image / 255.0) * 2.0 - 1.0

        image[..., [1]] = -image[..., [1]]
        image[..., [1, 2]] = image[..., [2, 1]]
        image[..., [0]] = -image[..., [0]]

        image = (image + 1.0) * 0.5

        image = (image * 255).astype(np.uint8)
        image[Silian_mask] = [127, 127, 255]

        return Image.fromarray(image)

    def get_pos_from_mvp(Silian_self, elev, azim, camera_distance, center):
        Silian_proj = Silian_self.camera_proj_mat
        Silian_r_mv = get_mv_matrix(
            elev=elev,
            azim=azim,
            camera_distance=Silian_self.camera_distance if camera_distance is None else camera_distance,
            center=center)

        Silian_pos_camera = transform_pos(Silian_r_mv, Silian_self.vtx_pos, keepdim=True)
        Silian_pos_clip = transform_pos(Silian_proj, Silian_pos_camera)

        return Silian_pos_camera, Silian_pos_clip

    def render_depth(
        Silian_self,
        elev,
        azim,
        camera_distance=None,
        center=None,
        resolution=None,
        return_type='th'
    ):
        Silian_pos_camera, Silian_pos_clip = Silian_self.get_pos_from_mvp(elev, azim, camera_distance, center)

        if resolution is None:
            resolution = Silian_self.default_resolution
        if isinstance(resolution, (int, float)):
            resolution = [resolution, resolution]
        Silian_rast_out, Silian_rast_out_db = Silian_self.raster_rasterize(
            Silian_pos_clip, Silian_self.pos_idx, resolution=resolution)

        Silian_pos_camera = Silian_pos_camera[:, :3] / Silian_pos_camera[:, 3:4]
        Silian_tex_depth = Silian_pos_camera[:, 2].reshape(1, -1, 1).contiguous()

        # Interpolate depth values across the rasterized pixels
        Silian_depth, _ = Silian_self.raster_interpolate(Silian_tex_depth, Silian_rast_out, Silian_self.pos_idx)

        Silian_visible_mask = torch.clamp(Silian_rast_out[..., -1:], 0, 1)
        Silian_depth_max, Silian_depth_min = Silian_depth[Silian_visible_mask >
                                     0].max(), Silian_depth[Silian_visible_mask > 0].min()
        Silian_depth = (Silian_depth - Silian_depth_min) / (Silian_depth_max - Silian_depth_min)

        Silian_depth = Silian_depth * Silian_visible_mask  # Mask out background.
        if Silian_self.use_antialias:
            Silian_depth = Silian_self.raster_antialias(Silian_depth, Silian_rast_out, Silian_pos_clip, Silian_self.pos_idx)

        Silian_image = Silian_depth[0, ...]
        if return_type == 'np':
            Silian_image = Silian_image.cpu().numpy()
        elif return_type == 'pl':
            Silian_image = Silian_image.squeeze(-1).cpu().numpy() * 255
            Silian_image = Image.fromarray(Silian_image.astype(np.uint8))
        return Silian_image

    def render_position(Silian_self, elev, azim, camera_distance=None, center=None,
                        resolution=None, bg_color=[1, 1, 1], return_type='th'):
        Silian_pos_camera, Silian_pos_clip = Silian_self.get_pos_from_mvp(elev, azim, camera_distance, center)
        if resolution is None:
            resolution = Silian_self.default_resolution
        if isinstance(resolution, (int, float)):
            resolution = [resolution, resolution]
        Silian_rast_out, Silian_rast_out_db = Silian_self.raster_rasterize(
            Silian_pos_clip, Silian_self.pos_idx, resolution=resolution)

        Silian_tex_position = 0.5 - Silian_self.vtx_pos[:, :3] / Silian_self.scale_factor
        Silian_tex_position = Silian_tex_position.contiguous()

        # Interpolate depth values across the rasterized pixels
        Silian_position, _ = Silian_self.raster_interpolate(
            Silian_tex_position[None, ...], Silian_rast_out, Silian_self.pos_idx)

        Silian_visible_mask = torch.clamp(Silian_rast_out[..., -1:], 0, 1)

        Silian_position = Silian_position * Silian_visible_mask +\
                   torch.tensor(bg_color, dtype=torch.float32, device=Silian_self.device) * (1 -
                                                                                      Silian_visible_mask)
        if Silian_self.use_antialias:
            Silian_position = Silian_self.raster_antialias(Silian_position, Silian_rast_out, Silian_pos_clip, Silian_self.pos_idx)

        Silian_image = Silian_position[0, ...]

        if return_type == 'np':
            Silian_image = Silian_image.cpu().numpy()
        elif return_type == 'pl':
            Silian_image = Silian_image.squeeze(-1).cpu().numpy() * 255
            Silian_image = Image.fromarray(Silian_image.astype(np.uint8))
        return Silian_image

    def render_uvpos(Silian_self, return_type='th'):
        Silian_image = Silian_self.uv_feature_map(Silian_self.vtx_pos * 0.5 + 0.5)
        if return_type == 'np':
            Silian_image = Silian_image.cpu().numpy()
        elif return_type == 'pl':
            Silian_image = Silian_image.cpu().numpy() * 255
            Silian_image = Image.fromarray(Silian_image.astype(np.uint8))
        return Silian_image

    def uv_feature_map(Silian_self, vert_feat, bg=None):
        Silian_vtx_uv = Silian_self.vtx_uv * 2 - 1.0
        Silian_vtx_uv = torch.cat(
            [Silian_vtx_uv, torch.zeros_like(Silian_self.vtx_uv)], dim=1).unsqueeze(0)
        Silian_vtx_uv[..., -1] = 1
        Silian_uv_idx = Silian_self.uv_idx
        Silian_rast_out, Silian_rast_out_db = Silian_self.raster_rasterize(
            Silian_vtx_uv, Silian_uv_idx, resolution=Silian_self.texture_size)
        Silian_feat_map, _ = Silian_self.raster_interpolate(vert_feat[None, ...], Silian_rast_out, Silian_uv_idx)
        Silian_feat_map = Silian_feat_map[0, ...]
        if bg is not None:
            Silian_visible_mask = torch.clamp(Silian_rast_out[..., -1:], 0, 1)[0, ...]
            Silian_feat_map[Silian_visible_mask == 0] = bg
        return Silian_feat_map

    def render_sketch_from_geometry(Silian_self, normal_image, depth_image):
        Silian_normal_image_np = normal_image.cpu().numpy()
        Silian_depth_image_np = depth_image.cpu().numpy()

        Silian_normal_image_np = (Silian_normal_image_np * 255).astype(np.uint8)
        Silian_depth_image_np = (Silian_depth_image_np * 255).astype(np.uint8)
        Silian_normal_image_np = cv2.cvtColor(Silian_normal_image_np, cv2.COLOR_RGB2GRAY)

        Silian_normal_edges = cv2.Canny(Silian_normal_image_np, 80, 150)
        Silian_depth_edges = cv2.Canny(Silian_depth_image_np, 30, 80)

        Silian_combined_edges = np.maximum(Silian_normal_edges, Silian_depth_edges)

        Silian_sketch_image = torch.from_numpy(Silian_combined_edges).to(
            normal_image.device).float() / 255.0
        Silian_sketch_image = Silian_sketch_image.unsqueeze(-1)

        return Silian_sketch_image

    def render_sketch_from_depth(Silian_self, depth_image):
        Silian_depth_image_np = depth_image.cpu().numpy()
        Silian_depth_image_np = (Silian_depth_image_np * 255).astype(np.uint8)
        Silian_depth_edges = cv2.Canny(Silian_depth_image_np, 30, 80)
        Silian_combined_edges = Silian_depth_edges
        Silian_sketch_image = torch.from_numpy(Silian_combined_edges).to(
            depth_image.device).float() / 255.0
        Silian_sketch_image = Silian_sketch_image.unsqueeze(-1)
        return Silian_sketch_image

    def back_project(Silian_self, image, elev, azim,
                     camera_distance=None, center=None, method=None):
        if isinstance(image, Image.Image):
            image = torch.tensor(np.array(image) / 255.0)
        elif isinstance(image, np.ndarray):
            image = torch.tensor(image)
        if image.dim() == 2:
            image = image.unsqueeze(-1)
        image = image.float().to(Silian_self.device)
        Silian_resolution = image.shape[:2]
        Silian_channel = image.shape[-1]
        Silian_texture = torch.zeros(Silian_self.texture_size + (Silian_channel,)).to(Silian_self.device)
        Silian_cos_map = torch.zeros(Silian_self.texture_size + (1,)).to(Silian_self.device)

        Silian_proj = Silian_self.camera_proj_mat
        Silian_r_mv = get_mv_matrix(
            elev=elev,
            azim=azim,
            camera_distance=Silian_self.camera_distance if camera_distance is None else camera_distance,
            center=center)
        Silian_pos_camera = transform_pos(Silian_r_mv, Silian_self.vtx_pos, keepdim=True)
        Silian_pos_clip = transform_pos(Silian_proj, Silian_pos_camera)
        Silian_pos_camera = Silian_pos_camera[:, :3] / Silian_pos_camera[:, 3:4]
        Silian_v0 = Silian_pos_camera[Silian_self.pos_idx[:, 0], :]
        Silian_v1 = Silian_pos_camera[Silian_self.pos_idx[:, 1], :]
        Silian_v2 = Silian_pos_camera[Silian_self.pos_idx[:, 2], :]
        Silian_face_normals = F.normalize(
            torch.cross(
                Silian_v1 - Silian_v0,
                Silian_v2 - Silian_v0,
                dim=-1),
            dim=-1)
        Silian_vertex_normals = trimesh.geometry.mean_vertex_normals(vertex_count=Silian_self.vtx_pos.shape[0],
                                                              faces=Silian_self.pos_idx.cpu(),
                                                              face_normals=Silian_face_normals.cpu(), )
        Silian_vertex_normals = torch.from_numpy(
            Silian_vertex_normals).float().to(Silian_self.device).contiguous()
        Silian_tex_depth = Silian_pos_camera[:, 2].reshape(1, -1, 1).contiguous()
        Silian_rast_out, Silian_rast_out_db = Silian_self.raster_rasterize(
            Silian_pos_clip, Silian_self.pos_idx, resolution=Silian_resolution)
        Silian_visible_mask = torch.clamp(Silian_rast_out[..., -1:], 0, 1)[0, ...]

        Silian_normal, _ = Silian_self.raster_interpolate(
            Silian_vertex_normals[None, ...], Silian_rast_out, Silian_self.pos_idx)
        Silian_normal = Silian_normal[0, ...]
        Silian_uv, _ = Silian_self.raster_interpolate(Silian_self.vtx_uv[None, ...], Silian_rast_out, Silian_self.uv_idx)
        Silian_depth, _ = Silian_self.raster_interpolate(Silian_tex_depth, Silian_rast_out, Silian_self.pos_idx)
        Silian_depth = Silian_depth[0, ...]

        Silian_depth_max, Silian_depth_min = Silian_depth[Silian_visible_mask >
                                     0].max(), Silian_depth[Silian_visible_mask > 0].min()
        Silian_depth_normalized = (Silian_depth - Silian_depth_min) / (Silian_depth_max - Silian_depth_min)
        Silian_depth_image = Silian_depth_normalized * Silian_visible_mask  # Mask out background.

        Silian_sketch_image = Silian_self.render_sketch_from_depth(Silian_depth_image)

        Silian_lookat = torch.tensor([[0, 0, -1]], device=Silian_self.device)
        Silian_cos_image = torch.nn.functional.cosine_similarity(
            Silian_lookat, Silian_normal.view(-1, 3))
        Silian_cos_image = Silian_cos_image.view(Silian_normal.shape[0], Silian_normal.shape[1], 1)

        Silian_cos_thres = np.cos(Silian_self.bake_angle_thres / 180 * np.pi)
        Silian_cos_image[Silian_cos_image < Silian_cos_thres] = 0

        # shrink
        Silian_kernel_size = Silian_self.bake_unreliable_kernel_size * 2 + 1
        Silian_kernel = torch.ones(
            (1, 1, Silian_kernel_size, Silian_kernel_size), dtype=torch.float32).to(
            Silian_sketch_image.device)

        Silian_visible_mask = Silian_visible_mask.permute(2, 0, 1).unsqueeze(0).float()
        Silian_visible_mask = F.conv2d(
            1.0 - Silian_visible_mask,
            Silian_kernel,
            padding=Silian_kernel_size // 2)
        Silian_visible_mask = 1.0 - (Silian_visible_mask > 0).float()  # 二值化
        Silian_visible_mask = Silian_visible_mask.squeeze(0).permute(1, 2, 0)

        Silian_sketch_image = Silian_sketch_image.permute(2, 0, 1).unsqueeze(0)
        Silian_sketch_image = F.conv2d(Silian_sketch_image, Silian_kernel, padding=Silian_kernel_size // 2)
        Silian_sketch_image = (Silian_sketch_image > 0).float()  # 二值化
        Silian_sketch_image = Silian_sketch_image.squeeze(0).permute(1, 2, 0)
        Silian_visible_mask = Silian_visible_mask * (Silian_sketch_image < 0.5)

        Silian_cos_image[Silian_visible_mask == 0] = 0

        method = Silian_self.bake_mode if method is None else method

        if method == 'linear':
            Silian_proj_mask = (Silian_visible_mask != 0).view(-1)
            Silian_uv = Silian_uv.squeeze(0).contiguous().view(-1, 2)[Silian_proj_mask]
            image = image.squeeze(0).contiguous().view(-1, Silian_channel)[Silian_proj_mask]
            Silian_cos_image = Silian_cos_image.contiguous().view(-1, 1)[Silian_proj_mask]
            Silian_sketch_image = Silian_sketch_image.contiguous().view(-1, 1)[Silian_proj_mask]

            Silian_texture = linear_grid_put_2d(
                Silian_self.texture_size[1], Silian_self.texture_size[0], Silian_uv[..., [1, 0]], image)
            Silian_cos_map = linear_grid_put_2d(
                Silian_self.texture_size[1], Silian_self.texture_size[0], Silian_uv[..., [1, 0]], Silian_cos_image)
            Silian_boundary_map = linear_grid_put_2d(
                Silian_self.texture_size[1], Silian_self.texture_size[0], Silian_uv[..., [1, 0]], Silian_sketch_image)
        else:
            raise f'No bake mode {method}'

        return Silian_texture, Silian_cos_map, Silian_boundary_map

    def bake_texture(Silian_self, colors, elevs, azims,
                     camera_distance=None, center=None, exp=6, weights=None):
        for Silian_i in range(len(colors)):
            if isinstance(colors[Silian_i], Image.Image):
                colors[Silian_i] = torch.tensor(
                    np.array(
                        colors[Silian_i]) / 255.0,
                    device=Silian_self.device).float()
        if weights is None:
            weights = [1.0 for _ in range(colors)]
        Silian_textures = []
        Silian_cos_maps = []
        for Silian_color, Silian_elev, Silian_azim, Silian_weight in zip(colors, elevs, azims, weights):
            Silian_texture, Silian_cos_map, _ = Silian_self.back_project(
                Silian_color, Silian_elev, Silian_azim, camera_distance, center)
            Silian_cos_map = Silian_weight * (Silian_cos_map ** exp)
            Silian_textures.append(Silian_texture)
            Silian_cos_maps.append(Silian_cos_map)

        Silian_texture_merge, Silian_trust_map_merge = Silian_self.fast_bake_texture(
            Silian_textures, Silian_cos_maps)
        return Silian_texture_merge, Silian_trust_map_merge

    @torch.no_grad()
    def fast_bake_texture(Silian_self, textures, cos_maps):

        Silian_channel = textures[0].shape[-1]
        Silian_texture_merge = torch.zeros(
            Silian_self.texture_size + (Silian_channel,)).to(Silian_self.device)
        Silian_trust_map_merge = torch.zeros(Silian_self.texture_size + (1,)).to(Silian_self.device)
        for Silian_texture, Silian_cos_map in zip(textures, cos_maps):
            Silian_view_sum = (Silian_cos_map > 0).sum()
            Silian_painted_sum = ((Silian_cos_map > 0) * (Silian_trust_map_merge > 0)).sum()
            if Silian_painted_sum / Silian_view_sum > 0.99:
                continue
            Silian_texture_merge += Silian_texture * Silian_cos_map
            Silian_trust_map_merge += Silian_cos_map
        Silian_texture_merge = Silian_texture_merge / torch.clamp(Silian_trust_map_merge, min=1E-8)

        return Silian_texture_merge, Silian_trust_map_merge > 1E-8

    def uv_inpaint(Silian_self, texture, mask):

        if isinstance(texture, torch.Tensor):
            Silian_texture_np = texture.cpu().numpy()
        elif isinstance(texture, np.ndarray):
            Silian_texture_np = texture
        elif isinstance(texture, Image.Image):
            Silian_texture_np = np.array(texture) / 255.0

        Silian_vtx_pos, Silian_pos_idx, Silian_vtx_uv, Silian_uv_idx = Silian_self.get_mesh()

        Silian_texture_np, mask = meshVerticeInpaint(
            Silian_texture_np, mask, Silian_vtx_pos, Silian_vtx_uv, Silian_pos_idx, Silian_uv_idx)

        Silian_texture_np = cv2.inpaint(
            (Silian_texture_np *
             255).astype(
                np.uint8),
            255 -
            mask,
            3,
            cv2.INPAINT_NS)

        return Silian_texture_np
