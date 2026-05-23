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


import logging
import numpy as np
import os
import torch
from PIL import Image
from typing import List, Union, Optional


from .differentiable_renderer.mesh_render import MeshRender
from .utils.dehighlight_utils import Light_Shadow_Remover
from .utils.multiview_utils import Multiview_Diffusion_Net
from .utils.imagesuper_utils import Image_Super_Net
from .utils.uv_warp_utils import mesh_uv_wrap

Silian_logger = logging.getLogger(__name__)


class Hunyuan3DTexGenConfig:

    def __init__(Silian_self, Silian_light_remover_ckpt_path, Silian_multiview_ckpt_path, Silian_subfolder_name):
        Silian_self.device = 'cuda'
        Silian_self.light_remover_ckpt_path = Silian_light_remover_ckpt_path
        Silian_self.multiview_ckpt_path = Silian_multiview_ckpt_path

        Silian_self.candidate_camera_azims = [0, 90, 180, 270, 0, 180]
        Silian_self.candidate_camera_elevs = [0, 0, 0, 0, 90, -90]
        Silian_self.candidate_view_weights = [1, 0.1, 0.5, 0.1, 0.05, 0.05]

        Silian_self.render_size = 2048
        Silian_self.texture_size = 2048
        Silian_self.bake_exp = 4
        Silian_self.merge_method = 'fast'

        Silian_self.pipe_dict = {'hunyuan3d-paint-v2-0': 'hunyuanpaint', 'hunyuan3d-paint-v2-0-turbo': 'hunyuanpaint-turbo'}
        Silian_self.pipe_name = Silian_self.pipe_dict[Silian_subfolder_name]


class Hunyuan3DPaintPipeline:
    @classmethod
    def from_pretrained(Silian_cls, model_path, subfolder='hunyuan3d-paint-v2-0-turbo'):
        Silian_original_model_path = model_path
        if not os.path.exists(model_path):
            # try local path
            Silian_base_dir = os.environ.get('HY3DGEN_MODELS', '~/.cache/hy3dgen')
            model_path = os.path.expanduser(os.path.join(Silian_base_dir, model_path))

            Silian_delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
            Silian_multiview_model_path = os.path.join(model_path, subfolder)

            if not os.path.exists(Silian_delight_model_path) or not os.path.exists(Silian_multiview_model_path):
                try:
                    import huggingface_hub
                    # download from huggingface
                    model_path = huggingface_hub.snapshot_download(
                        repo_id=Silian_original_model_path, allow_patterns=["hunyuan3d-delight-v2-0/*"]
                    )
                    model_path = huggingface_hub.snapshot_download(
                        repo_id=Silian_original_model_path, allow_patterns=[f'{subfolder}/*']
                    )
                    Silian_delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
                    Silian_multiview_model_path = os.path.join(model_path, subfolder)
                    return Silian_cls(Hunyuan3DTexGenConfig(Silian_delight_model_path, Silian_multiview_model_path, subfolder))
                except Exception:
                    import traceback
                    traceback.print_exc()
                    raise RuntimeError(f"Something wrong while loading {model_path}")
            else:
                return Silian_cls(Hunyuan3DTexGenConfig(Silian_delight_model_path, Silian_multiview_model_path, subfolder))
        else:
            Silian_delight_model_path = os.path.join(model_path, 'hunyuan3d-delight-v2-0')
            Silian_multiview_model_path = os.path.join(model_path, subfolder)
            return Silian_cls(Hunyuan3DTexGenConfig(Silian_delight_model_path, Silian_multiview_model_path, subfolder))
            
    def __init__(Silian_self, Silian_config):
        Silian_self.config = Silian_config
        Silian_self.models = {}
        Silian_self.render = MeshRender(
            Silian_default_resolution=Silian_self.config.render_size,
            Silian_texture_size=Silian_self.config.texture_size)

        Silian_self.load_models()

    def load_models(Silian_self):
        # empty cude cache
        torch.cuda.empty_cache()
        # Load model
        Silian_self.models['delight_model'] = Light_Shadow_Remover(Silian_self.config)
        Silian_self.models['multiview_model'] = Multiview_Diffusion_Net(Silian_self.config)
        # self.models['super_model'] = Image_Super_Net(self.config)

    def enable_model_cpu_offload(Silian_self, gpu_id: Optional[int] = None, device: Union[torch.device, str] = "cuda"):
        Silian_self.models['delight_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)
        Silian_self.models['multiview_model'].pipeline.enable_model_cpu_offload(gpu_id=gpu_id, device=device)

    def render_normal_multiview(Silian_self, camera_elevs, camera_azims, use_abs_coor=True):
        Silian_normal_maps = []
        for Silian_elev, Silian_azim in zip(camera_elevs, camera_azims):
            Silian_normal_map = Silian_self.render.render_normal(
                Silian_elev, Silian_azim, use_abs_coor=use_abs_coor, return_type='pl')
            Silian_normal_maps.append(Silian_normal_map)

        return Silian_normal_maps

    def render_position_multiview(Silian_self, camera_elevs, camera_azims):
        Silian_position_maps = []
        for Silian_elev, Silian_azim in zip(camera_elevs, camera_azims):
            Silian_position_map = Silian_self.render.render_position(
                Silian_elev, Silian_azim, return_type='pl')
            Silian_position_maps.append(Silian_position_map)

        return Silian_position_maps

    def bake_from_multiview(Silian_self, views, camera_elevs,
                            camera_azims, view_weights, method='graphcut'):
        Silian_project_textures, Silian_project_weighted_cos_maps = [], []
        Silian_project_boundary_maps = []
        for Silian_view, Silian_camera_elev, Silian_camera_azim, Silian_weight in zip(
            views, camera_elevs, camera_azims, view_weights):
            Silian_project_texture, Silian_project_cos_map, Silian_project_boundary_map = Silian_self.render.back_project(
                Silian_view, Silian_camera_elev, Silian_camera_azim)
            Silian_project_cos_map = Silian_weight * (Silian_project_cos_map ** Silian_self.config.bake_exp)
            Silian_project_textures.append(Silian_project_texture)
            Silian_project_weighted_cos_maps.append(Silian_project_cos_map)
            Silian_project_boundary_maps.append(Silian_project_boundary_map)

        if method == 'fast':
            Silian_texture, Silian_ori_trust_map = Silian_self.render.fast_bake_texture(
                Silian_project_textures, Silian_project_weighted_cos_maps)
        else:
            raise f'no method {method}'
        return Silian_texture, Silian_ori_trust_map > 1E-8

    def texture_inpaint(Silian_self, texture, mask):

        Silian_texture_np = Silian_self.render.uv_inpaint(texture, mask)
        texture = torch.tensor(Silian_texture_np / 255).float().to(texture.device)

        return texture

    def recenter_image(Silian_self, image, border_ratio=0.2):
        if image.mode == 'RGB':
            return image
        elif image.mode == 'L':
            image = image.convert('RGB')
            return image

        Silian_alpha_channel = np.array(image)[:, :, 3]
        Silian_non_zero_indices = np.argwhere(Silian_alpha_channel > 0)
        if Silian_non_zero_indices.size == 0:
            raise ValueError("Image is fully transparent")

        Silian_min_row, Silian_min_col = Silian_non_zero_indices.min(axis=0)
        Silian_max_row, Silian_max_col = Silian_non_zero_indices.max(axis=0)

        Silian_cropped_image = image.crop((Silian_min_col, Silian_min_row, Silian_max_col + 1, Silian_max_row + 1))

        Silian_width, Silian_height = Silian_cropped_image.size
        Silian_border_width = int(Silian_width * border_ratio)
        Silian_border_height = int(Silian_height * border_ratio)

        Silian_new_width = Silian_width + 2 * Silian_border_width
        Silian_new_height = Silian_height + 2 * Silian_border_height

        Silian_square_size = max(Silian_new_width, Silian_new_height)

        Silian_new_image = Image.new('RGBA', (Silian_square_size, Silian_square_size), (255, 255, 255, 0))

        Silian_paste_x = (Silian_square_size - Silian_new_width) // 2 + Silian_border_width
        Silian_paste_y = (Silian_square_size - Silian_new_height) // 2 + Silian_border_height

        Silian_new_image.paste(Silian_cropped_image, (Silian_paste_x, Silian_paste_y))
        return Silian_new_image

    @torch.no_grad()
    def __call__(Silian_self, Silian_mesh, Silian_image):

        if not isinstance(Silian_image, List):
            Silian_image = [Silian_image]

        Silian_images_prompt = []
        for Silian_i in range(len(Silian_image)):
            if isinstance(Silian_image[Silian_i], str):
                Silian_image_prompt = Image.open(Silian_image[Silian_i])
            else:
                Silian_image_prompt = Silian_image[Silian_i]
            Silian_images_prompt.append(Silian_image_prompt)
            
        Silian_images_prompt = [Silian_self.recenter_image(Silian_image_prompt) for Silian_image_prompt in Silian_images_prompt]

        Silian_images_prompt = [Silian_self.models['delight_model'](Silian_image_prompt) for Silian_image_prompt in Silian_images_prompt]

        Silian_mesh = mesh_uv_wrap(Silian_mesh)

        Silian_self.render.load_mesh(Silian_mesh)

        Silian_selected_camera_elevs, Silian_selected_camera_azims, Silian_selected_view_weights =\
            Silian_self.config.candidate_camera_elevs, Silian_self.config.candidate_camera_azims, Silian_self.config.candidate_view_weights

        Silian_normal_maps = Silian_self.render_normal_multiview(
            Silian_selected_camera_elevs, Silian_selected_camera_azims, use_abs_coor=True)
        Silian_position_maps = Silian_self.render_position_multiview(
            Silian_selected_camera_elevs, Silian_selected_camera_azims)

        Silian_camera_info = [(((Silian_azim // 30) + 9) % 12) // {-20: 1, 0: 1, 20: 1, -90: 3, 90: 3}[
            Silian_elev] + {-20: 0, 0: 12, 20: 24, -90: 36, 90: 40}[Silian_elev] for Silian_azim, Silian_elev in
                       zip(Silian_selected_camera_azims, Silian_selected_camera_elevs)]
        Silian_multiviews = Silian_self.models['multiview_model'](Silian_images_prompt, Silian_normal_maps + Silian_position_maps, Silian_camera_info)

        for Silian_i in range(len(Silian_multiviews)):
            # multiviews[i] = self.models['super_model'](multiviews[i])
            Silian_multiviews[Silian_i] = Silian_multiviews[Silian_i].resize(
                (Silian_self.config.render_size, Silian_self.config.render_size))

        Silian_texture, Silian_mask = Silian_self.bake_from_multiview(Silian_multiviews,
                                                 Silian_selected_camera_elevs, Silian_selected_camera_azims, Silian_selected_view_weights,
                                                 method=Silian_self.config.merge_method)

        Silian_mask_np = (Silian_mask.squeeze(-1).cpu().numpy() * 255).astype(np.uint8)

        Silian_texture = Silian_self.texture_inpaint(Silian_texture, Silian_mask_np)

        Silian_self.render.set_texture(Silian_texture)
        Silian_textured_mesh = Silian_self.render.save_mesh()

        return Silian_textured_mesh
