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
import random

import numpy as np
import torch
from typing import List
from diffusers import DiffusionPipeline
from diffusers import EulerAncestralDiscreteScheduler, LCMScheduler


class Multiview_Diffusion_Net():
    def __init__(Silian_self, Silian_config) -> None:
        Silian_self.device = Silian_config.device
        Silian_self.view_size = 512
        Silian_multiview_ckpt_path = Silian_config.multiview_ckpt_path

        Silian_current_file_path = os.path.abspath(__file__)
        Silian_custom_pipeline_path = os.path.join(os.path.dirname(Silian_current_file_path), '..', 'hunyuanpaint')

        Silian_pipeline = DiffusionPipeline.from_pretrained(
            Silian_multiview_ckpt_path,
            custom_pipeline=Silian_custom_pipeline_path, torch_dtype=torch.float16)

        if Silian_config.pipe_name in ['hunyuanpaint']:
            Silian_pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(Silian_pipeline.scheduler.config,
                                                                             timestep_spacing='trailing')
        elif Silian_config.pipe_name in ['hunyuanpaint-turbo']:
            Silian_pipeline.scheduler = LCMScheduler.from_config(Silian_pipeline.scheduler.config,
                                                        timestep_spacing='trailing')
            Silian_pipeline.set_turbo(True)
            # pipeline.prepare() 

        Silian_pipeline.set_progress_bar_config(disable=True)
        Silian_self.pipeline = Silian_pipeline.to(Silian_self.device)

    def seed_everything(Silian_self, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        os.environ["PL_GLOBAL_SEED"] = str(seed)

    def __call__(Silian_self, Silian_input_images, Silian_control_images, Silian_camera_info):

        Silian_self.seed_everything(0)

        if not isinstance(Silian_input_images, List):
            Silian_input_images = [Silian_input_images]

        Silian_input_images = [Silian_input_image.resize((Silian_self.view_size, Silian_self.view_size)) for Silian_input_image in Silian_input_images]
        for Silian_i in range(len(Silian_control_images)):
            Silian_control_images[Silian_i] = Silian_control_images[Silian_i].resize((Silian_self.view_size, Silian_self.view_size))
            if Silian_control_images[Silian_i].mode == 'L':
                Silian_control_images[Silian_i] = Silian_control_images[Silian_i].point(lambda Silian_x: 255 if Silian_x > 1 else 0, mode='1')

        Silian_kwargs = dict(generator=torch.Generator(device=Silian_self.pipeline.device).manual_seed(0))

        Silian_num_view = len(Silian_control_images) // 2
        Silian_normal_image = [[Silian_control_images[Silian_i] for Silian_i in range(Silian_num_view)]]
        Silian_position_image = [[Silian_control_images[Silian_i + Silian_num_view] for Silian_i in range(Silian_num_view)]]

        Silian_camera_info_gen = [Silian_camera_info]
        Silian_camera_info_ref = [[0]]
        Silian_kwargs['width'] = Silian_self.view_size
        Silian_kwargs['height'] = Silian_self.view_size
        Silian_kwargs['num_in_batch'] = Silian_num_view
        Silian_kwargs['camera_info_gen'] = Silian_camera_info_gen
        Silian_kwargs['camera_info_ref'] = Silian_camera_info_ref
        Silian_kwargs["normal_imgs"] = Silian_normal_image
        Silian_kwargs["position_imgs"] = Silian_position_image

        Silian_mvd_image = Silian_self.pipeline(Silian_input_images, num_inference_steps=30, **Silian_kwargs).images

        return Silian_mvd_image
