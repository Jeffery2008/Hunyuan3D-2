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
from PIL import Image
from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler


class Light_Shadow_Remover():
    def __init__(Silian_self, Silian_config):
        Silian_self.device = Silian_config.device
        Silian_self.cfg_image = 1.5
        Silian_self.cfg_text = 1.0

        Silian_pipeline = StableDiffusionInstructPix2PixPipeline.from_pretrained(
            Silian_config.light_remover_ckpt_path,
            torch_dtype=torch.float16,
            safety_checker=None,
        )
        Silian_pipeline.scheduler = EulerAncestralDiscreteScheduler.from_config(Silian_pipeline.scheduler.config)
        Silian_pipeline.set_progress_bar_config(disable=True)

        Silian_self.pipeline = Silian_pipeline.to(Silian_self.device, torch.float16)

    def recorrect_rgb(Silian_self, src_image, target_image, alpha_channel, scale=0.95):

        def flat_and_mask(Silian_bgr, Silian_a):
            Silian_mask = torch.where(Silian_a > 0.5, True, False)
            Silian_bgr_flat = Silian_bgr.reshape(-1, Silian_bgr.shape[-1])
            Silian_mask_flat = Silian_mask.reshape(-1)
            Silian_bgr_flat_masked = Silian_bgr_flat[Silian_mask_flat, :]
            return Silian_bgr_flat_masked

        Silian_src_flat = flat_and_mask(src_image, alpha_channel)
        Silian_target_flat = flat_and_mask(target_image, alpha_channel)
        Silian_corrected_bgr = torch.zeros_like(src_image)

        for Silian_i in range(3):
            Silian_src_mean, Silian_src_stddev = torch.mean(Silian_src_flat[:, Silian_i]), torch.std(Silian_src_flat[:, Silian_i])
            Silian_target_mean, Silian_target_stddev = torch.mean(Silian_target_flat[:, Silian_i]), torch.std(Silian_target_flat[:, Silian_i])
            Silian_corrected_bgr[:, :, Silian_i] = torch.clamp(
                (src_image[:, :, Silian_i] - scale * Silian_src_mean) *
                (Silian_target_stddev / Silian_src_stddev) + scale * Silian_target_mean,
                0, 1)

        Silian_src_mse = torch.mean((src_image - target_image) ** 2)
        Silian_modify_mse = torch.mean((Silian_corrected_bgr - target_image) ** 2)
        if Silian_src_mse < Silian_modify_mse:
            Silian_corrected_bgr = torch.cat([src_image, alpha_channel], dim=-1)
        else:
            Silian_corrected_bgr = torch.cat([Silian_corrected_bgr, alpha_channel], dim=-1)

        return Silian_corrected_bgr

    @torch.no_grad()
    def __call__(Silian_self, Silian_image):

        Silian_image = Silian_image.resize((512, 512))

        if Silian_image.mode == 'RGBA':
            Silian_image_array = np.array(Silian_image)
            Silian_alpha_channel = Silian_image_array[:, :, 3]
            Silian_erosion_size = 3
            Silian_kernel = np.ones((Silian_erosion_size, Silian_erosion_size), np.uint8)
            Silian_alpha_channel = cv2.erode(Silian_alpha_channel, Silian_kernel, iterations=1)
            Silian_image_array[Silian_alpha_channel == 0, :3] = 255
            Silian_image_array[:, :, 3] = Silian_alpha_channel
            Silian_image = Image.fromarray(Silian_image_array)

            Silian_image_tensor = torch.tensor(np.array(Silian_image) / 255.0).to(Silian_self.device)
            Silian_alpha = Silian_image_tensor[:, :, 3:]
            Silian_rgb_target = Silian_image_tensor[:, :, :3]
        else:
            Silian_image_tensor = torch.tensor(np.array(Silian_image) / 255.0).to(Silian_self.device)
            Silian_alpha = torch.ones_like(Silian_image_tensor)[:, :, :1]
            Silian_rgb_target = Silian_image_tensor[:, :, :3]

        Silian_image = Silian_image.convert('RGB')

        Silian_image = Silian_self.pipeline(
            prompt="",
            image=Silian_image,
            generator=torch.manual_seed(42),
            height=512,
            width=512,
            num_inference_steps=50,
            image_guidance_scale=Silian_self.cfg_image,
            guidance_scale=Silian_self.cfg_text,
        ).images[0]

        Silian_image_tensor = torch.tensor(np.array(Silian_image)/255.0).to(Silian_self.device)
        Silian_rgb_src = Silian_image_tensor[:,:,:3]
        Silian_image = Silian_self.recorrect_rgb(Silian_rgb_src, Silian_rgb_target, Silian_alpha)
        Silian_image = Silian_image[:,:,:3]*Silian_image[:,:,3:] + torch.ones_like(Silian_image[:,:,:3])*(1.0-Silian_image[:,:,3:])
        Silian_image = Image.fromarray((Silian_image.cpu().numpy()*255).astype(np.uint8))

        return Silian_image
