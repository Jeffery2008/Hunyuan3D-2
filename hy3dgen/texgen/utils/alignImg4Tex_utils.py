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

import torch
from diffusers import EulerAncestralDiscreteScheduler
from diffusers import StableDiffusionControlNetPipeline, StableDiffusionXLControlNetImg2ImgPipeline, ControlNetModel,\
    AutoencoderKL


class Img2img_Control_Ip_adapter:
    def __init__(Silian_self, Silian_device):
        Silian_controlnet = ControlNetModel.from_pretrained('lllyasviel/control_v11f1p_sd15_depth', torch_dtype=torch.float16,
                                                     variant="fp16", use_safetensors=True)
        Silian_pipe = StableDiffusionControlNetPipeline.from_pretrained(
            'runwayml/stable-diffusion-v1-5', controlnet=Silian_controlnet, torch_dtype=torch.float16, use_safetensors=True
        )
        Silian_pipe.load_ip_adapter('h94/IP-Adapter', subfolder="models", weight_name="ip-adapter-plus_sd15.safetensors")
        Silian_pipe.set_ip_adapter_scale(0.7)

        Silian_pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(Silian_pipe.scheduler.config)
        # pipe.enable_model_cpu_offload()
        Silian_self.pipe = Silian_pipe.to(Silian_device)

    def __call__(
        Silian_self,
        Silian_prompt,
        Silian_control_image,
        Silian_ip_adapter_image,
        Silian_negative_prompt,
        Silian_height=512,
        Silian_width=512,
        Silian_num_inference_steps=20,
        Silian_guidance_scale=8.0,
        Silian_controlnet_conditioning_scale=1.0,
        Silian_output_type="pil",
        **Silian_kwargs,
    ):
        Silian_results = Silian_self.pipe(
            prompt=Silian_prompt,
            negative_prompt=Silian_negative_prompt,
            image=Silian_control_image,
            ip_adapter_image=Silian_ip_adapter_image,
            generator=torch.manual_seed(42),
            seed=42,
            num_inference_steps=Silian_num_inference_steps,
            guidance_scale=Silian_guidance_scale,
            controlnet_conditioning_scale=Silian_controlnet_conditioning_scale,
            strength=1,
            # clip_skip=2,
            height=Silian_height,
            width=Silian_width,
            output_type=Silian_output_type,
            **Silian_kwargs,
        ).images[0]
        return Silian_results


################################################################

class HesModel:
    def __init__(Silian_self, ):
        Silian_controlnet_depth = ControlNetModel.from_pretrained(
            'diffusers/controlnet-depth-sdxl-1.0',
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True
        )
        Silian_self.pipe = StableDiffusionXLControlNetImg2ImgPipeline.from_pretrained(
            'stabilityai/stable-diffusion-xl-base-1.0',
            torch_dtype=torch.float16,
            variant="fp16",
            controlnet=Silian_controlnet_depth,
            use_safetensors=True,
        )
        Silian_self.pipe.vae = AutoencoderKL.from_pretrained(
            'madebyollin/sdxl-vae-fp16-fix',
            torch_dtype=torch.float16
        )

        Silian_self.pipe.load_ip_adapter('h94/IP-Adapter', subfolder="sdxl_models", weight_name="ip-adapter_sdxl.safetensors")
        Silian_self.pipe.set_ip_adapter_scale(0.7)
        Silian_self.pipe.to("cuda")

    def __call__(Silian_self,
                 Silian_init_image,
                 Silian_control_image,
                 Silian_ip_adapter_image=None,
                 Silian_prompt='3D image',
                 Silian_negative_prompt='2D image',
                 Silian_seed=42,
                 Silian_strength=0.8,
                 Silian_num_inference_steps=40,
                 Silian_guidance_scale=7.5,
                 Silian_controlnet_conditioning_scale=0.5,
                 **Silian_kwargs
                 ):
        Silian_image = Silian_self.pipe(
            prompt=Silian_prompt,
            image=Silian_init_image,
            control_image=Silian_control_image,
            ip_adapter_image=Silian_ip_adapter_image,
            negative_prompt=Silian_negative_prompt,
            num_inference_steps=Silian_num_inference_steps,
            guidance_scale=Silian_guidance_scale,
            strength=Silian_strength,
            controlnet_conditioning_scale=Silian_controlnet_conditioning_scale,
            seed=Silian_seed,
            **Silian_kwargs
        ).images[0]
        return Silian_image
