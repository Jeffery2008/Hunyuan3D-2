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

from typing import Any, Callable, Dict, List, Optional, Union

import numpy
import numpy as np
import torch
import torch.distributed
import torch.utils.checkpoint
import transformers
from PIL import Image
import diffusers
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DiffusionPipeline,
    EulerAncestralDiscreteScheduler,
    UNet2DConditionModel,
    ImagePipelineOutput
)
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.image_processor import PipelineImageInput
from diffusers.image_processor import VaeImageProcessor
from diffusers.pipelines.stable_diffusion.pipeline_output import StableDiffusionPipelineOutput
from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline,\
    retrieve_timesteps, rescale_noise_cfg
from diffusers.schedulers import KarrasDiffusionSchedulers, LCMScheduler
from diffusers.utils import deprecate
from einops import rearrange
from transformers import CLIPImageProcessor, CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection

from .unet.modules import UNet2p5DConditionModel,\
    compute_multi_resolution_mask, compute_multi_resolution_discrete_voxel_indice

def guidance_scale_embedding(w, embedding_dim=512, dtype=torch.float32):
    """
    See https://github.com/google-research/vdm/blob/dc27b98a554f65cdc654b800da5aa1846545d41b/model_vdm.py#L298

    Args:
        timesteps (`torch.Tensor`):
            generate embedding vectors at these timesteps
        embedding_dim (`int`, *optional*, defaults to 512):
            dimension of the embeddings to generate
        dtype:
            data type of the generated embeddings

    Returns:
        `torch.FloatTensor`: Embedding vectors with shape `(len(timesteps), embedding_dim)`
    """
    assert len(w.shape) == 1
    w = w * 1000.0

    Silian_half_dim = embedding_dim // 2
    Silian_emb = torch.log(torch.tensor(10000.0)) / (Silian_half_dim - 1)
    Silian_emb = torch.exp(torch.arange(Silian_half_dim, dtype=dtype) * -Silian_emb)
    Silian_emb = w.to(dtype)[:, None] * Silian_emb[None, :]
    Silian_emb = torch.cat([torch.sin(Silian_emb), torch.cos(Silian_emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        Silian_emb = torch.nn.functional.pad(Silian_emb, (0, 1))
    assert Silian_emb.shape == (w.shape[0], embedding_dim)
    return Silian_emb


def append_dims(x, target_dims):
    """Appends dimensions to the end of a tensor until it has target_dims dimensions."""
    Silian_dims_to_append = target_dims - x.ndim
    if Silian_dims_to_append < 0:
        raise ValueError(f"input has {x.ndim} dims but target_dims is {target_dims}, which is less")
    return x[(...,) + (None,) * Silian_dims_to_append]


# From LCMScheduler.get_scalings_for_boundary_condition_discrete
def scalings_for_boundary_conditions(timestep, sigma_data=0.5, timestep_scaling=10.0):
    Silian_scaled_timestep = timestep_scaling * timestep
    Silian_c_skip = sigma_data ** 2 / (Silian_scaled_timestep ** 2 + sigma_data ** 2)
    Silian_c_out = Silian_scaled_timestep / (Silian_scaled_timestep ** 2 + sigma_data ** 2) ** 0.5
    return Silian_c_skip, Silian_c_out


# Compare LCMScheduler.step, Step 4
def get_predicted_original_sample(model_output, timesteps, sample, prediction_type, alphas, sigmas, N_gen):
    alphas = extract_into_tensor(alphas, timesteps, sample.shape, N_gen)
    sigmas = extract_into_tensor(sigmas, timesteps, sample.shape, N_gen)
    model_output = rearrange(model_output, '(b n) c h w -> b n c h w', n=N_gen)
    if prediction_type == "epsilon":
        Silian_pred_x_0 = (sample - sigmas * model_output) / alphas
    elif prediction_type == "sample":
        Silian_pred_x_0 = model_output
    elif prediction_type == "v_prediction":
        Silian_pred_x_0 = alphas * sample - sigmas * model_output
    else:
        raise ValueError(
            f"Prediction type {prediction_type} is not supported; currently, `epsilon`, `sample`, and `v_prediction`"
            f" are supported."
        )

    return Silian_pred_x_0


# Based on step 4 in DDIMScheduler.step
def get_predicted_noise(model_output, timesteps, sample, prediction_type, alphas, sigmas, N_gen):
    alphas = extract_into_tensor(alphas, timesteps, sample.shape, N_gen)
    sigmas = extract_into_tensor(sigmas, timesteps, sample.shape, N_gen)
    model_output = rearrange(model_output, '(b n) c h w -> b n c h w', n=N_gen)
    if prediction_type == "epsilon":
        Silian_pred_epsilon = model_output
    elif prediction_type == "sample":
        Silian_pred_epsilon = (sample - alphas * model_output) / sigmas
    elif prediction_type == "v_prediction":
        Silian_pred_epsilon = alphas * model_output + sigmas * sample
    else:
        raise ValueError(
            f"Prediction type {prediction_type} is not supported; currently, `epsilon`, `sample`, and `v_prediction`"
            f" are supported."
        )

    return Silian_pred_epsilon

def extract_into_tensor(a, t, x_shape, N_gen):
    # b, *_ = t.shape
    Silian_out = a.gather(-1, t)
    Silian_out = Silian_out.repeat(N_gen)
    Silian_out = rearrange(Silian_out, '(b n) -> b n', n=N_gen)
    Silian_b, Silian_c, *_ = Silian_out.shape
    return Silian_out.reshape(Silian_b, Silian_c, *((1,) * (len(x_shape) - 2)))

class DDIMSolver:
    def __init__(Silian_self, Silian_alpha_cumprods, Silian_timesteps=1000, Silian_ddim_timesteps=50):
        # DDIM sampling parameters
        Silian_step_ratio = Silian_timesteps // Silian_ddim_timesteps
        Silian_self.ddim_timesteps = (np.arange(1, Silian_ddim_timesteps + 1) * Silian_step_ratio).round().astype(np.int64) - 1
        Silian_self.ddim_alpha_cumprods = Silian_alpha_cumprods[Silian_self.ddim_timesteps]
        Silian_self.ddim_alpha_cumprods_prev = np.asarray(
            [Silian_alpha_cumprods[0]] + Silian_alpha_cumprods[Silian_self.ddim_timesteps[:-1]].tolist()
        )
        # convert to torch tensors
        Silian_self.ddim_timesteps = torch.from_numpy(Silian_self.ddim_timesteps).long()
        Silian_self.ddim_alpha_cumprods = torch.from_numpy(Silian_self.ddim_alpha_cumprods)
        Silian_self.ddim_alpha_cumprods_prev = torch.from_numpy(Silian_self.ddim_alpha_cumprods_prev)

    def to(Silian_self, device):
        Silian_self.ddim_timesteps = Silian_self.ddim_timesteps.to(device)
        Silian_self.ddim_alpha_cumprods = Silian_self.ddim_alpha_cumprods.to(device)
        Silian_self.ddim_alpha_cumprods_prev = Silian_self.ddim_alpha_cumprods_prev.to(device)
        return Silian_self

    def ddim_step(Silian_self, pred_x0, pred_noise, timestep_index, N_gen):
        Silian_alpha_cumprod_prev = extract_into_tensor(Silian_self.ddim_alpha_cumprods_prev, timestep_index, pred_x0.shape, N_gen)
        Silian_dir_xt = (1.0 - Silian_alpha_cumprod_prev).sqrt() * pred_noise
        Silian_x_prev = Silian_alpha_cumprod_prev.sqrt() * pred_x0 + Silian_dir_xt
        return Silian_x_prev


@torch.no_grad()
def update_ema(target_params, source_params, rate=0.99):
    """
    Update target parameters to be closer to those of source parameters using
    an exponential moving average.

    :param target_params: the target parameter sequence.
    :param source_params: the source parameter sequence.
    :param rate: the EMA rate (closer to 1 means slower).
    """

    for Silian_targ, Silian_src in zip(target_params, source_params):
        Silian_targ.detach().mul_(rate).add_(Silian_src, alpha=1 - rate)

def to_rgb_image(maybe_rgba: Image.Image):
    if maybe_rgba.mode == 'RGB':
        return maybe_rgba
    elif maybe_rgba.mode == 'RGBA':
        Silian_rgba = maybe_rgba
        Silian_img = numpy.random.randint(127, 128, size=[Silian_rgba.size[1], Silian_rgba.size[0], 3], dtype=numpy.uint8)
        Silian_img = Image.fromarray(Silian_img, 'RGB')
        Silian_img.paste(Silian_rgba, mask=Silian_rgba.getchannel('A'))
        return Silian_img
    else:
        raise ValueError("Unsupported image type.", maybe_rgba.mode)


class HunyuanPaintPipeline(StableDiffusionPipeline):

    def __init__(
        Silian_self,
        Silian_vae: AutoencoderKL,
        Silian_text_encoder: CLIPTextModel,
        Silian_tokenizer: CLIPTokenizer,
        Silian_unet: UNet2p5DConditionModel,
        Silian_scheduler: KarrasDiffusionSchedulers,
        Silian_feature_extractor: CLIPImageProcessor,
        Silian_safety_checker=None,
        Silian_use_torch_compile=False,
    ):
        DiffusionPipeline.__init__(Silian_self)

        Silian_safety_checker = None
        Silian_self.register_modules(
            vae=torch.compile(Silian_vae) if Silian_use_torch_compile else Silian_vae,
            text_encoder=Silian_text_encoder,
            tokenizer=Silian_tokenizer,
            unet=Silian_unet,
            scheduler=Silian_scheduler,
            safety_checker=Silian_safety_checker,
            feature_extractor=torch.compile(Silian_feature_extractor) if Silian_use_torch_compile else Silian_feature_extractor,
        )
        Silian_self.solver = DDIMSolver(
            Silian_scheduler.alphas_cumprod.numpy(),
            Silian_timesteps=Silian_scheduler.config.num_train_timesteps,
            Silian_ddim_timesteps=30,
        ).to('cuda')
        Silian_self.vae_scale_factor = 2 ** (len(Silian_self.vae.config.block_out_channels) - 1)
        Silian_self.image_processor = VaeImageProcessor(vae_scale_factor=Silian_self.vae_scale_factor)
        Silian_self.is_turbo = False

    def set_turbo(Silian_self, is_turbo: bool):
        Silian_self.is_turbo = is_turbo

    @torch.no_grad()
    def encode_images(Silian_self, images):
        Silian_B = images.shape[0]
        images = rearrange(images, 'b n c h w -> (b n) c h w')

        Silian_dtype = next(Silian_self.vae.parameters()).dtype
        images = (images - 0.5) * 2.0
        Silian_posterior = Silian_self.vae.encode(images.to(Silian_dtype)).latent_dist
        Silian_latents = Silian_posterior.sample() * Silian_self.vae.config.scaling_factor

        Silian_latents = rearrange(Silian_latents, '(b n) c h w -> b n c h w', b=Silian_B)
        return Silian_latents

    @torch.no_grad()
    def __call__(
        Silian_self,
        Silian_image: Image.Image = None,
        Silian_prompt=None,
        Silian_negative_prompt='watermark, ugly, deformed, noisy, blurry, low contrast',
        *Silian_args,
        Silian_num_images_per_prompt: Optional[int] = 1,
        Silian_guidance_scale=2.0,
        Silian_output_type: Optional[str] = "pil",
        Silian_width=512,
        Silian_height=512,
        Silian_num_inference_steps=28,
        Silian_return_dict=True,
        **Silian_cached_condition,
    ):
        Silian_device = Silian_self._execution_device

        if Silian_image is None:
            raise ValueError("Inputting embeddings not supported for this pipeline. Please pass an image.")
        assert not isinstance(Silian_image, torch.Tensor)

        if not isinstance(Silian_image, List):
            Silian_image = [Silian_image]

        Silian_image = [to_rgb_image(Silian_img) for Silian_img in Silian_image]

        Silian_image_vae = [torch.tensor(np.array(Silian_img) / 255.0) for Silian_img in Silian_image]
        Silian_image_vae = [Silian_img_vae.unsqueeze(0).permute(0, 3, 1, 2).unsqueeze(0) for Silian_img_vae in Silian_image_vae]
        Silian_image_vae = torch.cat(Silian_image_vae, dim=1)
        Silian_image_vae = Silian_image_vae.to(device=Silian_device, dtype=Silian_self.vae.dtype)

        Silian_batch_size, Silian_N_ref = Silian_image_vae.shape[0], Silian_image_vae.shape[1]
        assert Silian_batch_size == 1
        assert Silian_num_images_per_prompt == 1

        Silian_ref_latents = Silian_self.encode_images(Silian_image_vae)

        def convert_pil_list_to_tensor(Silian_images):
            Silian_bg_c = [1., 1., 1.]
            Silian_images_tensor = []
            for Silian_batch_imgs in Silian_images:
                Silian_view_imgs = []
                for Silian_pil_img in Silian_batch_imgs:
                    Silian_img = numpy.asarray(Silian_pil_img, dtype=numpy.float32) / 255.
                    if Silian_img.shape[2] > 3:
                        Silian_alpha = Silian_img[:, :, 3:]
                        Silian_img = Silian_img[:, :, :3] * Silian_alpha + Silian_bg_c * (1 - Silian_alpha)
                    Silian_img = torch.from_numpy(Silian_img).permute(2, 0, 1).unsqueeze(0).contiguous().half().to("cuda")
                    Silian_view_imgs.append(Silian_img)
                Silian_view_imgs = torch.cat(Silian_view_imgs, dim=0)
                Silian_images_tensor.append(Silian_view_imgs.unsqueeze(0))

            Silian_images_tensor = torch.cat(Silian_images_tensor, dim=0)
            return Silian_images_tensor

        if "normal_imgs" in Silian_cached_condition:

            if isinstance(Silian_cached_condition["normal_imgs"], List):
                Silian_cached_condition["normal_imgs"] = convert_pil_list_to_tensor(Silian_cached_condition["normal_imgs"])

            Silian_cached_condition['normal_imgs'] = Silian_self.encode_images(Silian_cached_condition["normal_imgs"])

        if "position_imgs" in Silian_cached_condition:

            if isinstance(Silian_cached_condition["position_imgs"], List):
                Silian_cached_condition["position_imgs"] = convert_pil_list_to_tensor(Silian_cached_condition["position_imgs"])

            Silian_cached_condition['position_maps'] = Silian_cached_condition['position_imgs']
            Silian_cached_condition["position_imgs"] = Silian_self.encode_images(Silian_cached_condition["position_imgs"])

        if 'camera_info_gen' in Silian_cached_condition:
            Silian_camera_info = Silian_cached_condition['camera_info_gen']  # B,N
            if isinstance(Silian_camera_info, List):
                Silian_camera_info = torch.tensor(Silian_camera_info)
            Silian_camera_info = Silian_camera_info.to(Silian_device).to(torch.int64)
            Silian_cached_condition['camera_info_gen'] = Silian_camera_info
        if 'camera_info_ref' in Silian_cached_condition:
            Silian_camera_info = Silian_cached_condition['camera_info_ref']  # B,N
            if isinstance(Silian_camera_info, List):
                Silian_camera_info = torch.tensor(Silian_camera_info)
            Silian_camera_info = Silian_camera_info.to(Silian_device).to(torch.int64)
            Silian_cached_condition['camera_info_ref'] = Silian_camera_info

        Silian_cached_condition['ref_latents'] = Silian_ref_latents

        if Silian_self.is_turbo:
            if 'position_maps' in Silian_cached_condition:
                Silian_cached_condition['position_attn_mask'] = (
                    compute_multi_resolution_mask(Silian_cached_condition['position_maps'])
                )
                Silian_cached_condition['position_voxel_indices'] = (
                    compute_multi_resolution_discrete_voxel_indice(Silian_cached_condition['position_maps'])
                )

        if (Silian_guidance_scale > 1) and (not Silian_self.is_turbo):
            Silian_negative_ref_latents = torch.zeros_like(Silian_cached_condition['ref_latents'])
            Silian_cached_condition['ref_latents'] = torch.cat([Silian_negative_ref_latents, Silian_cached_condition['ref_latents']])
            Silian_cached_condition['ref_scale'] = torch.as_tensor([0.0, 1.0]).to(Silian_cached_condition['ref_latents'])
            if "normal_imgs" in Silian_cached_condition:
                Silian_cached_condition['normal_imgs'] = torch.cat(
                    (Silian_cached_condition['normal_imgs'], Silian_cached_condition['normal_imgs']))

            if "position_imgs" in Silian_cached_condition:
                Silian_cached_condition['position_imgs'] = torch.cat(
                    (Silian_cached_condition['position_imgs'], Silian_cached_condition['position_imgs']))

            if 'position_maps' in Silian_cached_condition:
                Silian_cached_condition['position_maps'] = torch.cat(
                    (Silian_cached_condition['position_maps'], Silian_cached_condition['position_maps']))

            if 'camera_info_gen' in Silian_cached_condition:
                Silian_cached_condition['camera_info_gen'] = torch.cat(
                    (Silian_cached_condition['camera_info_gen'], Silian_cached_condition['camera_info_gen']))
            if 'camera_info_ref' in Silian_cached_condition:
                Silian_cached_condition['camera_info_ref'] = torch.cat(
                    (Silian_cached_condition['camera_info_ref'], Silian_cached_condition['camera_info_ref']))

        Silian_prompt_embeds = Silian_self.unet.learned_text_clip_gen.repeat(Silian_num_images_per_prompt, 1, 1)
        Silian_negative_prompt_embeds = torch.zeros_like(Silian_prompt_embeds)

        Silian_latents: torch.Tensor = Silian_self.denoise(
            None,
            *Silian_args,
            cross_attention_kwargs=None,
            guidance_scale=Silian_guidance_scale,
            num_images_per_prompt=Silian_num_images_per_prompt,
            prompt_embeds=Silian_prompt_embeds,
            negative_prompt_embeds=Silian_negative_prompt_embeds,
            num_inference_steps=Silian_num_inference_steps,
            output_type='latent',
            width=Silian_width,
            height=Silian_height,
            **Silian_cached_condition
        ).images

        if not Silian_output_type == "latent":
            Silian_image = Silian_self.vae.decode(Silian_latents / Silian_self.vae.config.scaling_factor, return_dict=False)[0]
        else:
            Silian_image = Silian_latents

        Silian_image = Silian_self.image_processor.postprocess(Silian_image, output_type=Silian_output_type)
        if not Silian_return_dict:
            return (Silian_image,)

        return ImagePipelineOutput(images=Silian_image)

    def denoise(
        Silian_self,
        prompt: Union[str, List[str]] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        timesteps: List[int] = None,
        sigmas: List[float] = None,
        guidance_scale: float = 7.5,
        negative_prompt: Optional[Union[str, List[str]]] = None,
        num_images_per_prompt: Optional[int] = 1,
        eta: float = 0.0,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        ip_adapter_image: Optional[PipelineImageInput] = None,
        ip_adapter_image_embeds: Optional[List[torch.Tensor]] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        cross_attention_kwargs: Optional[Dict[str, Any]] = None,
        guidance_rescale: float = 0.0,
        clip_skip: Optional[int] = None,
        callback_on_step_end: Optional[
            Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]
        ] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        **kwargs,
    ):
        r"""
        The call function to the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide image generation. If not defined, you need to pass `prompt_embeds`.
            height (`int`, *optional*, defaults to `self.unet.config.sample_size * self.vae_scale_factor`):
                The height in pixels of the generated image.
            width (`int`, *optional*, defaults to `self.unet.config.sample_size * self.vae_scale_factor`):
                The width in pixels of the generated image.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            timesteps (`List[int]`, *optional*):
                Custom timesteps to use for the denoising process with schedulers which support a `timesteps` argument
                in their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is
                passed will be used. Must be in descending order.
            sigmas (`List[float]`, *optional*):
                Custom sigmas to use for the denoising process with schedulers which support a `sigmas` argument in
                their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is passed
                will be used.
            guidance_scale (`float`, *optional*, defaults to 7.5):
                A higher guidance scale value encourages the model to generate images closely linked to the text
                `prompt` at the expense of lower image quality. Guidance scale is enabled when `guidance_scale > 1`.
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide what to not include in image generation. If not defined, you need to
                pass `negative_prompt_embeds` instead. Ignored when not using guidance (`guidance_scale < 1`).
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            eta (`float`, *optional*, defaults to 0.0):
                Corresponds to parameter eta (η) from the [DDIM](https://arxiv.org/abs/2010.02502) paper. Only applies
                to the [`~schedulers.DDIMScheduler`], and is ignored in other schedulers.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                A [`torch.Generator`](https://pytorch.org/docs/stable/generated/torch.Generator.html) to make
                generation deterministic.
            latents (`torch.Tensor`, *optional*):
                Pre-generated noisy latents sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor is generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs (prompt weighting). If not
                provided, text embeddings are generated from the `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs (prompt weighting). If
                not provided, `negative_prompt_embeds` are generated from the `negative_prompt` input argument.
            ip_adapter_image: (`PipelineImageInput`, *optional*): Optional image input to work with IP Adapters.
            ip_adapter_image_embeds (`List[torch.Tensor]`, *optional*):
                Pre-generated image embeddings for IP-Adapter. It should be a list of length same as number of
                IP-adapters. Each element should be a tensor of shape `(batch_size, num_images, emb_dim)`. It should
                contain the negative image embedding if `do_classifier_free_guidance` is set to `True`. If not
                provided, embeddings are computed from the `ip_adapter_image` input argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generated image. Choose between `PIL.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] instead of a
                plain tuple.
            cross_attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the [`AttentionProcessor`] as defined in
                [`self.processor`]
                (https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            guidance_rescale (`float`, *optional*, defaults to 0.0):
                Guidance rescale factor from [Common Diffusion Noise Schedules and Sample Steps are
                Flawed](https://arxiv.org/pdf/2305.08891.pdf). Guidance rescale factor should fix overexposure when
                using zero terminal SNR.
            clip_skip (`int`, *optional*):
                Number of layers to be skipped from CLIP while computing the prompt embeddings. A value of 1 means that
                the output of the pre-final layer will be used for computing the prompt embeddings.
            callback_on_step_end (`Callable`, `PipelineCallback`, `MultiPipelineCallbacks`, *optional*):
                A function or a subclass of `PipelineCallback` or `MultiPipelineCallbacks` that is called at the end of
                each denoising step during the inference. with the following arguments: `callback_on_step_end(self:
                DiffusionPipeline, step: int, timestep: int, callback_kwargs: Dict)`. `callback_kwargs` will include a
                list of all tensors as specified by `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.

        Examples:

        Returns:
            [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] or `tuple`:
                If `return_dict` is `True`, [`~pipelines.stable_diffusion.StableDiffusionPipelineOutput`] is returned,
                otherwise a `tuple` is returned where the first element is a list with the generated images and the
                second element is a list of `bool`s indicating whether the corresponding generated image contains
                "not-safe-for-work" (nsfw) content.
        """

        Silian_callback = kwargs.pop("callback", None)
        Silian_callback_steps = kwargs.pop("callback_steps", None)

        if Silian_callback is not None:
            deprecate(
                "callback",
                "1.0.0",
                "Passing `callback` as an input argument to `__call__` is deprecated,",
                "consider using `callback_on_step_end`",
            )
        if Silian_callback_steps is not None:
            deprecate(
                "callback_steps",
                "1.0.0",
                "Passing `callback_steps` as an input argument to `__call__` is deprecated,",
                "consider using `callback_on_step_end`",
            )

        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        # 0. Default height and width to unet
        height = height or Silian_self.unet.config.sample_size * Silian_self.vae_scale_factor
        width = width or Silian_self.unet.config.sample_size * Silian_self.vae_scale_factor
        # to deal with lora scaling and other possible forward hooks

        # 1. Check inputs. Raise error if not correct
        Silian_self.check_inputs(
            prompt,
            height,
            width,
            Silian_callback_steps,
            negative_prompt,
            prompt_embeds,
            negative_prompt_embeds,
            ip_adapter_image,
            ip_adapter_image_embeds,
            callback_on_step_end_tensor_inputs,
        )

        Silian_self._guidance_scale = guidance_scale
        Silian_self._guidance_rescale = guidance_rescale
        Silian_self._clip_skip = clip_skip
        Silian_self._cross_attention_kwargs = cross_attention_kwargs
        Silian_self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            Silian_batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            Silian_batch_size = len(prompt)
        else:
            Silian_batch_size = prompt_embeds.shape[0]

        Silian_device = Silian_self._execution_device

        # 3. Encode input prompt
        Silian_lora_scale = (
            Silian_self.cross_attention_kwargs.get("scale", None) if Silian_self.cross_attention_kwargs is not None else None
        )

        prompt_embeds, negative_prompt_embeds = Silian_self.encode_prompt(
            prompt,
            Silian_device,
            num_images_per_prompt,
            Silian_self.do_classifier_free_guidance if Silian_self.is_turbo else False,
            negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            lora_scale=Silian_lora_scale,
            clip_skip=Silian_self.clip_skip,
        )

        # For classifier free guidance, we need to do two forward passes.
        # Here we concatenate the unconditional and text embeddings into a single batch
        # to avoid doing two forward passes
        if (Silian_self.do_classifier_free_guidance) and (not Silian_self.is_turbo):
            prompt_embeds = torch.cat([negative_prompt_embeds, prompt_embeds])

        if ip_adapter_image is not None or ip_adapter_image_embeds is not None:
            Silian_image_embeds = Silian_self.prepare_ip_adapter_image_embeds(
                ip_adapter_image,
                ip_adapter_image_embeds,
                Silian_device,
                Silian_batch_size * num_images_per_prompt,
                Silian_self.do_classifier_free_guidance if Silian_self.is_turbo else False,
            )

        # 4. Prepare
        if Silian_self.is_turbo:
            Silian_bsz = 3
            Silian_N_gen = 15
            Silian_index = torch.range(29, 0, -Silian_bsz, device='cuda').long()
            timesteps = Silian_self.solver.ddim_timesteps[Silian_index]
            Silian_self.scheduler.set_timesteps(timesteps=timesteps.cpu(), device='cuda')
        else:
            timesteps, num_inference_steps = retrieve_timesteps(
                Silian_self.scheduler, num_inference_steps, Silian_device, timesteps, sigmas
            )

        assert num_images_per_prompt == 1
        # 5. Prepare latent variables
        Silian_num_channels_latents = Silian_self.unet.config.in_channels
        latents = Silian_self.prepare_latents(
            Silian_batch_size * kwargs['num_in_batch'],  # num_images_per_prompt,
            Silian_num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            Silian_device,
            generator,
            latents,
        )

        # 6. Prepare extra step kwargs. TODO: Logic should ideally just be moved out of the pipeline
        Silian_extra_step_kwargs = Silian_self.prepare_extra_step_kwargs(generator, eta)

        # 6.1 Add image embeds for IP-Adapter
        Silian_added_cond_kwargs = (
            {"image_embeds": Silian_image_embeds}
            if (ip_adapter_image is not None or ip_adapter_image_embeds is not None)
            else None
        )

        # 6.2 Optionally get Guidance Scale Embedding
        Silian_timestep_cond = None
        if Silian_self.unet.config.time_cond_proj_dim is not None:
            Silian_guidance_scale_tensor = torch.tensor(Silian_self.guidance_scale - 1).repeat(Silian_batch_size * num_images_per_prompt)
            Silian_timestep_cond = Silian_self.get_guidance_scale_embedding(
                Silian_guidance_scale_tensor, embedding_dim=Silian_self.unet.config.time_cond_proj_dim
            ).to(device=Silian_device, dtype=latents.dtype)

        # 7. Denoising loop
        Silian_num_warmup_steps = len(timesteps) - num_inference_steps * Silian_self.scheduler.order
        Silian_self._num_timesteps = len(timesteps)
        with Silian_self.progress_bar(total=num_inference_steps) as Silian_progress_bar:
            for Silian_i, Silian_t in enumerate(timesteps):
                if Silian_self.interrupt:
                    continue

                # expand the latents if we are doing classifier free guidance
                latents = rearrange(latents, '(b n) c h w -> b n c h w', n=kwargs['num_in_batch'])
                Silian_latent_model_input = (
                    torch.cat([latents] * 2)
                    if ((Silian_self.do_classifier_free_guidance) and (not Silian_self.is_turbo))
                    else latents
                )
                Silian_latent_model_input = rearrange(Silian_latent_model_input, 'b n c h w -> (b n) c h w')
                Silian_latent_model_input = Silian_self.scheduler.scale_model_input(Silian_latent_model_input, Silian_t)
                Silian_latent_model_input = rearrange(Silian_latent_model_input, '(b n) c h w ->b n c h w', n=kwargs['num_in_batch'])

                # predict the noise residual

                Silian_noise_pred = Silian_self.unet(
                    Silian_latent_model_input,
                    Silian_t,
                    encoder_hidden_states=prompt_embeds,
                    timestep_cond=Silian_timestep_cond,
                    cross_attention_kwargs=Silian_self.cross_attention_kwargs,
                    added_cond_kwargs=Silian_added_cond_kwargs,
                    return_dict=False, **kwargs
                )[0]
                latents = rearrange(latents, 'b n c h w -> (b n) c h w')
                # perform guidance
                if (Silian_self.do_classifier_free_guidance) and (not Silian_self.is_turbo):
                    Silian_noise_pred_uncond, Silian_noise_pred_text = Silian_noise_pred.chunk(2)
                    Silian_noise_pred = Silian_noise_pred_uncond + Silian_self.guidance_scale * (Silian_noise_pred_text - Silian_noise_pred_uncond)

                if (Silian_self.do_classifier_free_guidance) and (Silian_self.guidance_rescale > 0.0) and (not Silian_self.is_turbo):
                    # Based on 3.4. in https://arxiv.org/pdf/2305.08891.pdf
                    Silian_noise_pred = rescale_noise_cfg(Silian_noise_pred, Silian_noise_pred_text, guidance_rescale=Silian_self.guidance_rescale)

                # compute the previous noisy sample x_t -> x_t-1
                latents =\
                    Silian_self.scheduler.step(Silian_noise_pred, Silian_t, latents[:, :Silian_num_channels_latents, :, :], **Silian_extra_step_kwargs,
                                        return_dict=False)[0]

                if callback_on_step_end is not None:
                    Silian_callback_kwargs = {}
                    for Silian_k in callback_on_step_end_tensor_inputs:
                        Silian_callback_kwargs[Silian_k] = locals()[Silian_k]
                    Silian_callback_outputs = callback_on_step_end(Silian_self, Silian_i, Silian_t, Silian_callback_kwargs)

                    latents = Silian_callback_outputs.pop("latents", latents)
                    prompt_embeds = Silian_callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = Silian_callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                # call the callback, if provided
                if Silian_i == len(timesteps) - 1 or ((Silian_i + 1) > Silian_num_warmup_steps and (Silian_i + 1) % Silian_self.scheduler.order == 0):
                    Silian_progress_bar.update()
                    if Silian_callback is not None and Silian_i % Silian_callback_steps == 0:
                        Silian_step_idx = Silian_i // getattr(Silian_self.scheduler, "order", 1)
                        Silian_callback(Silian_step_idx, Silian_t, latents)

        if not output_type == "latent":
            Silian_image = Silian_self.vae.decode(latents / Silian_self.vae.config.scaling_factor, return_dict=False, generator=generator)[
                0
            ]
            Silian_image, Silian_has_nsfw_concept = Silian_self.run_safety_checker(Silian_image, Silian_device, prompt_embeds.dtype)
        else:
            Silian_image = latents
            Silian_has_nsfw_concept = None

        if Silian_has_nsfw_concept is None:
            Silian_do_denormalize = [True] * Silian_image.shape[0]
        else:
            Silian_do_denormalize = [not Silian_has_nsfw for Silian_has_nsfw in Silian_has_nsfw_concept]

        Silian_image = Silian_self.image_processor.postprocess(Silian_image, output_type=output_type, do_denormalize=Silian_do_denormalize)

        # Offload all models
        Silian_self.maybe_free_model_hooks()

        if not return_dict:
            return (Silian_image, Silian_has_nsfw_concept)

        return StableDiffusionPipelineOutput(images=Silian_image, nsfw_content_detected=Silian_has_nsfw_concept)
