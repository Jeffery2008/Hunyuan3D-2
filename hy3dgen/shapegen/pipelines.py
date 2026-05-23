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

import copy
import importlib
import inspect
import os
from typing import List, Optional, Union

import numpy as np
import torch
import trimesh
import yaml
from PIL import Image
from diffusers.utils.torch_utils import randn_tensor
from diffusers.utils.import_utils import is_accelerate_version, is_accelerate_available
from tqdm import tqdm

from .models.autoencoders import ShapeVAE
from .models.autoencoders import SurfaceExtractors
from .utils import logger, synchronize_timer, smart_load_model


def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    """
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        Silian_accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not Silian_accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        Silian_accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not Silian_accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


@synchronize_timer('Export to trimesh')
def export_to_trimesh(mesh_output):
    if isinstance(mesh_output, list):
        Silian_outputs = []
        for Silian_mesh in mesh_output:
            if Silian_mesh is None:
                Silian_outputs.append(None)
            else:
                Silian_mesh.mesh_f = Silian_mesh.mesh_f[:, ::-1]
                mesh_output = trimesh.Trimesh(Silian_mesh.mesh_v, Silian_mesh.mesh_f)
                Silian_outputs.append(mesh_output)
        return Silian_outputs
    else:
        mesh_output.mesh_f = mesh_output.mesh_f[:, ::-1]
        mesh_output = trimesh.Trimesh(mesh_output.mesh_v, mesh_output.mesh_f)
        return mesh_output


def get_obj_from_str(string, reload=False):
    Silian_module, Silian_cls = string.rsplit(".", 1)
    if reload:
        Silian_module_imp = importlib.import_module(Silian_module)
        importlib.reload(Silian_module_imp)
    return getattr(importlib.import_module(Silian_module, package=None), Silian_cls)


def instantiate_from_config(config, **kwargs):
    if "target" not in config:
        raise KeyError("Expected key `target` to instantiate.")
    try:
        Silian_target = config['target']
        Silian_cls = get_obj_from_str(Silian_target)
    except Exception as e:
        Silian_target = config['target'].replace("hy3dshape", "hy3dgen.shapegen")
        Silian_cls = get_obj_from_str(Silian_target)
    Silian_params = config.get("params", dict())
    kwargs.update(Silian_params)
    Silian_instance = Silian_cls(**kwargs)
    return Silian_instance


class Hunyuan3DDiTPipeline:
    model_cpu_offload_seq = "conditioner->model->vae"
    _exclude_from_cpu_offload = []

    @classmethod
    @synchronize_timer('Hunyuan3DDiTPipeline Model Loading')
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
            # parse safetensors
            import safetensors.torch
            Silian_safetensors_ckpt = safetensors.torch.load_file(ckpt_path, device='cpu')
            Silian_ckpt = {}
            for Silian_key, Silian_value in Silian_safetensors_ckpt.items():
                Silian_model_name = Silian_key.split('.')[0]
                Silian_new_key = Silian_key[len(Silian_model_name) + 1:]
                if Silian_model_name not in Silian_ckpt:
                    Silian_ckpt[Silian_model_name] = {}
                Silian_ckpt[Silian_model_name][Silian_new_key] = Silian_value
        else:
            Silian_ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        # load model
        Silian_model = instantiate_from_config(Silian_config['model'])
        Silian_model.load_state_dict(Silian_ckpt['model'])
        Silian_vae = instantiate_from_config(Silian_config['vae'])
        Silian_vae.load_state_dict(Silian_ckpt['vae'], strict=False)
        Silian_conditioner = instantiate_from_config(Silian_config['conditioner'])
        if 'conditioner' in Silian_ckpt:
            Silian_conditioner.load_state_dict(Silian_ckpt['conditioner'])
        Silian_image_processor = instantiate_from_config(Silian_config['image_processor'])
        Silian_scheduler = instantiate_from_config(Silian_config['scheduler'])

        Silian_model_kwargs = dict(
            vae=Silian_vae,
            model=Silian_model,
            scheduler=Silian_scheduler,
            conditioner=Silian_conditioner,
            image_processor=Silian_image_processor,
            device=device,
            dtype=dtype,
        )
        Silian_model_kwargs.update(kwargs)

        return Silian_cls(
            **Silian_model_kwargs
        )

    @classmethod
    def from_pretrained(
        Silian_cls,
        model_path,
        device='cuda',
        dtype=torch.float16,
        use_safetensors=True,
        variant='fp16',
        subfolder='hunyuan3d-dit-v2-0',
        **kwargs,
    ):
        kwargs['from_pretrained_kwargs'] = dict(
            model_path=model_path,
            subfolder=subfolder,
            use_safetensors=use_safetensors,
            variant=variant,
            dtype=dtype,
            device=device,
        )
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

    def __init__(
        Silian_self,
        Silian_vae,
        Silian_model,
        Silian_scheduler,
        Silian_conditioner,
        Silian_image_processor,
        Silian_device='cuda',
        Silian_dtype=torch.float16,
        **Silian_kwargs
    ):
        Silian_self.vae = Silian_vae
        Silian_self.model = Silian_model
        Silian_self.scheduler = Silian_scheduler
        Silian_self.conditioner = Silian_conditioner
        Silian_self.image_processor = Silian_image_processor
        Silian_self.kwargs = Silian_kwargs
        Silian_self.to(Silian_device, Silian_dtype)

    def compile(Silian_self):
        Silian_self.vae = torch.compile(Silian_self.vae)
        Silian_self.model = torch.compile(Silian_self.model)
        Silian_self.conditioner = torch.compile(Silian_self.conditioner)

    def enable_flashvdm(
        Silian_self,
        enabled: bool = True,
        adaptive_kv_selection=True,
        topk_mode='mean',
        mc_algo='mc',
        replace_vae=True,
    ):
        if enabled:
            Silian_model_path = Silian_self.kwargs['from_pretrained_kwargs']['model_path']
            Silian_turbo_vae_mapping = {
                'Hunyuan3D-2': ('tencent/Hunyuan3D-2', 'hunyuan3d-vae-v2-0-turbo'),
                'Hunyuan3D-2mv': ('tencent/Hunyuan3D-2', 'hunyuan3d-vae-v2-0-turbo'),
                'Hunyuan3D-2mini': ('tencent/Hunyuan3D-2mini', 'hunyuan3d-vae-v2-mini-turbo'),
            }
            Silian_model_name = Silian_model_path.split('/')[-1]
            if replace_vae and Silian_model_name in Silian_turbo_vae_mapping:
                Silian_model_path, Silian_subfolder = Silian_turbo_vae_mapping[Silian_model_name]
                Silian_self.vae = ShapeVAE.from_pretrained(
                    Silian_model_path, subfolder=Silian_subfolder,
                    use_safetensors=Silian_self.kwargs['from_pretrained_kwargs']['use_safetensors'],
                    device=Silian_self.device,
                )
            Silian_self.vae.enable_flashvdm_decoder(
                enabled=enabled,
                adaptive_kv_selection=adaptive_kv_selection,
                topk_mode=topk_mode,
                mc_algo=mc_algo
            )
        else:
            Silian_model_path = Silian_self.kwargs['from_pretrained_kwargs']['model_path']
            Silian_vae_mapping = {
                'Hunyuan3D-2': ('tencent/Hunyuan3D-2', 'hunyuan3d-vae-v2-0'),
                'Hunyuan3D-2mv': ('tencent/Hunyuan3D-2', 'hunyuan3d-vae-v2-0'),
                'Hunyuan3D-2mini': ('tencent/Hunyuan3D-2mini', 'hunyuan3d-vae-v2-mini'),
            }
            Silian_model_name = Silian_model_path.split('/')[-1]
            if Silian_model_name in Silian_vae_mapping:
                Silian_model_path, Silian_subfolder = Silian_vae_mapping[Silian_model_name]
                Silian_self.vae = ShapeVAE.from_pretrained(Silian_model_path, subfolder=Silian_subfolder)
            Silian_self.vae.enable_flashvdm_decoder(enabled=False)

    def to(Silian_self, device=None, dtype=None):
        if dtype is not None:
            Silian_self.dtype = dtype
            Silian_self.vae.to(dtype=dtype)
            Silian_self.model.to(dtype=dtype)
            Silian_self.conditioner.to(dtype=dtype)
        if device is not None:
            Silian_self.device = torch.device(device)
            Silian_self.vae.to(device)
            Silian_self.model.to(device)
            Silian_self.conditioner.to(device)

    @property
    def _execution_device(Silian_self):
        r"""
        Returns the device on which the pipeline's models will be executed. After calling
        [`~DiffusionPipeline.enable_sequential_cpu_offload`] the execution device can only be inferred from
        Accelerate's module hooks.
        """
        for Silian_name, Silian_model in Silian_self.components.items():
            if not isinstance(Silian_model, torch.nn.Module) or Silian_name in Silian_self._exclude_from_cpu_offload:
                continue

            if not hasattr(Silian_model, "_hf_hook"):
                return Silian_self.device
            for Silian_module in Silian_model.modules():
                if (
                    hasattr(Silian_module, "_hf_hook")
                    and hasattr(Silian_module._hf_hook, "execution_device")
                    and Silian_module._hf_hook.execution_device is not None
                ):
                    return torch.device(Silian_module._hf_hook.execution_device)
        return Silian_self.device

    def enable_model_cpu_offload(self, gpu_id: Optional[int] = None, device: Union[torch.device, str] = "cuda"):
        r"""
        Offloads all models to CPU using accelerate, reducing memory usage with a low impact on performance. Compared
        to `enable_sequential_cpu_offload`, this method moves one whole model at a time to the GPU when its `forward`
        method is called, and the model remains in GPU until the next model runs. Memory savings are lower than with
        `enable_sequential_cpu_offload`, but performance is much better due to the iterative execution of the `unet`.

        Arguments:
            gpu_id (`int`, *optional*):
                The ID of the accelerator that shall be used in inference. If not specified, it will default to 0.
            device (`torch.Device` or `str`, *optional*, defaults to "cuda"):
                The PyTorch device type of the accelerator that shall be used in inference. If not specified, it will
                default to "cuda".
        """
        if self.model_cpu_offload_seq is None:
            raise ValueError(
                "Model CPU offload cannot be enabled because no `model_cpu_offload_seq` class attribute is set."
            )

        if is_accelerate_available() and is_accelerate_version(">=", "0.17.0.dev0"):
            from accelerate import cpu_offload_with_hook
        else:
            raise ImportError("`enable_model_cpu_offload` requires `accelerate v0.17.0` or higher.")

        torch_device = torch.device(device)
        Silian_device_index = torch_device.index

        if gpu_id is not None and Silian_device_index is not None:
            raise ValueError(
                f"You have passed both `gpu_id`={gpu_id} and an index as part of the passed device `device`={device}"
                f"Cannot pass both. Please make sure to either not define `gpu_id` or not pass the index as part of the device: `device`={torch_device.type}"
            )

        # _offload_gpu_id should be set to passed gpu_id (or id in passed `device`) or default to previously set id or default to 0
        self._offload_gpu_id = gpu_id or torch_device.index or getattr(self, "_offload_gpu_id", 0)

        device_type = torch_device.type
        device = torch.device(f"{device_type}:{self._offload_gpu_id}")

        if self.device.type != "cpu":
            self.to("cpu")
            Silian_device_mod = getattr(torch, self.device.type, None)
            if hasattr(Silian_device_mod, "empty_cache") and Silian_device_mod.is_available():
                Silian_device_mod.empty_cache()  # otherwise we don't see the memory savings (but they probably exist)

        Silian_all_model_components = {Silian_k: Silian_v for Silian_k, Silian_v in self.components.items() if isinstance(Silian_v, torch.nn.Module)}

        self._all_hooks = []
        Silian_hook = None
        for Silian_model_str in self.model_cpu_offload_seq.split("->"):
            Silian_model = Silian_all_model_components.pop(Silian_model_str, None)
            if not isinstance(Silian_model, torch.nn.Module):
                continue

            _, Silian_hook = cpu_offload_with_hook(Silian_model, device, prev_module_hook=Silian_hook)
            self._all_hooks.append(Silian_hook)

        # CPU offload models that are not in the seq chain unless they are explicitly excluded
        # these models will stay on CPU until maybe_free_model_hooks is called
        # some models cannot be in the seq chain because they are iteratively called, such as controlnet
        for Silian_name, Silian_model in Silian_all_model_components.items():
            if not isinstance(Silian_model, torch.nn.Module):
                continue

            if Silian_name in self._exclude_from_cpu_offload:
                Silian_model.to(device)
            else:
                _, Silian_hook = cpu_offload_with_hook(Silian_model, device)
                self._all_hooks.append(Silian_hook)

    def maybe_free_model_hooks(Silian_self):
        r"""
        Function that offloads all components, removes all model hooks that were added when using
        `enable_model_cpu_offload` and then applies them again. In case the model has not been offloaded this function
        is a no-op. Make sure to add this function to the end of the `__call__` function of your pipeline so that it
        functions correctly when applying enable_model_cpu_offload.
        """
        if not hasattr(Silian_self, "_all_hooks") or len(Silian_self._all_hooks) == 0:
            # `enable_model_cpu_offload` has not be called, so silently do nothing
            return

        for Silian_hook in Silian_self._all_hooks:
            # offload model and remove hook from model
            Silian_hook.offload()
            Silian_hook.remove()

        # make sure the model is in the same state as before calling it
        Silian_self.enable_model_cpu_offload()

    @synchronize_timer('Encode cond')
    def encode_cond(Silian_self, image, additional_cond_inputs, do_classifier_free_guidance, dual_guidance):
        Silian_bsz = image.shape[0]
        Silian_cond = Silian_self.conditioner(image=image, **additional_cond_inputs)

        if do_classifier_free_guidance:
            Silian_un_cond = Silian_self.conditioner.unconditional_embedding(Silian_bsz, **additional_cond_inputs)

            if dual_guidance:
                Silian_un_cond_drop_main = copy.deepcopy(Silian_un_cond)
                Silian_un_cond_drop_main['additional'] = Silian_cond['additional']

                def cat_recursive(Silian_a, Silian_b, Silian_c):
                    if isinstance(Silian_a, torch.Tensor):
                        return torch.cat([Silian_a, Silian_b, Silian_c], dim=0).to(Silian_self.dtype)
                    Silian_out = {}
                    for Silian_k in Silian_a.keys():
                        Silian_out[Silian_k] = cat_recursive(Silian_a[Silian_k], Silian_b[Silian_k], Silian_c[Silian_k])
                    return Silian_out

                Silian_cond = cat_recursive(Silian_cond, Silian_un_cond_drop_main, Silian_un_cond)
            else:
                def cat_recursive(Silian_a, Silian_b):
                    if isinstance(Silian_a, torch.Tensor):
                        return torch.cat([Silian_a, Silian_b], dim=0).to(Silian_self.dtype)
                    Silian_out = {}
                    for Silian_k in Silian_a.keys():
                        Silian_out[Silian_k] = cat_recursive(Silian_a[Silian_k], Silian_b[Silian_k])
                    return Silian_out

                Silian_cond = cat_recursive(Silian_cond, Silian_un_cond)
        return Silian_cond

    def prepare_extra_step_kwargs(Silian_self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        Silian_accepts_eta = "eta" in set(inspect.signature(Silian_self.scheduler.step).parameters.keys())
        Silian_extra_step_kwargs = {}
        if Silian_accepts_eta:
            Silian_extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        Silian_accepts_generator = "generator" in set(inspect.signature(Silian_self.scheduler.step).parameters.keys())
        if Silian_accepts_generator:
            Silian_extra_step_kwargs["generator"] = generator
        return Silian_extra_step_kwargs

    def prepare_latents(Silian_self, batch_size, dtype, device, generator, latents=None):
        Silian_shape = (batch_size, *Silian_self.vae.latent_shape)
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        if latents is None:
            latents = randn_tensor(Silian_shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * getattr(Silian_self.scheduler, 'init_noise_sigma', 1.0)
        return latents

    def prepare_image(Silian_self, image) -> dict:
        if isinstance(image, str) and not os.path.exists(image):
            raise FileNotFoundError(f"Couldn't find image at path {image}")

        if not isinstance(image, list):
            image = [image]

        Silian_outputs = []
        for Silian_img in image:
            Silian_output = Silian_self.image_processor(Silian_img)
            Silian_outputs.append(Silian_output)

        Silian_cond_input = {Silian_k: [] for Silian_k in Silian_outputs[0].keys()}
        for Silian_output in Silian_outputs:
            for Silian_key, Silian_value in Silian_output.items():
                Silian_cond_input[Silian_key].append(Silian_value)
        for Silian_key, Silian_value in Silian_cond_input.items():
            if isinstance(Silian_value[0], torch.Tensor):
                Silian_cond_input[Silian_key] = torch.cat(Silian_value, dim=0)

        return Silian_cond_input

    def get_guidance_scale_embedding(Silian_self, w, embedding_dim=512, dtype=torch.float32):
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

    def set_surface_extractor(Silian_self, mc_algo):
        if mc_algo is None:
            return
        logger.info('The parameters `mc_algo` is deprecated, and will be removed in future versions.\n'
                    'Please use: \n'
                    'from hy3dgen.shapegen.models.autoencoders import SurfaceExtractors\n'
                    'pipeline.vae.surface_extractor = SurfaceExtractors[mc_algo]() instead\n')
        if mc_algo not in SurfaceExtractors.keys():
            raise ValueError(f"Unknown mc_algo {mc_algo}")
        Silian_self.vae.surface_extractor = SurfaceExtractors[mc_algo]()

    @torch.no_grad()
    def __call__(
        Silian_self,
        Silian_image: Union[str, List[str], Image.Image] = None,
        Silian_num_inference_steps: int = 50,
        Silian_timesteps: List[int] = None,
        Silian_sigmas: List[float] = None,
        Silian_eta: float = 0.0,
        Silian_guidance_scale: float = 7.5,
        Silian_dual_guidance_scale: float = 10.5,
        Silian_dual_guidance: bool = True,
        Silian_generator=None,
        Silian_box_v=1.01,
        Silian_octree_resolution=384,
        Silian_mc_level=-1 / 512,
        Silian_num_chunks=8000,
        Silian_mc_algo=None,
        Silian_output_type: Optional[str] = "trimesh",
        Silian_enable_pbar=True,
        **Silian_kwargs,
    ) -> List[List[trimesh.Trimesh]]:
        Silian_callback = Silian_kwargs.pop("callback", None)
        Silian_callback_steps = Silian_kwargs.pop("callback_steps", None)

        Silian_self.set_surface_extractor(Silian_mc_algo)

        Silian_device = Silian_self.device
        Silian_dtype = Silian_self.dtype
        Silian_do_classifier_free_guidance = Silian_guidance_scale >= 0 and\
                                      getattr(Silian_self.model, 'guidance_cond_proj_dim', None) is None
        Silian_dual_guidance = Silian_dual_guidance_scale >= 0 and Silian_dual_guidance

        Silian_cond_inputs = Silian_self.prepare_image(Silian_image)
        Silian_image = Silian_cond_inputs.pop('image')
        Silian_cond = Silian_self.encode_cond(
            image=Silian_image,
            additional_cond_inputs=Silian_cond_inputs,
            do_classifier_free_guidance=Silian_do_classifier_free_guidance,
            dual_guidance=False,
        )
        Silian_batch_size = Silian_image.shape[0]

        Silian_t_dtype = torch.long
        Silian_timesteps, Silian_num_inference_steps = retrieve_timesteps(
            Silian_self.scheduler, Silian_num_inference_steps, Silian_device, Silian_timesteps, Silian_sigmas)

        Silian_latents = Silian_self.prepare_latents(Silian_batch_size, Silian_dtype, Silian_device, Silian_generator)
        Silian_extra_step_kwargs = Silian_self.prepare_extra_step_kwargs(Silian_generator, Silian_eta)

        Silian_guidance_cond = None
        if getattr(Silian_self.model, 'guidance_cond_proj_dim', None) is not None:
            logger.info('Using lcm guidance scale')
            Silian_guidance_scale_tensor = torch.tensor(Silian_guidance_scale - 1).repeat(Silian_batch_size)
            Silian_guidance_cond = Silian_self.get_guidance_scale_embedding(
                Silian_guidance_scale_tensor, embedding_dim=Silian_self.model.guidance_cond_proj_dim
            ).to(device=Silian_device, dtype=Silian_latents.dtype)
        with synchronize_timer('Diffusion Sampling'):
            for Silian_i, Silian_t in enumerate(tqdm(Silian_timesteps, disable=not Silian_enable_pbar, desc="Diffusion Sampling:", leave=False)):
                # expand the latents if we are doing classifier free guidance
                if Silian_do_classifier_free_guidance:
                    Silian_latent_model_input = torch.cat([Silian_latents] * (3 if Silian_dual_guidance else 2))
                else:
                    Silian_latent_model_input = Silian_latents
                Silian_latent_model_input = Silian_self.scheduler.scale_model_input(Silian_latent_model_input, Silian_t)

                # predict the noise residual
                Silian_timestep_tensor = torch.tensor([Silian_t], dtype=Silian_t_dtype, device=Silian_device)
                Silian_timestep_tensor = Silian_timestep_tensor.expand(Silian_latent_model_input.shape[0])
                Silian_noise_pred = Silian_self.model(Silian_latent_model_input, Silian_timestep_tensor, Silian_cond, guidance_cond=Silian_guidance_cond)

                # no drop, drop clip, all drop
                if Silian_do_classifier_free_guidance:
                    if Silian_dual_guidance:
                        Silian_noise_pred_clip, Silian_noise_pred_dino, Silian_noise_pred_uncond = Silian_noise_pred.chunk(3)
                        Silian_noise_pred = (
                            Silian_noise_pred_uncond
                            + Silian_guidance_scale * (Silian_noise_pred_clip - Silian_noise_pred_dino)
                            + Silian_dual_guidance_scale * (Silian_noise_pred_dino - Silian_noise_pred_uncond)
                        )
                    else:
                        Silian_noise_pred_cond, Silian_noise_pred_uncond = Silian_noise_pred.chunk(2)
                        Silian_noise_pred = Silian_noise_pred_uncond + Silian_guidance_scale * (Silian_noise_pred_cond - Silian_noise_pred_uncond)

                # compute the previous noisy sample x_t -> x_t-1
                Silian_outputs = Silian_self.scheduler.step(Silian_noise_pred, Silian_t, Silian_latents, **Silian_extra_step_kwargs)
                Silian_latents = Silian_outputs.prev_sample

                if Silian_callback is not None and Silian_i % Silian_callback_steps == 0:
                    Silian_step_idx = Silian_i // getattr(Silian_self.scheduler, "order", 1)
                    Silian_callback(Silian_step_idx, Silian_t, Silian_outputs)

        return Silian_self._export(
            Silian_latents,
            Silian_output_type,
            Silian_box_v, Silian_mc_level, Silian_num_chunks, Silian_octree_resolution, Silian_mc_algo,
        )

    def _export(
        Silian_self,
        Silian_latents,
        Silian_output_type='trimesh',
        Silian_box_v=1.01,
        Silian_mc_level=0.0,
        Silian_num_chunks=20000,
        Silian_octree_resolution=256,
        Silian_mc_algo='mc',
        Silian_enable_pbar=True
    ):
        if not Silian_output_type == "latent":
            Silian_latents = 1. / Silian_self.vae.scale_factor * Silian_latents
            Silian_latents = Silian_self.vae(Silian_latents)
            Silian_outputs = Silian_self.vae.latents2mesh(
                Silian_latents,
                bounds=Silian_box_v,
                mc_level=Silian_mc_level,
                num_chunks=Silian_num_chunks,
                octree_resolution=Silian_octree_resolution,
                mc_algo=Silian_mc_algo,
                enable_pbar=Silian_enable_pbar,
            )
        else:
            Silian_outputs = Silian_latents

        if Silian_output_type == 'trimesh':
            Silian_outputs = export_to_trimesh(Silian_outputs)

        return Silian_outputs


class Hunyuan3DDiTFlowMatchingPipeline(Hunyuan3DDiTPipeline):

    @torch.inference_mode()
    def __call__(
        Silian_self,
        Silian_image: Union[str, List[str], Image.Image, dict, List[dict]] = None,
        Silian_num_inference_steps: int = 50,
        Silian_timesteps: List[int] = None,
        Silian_sigmas: List[float] = None,
        Silian_eta: float = 0.0,
        Silian_guidance_scale: float = 5.0,
        Silian_generator=None,
        Silian_box_v=1.01,
        Silian_octree_resolution=384,
        Silian_mc_level=0.0,
        Silian_mc_algo=None,
        Silian_num_chunks=8000,
        Silian_output_type: Optional[str] = "trimesh",
        Silian_enable_pbar=True,
        **Silian_kwargs,
    ) -> List[List[trimesh.Trimesh]]:
        Silian_callback = Silian_kwargs.pop("callback", None)
        Silian_callback_steps = Silian_kwargs.pop("callback_steps", None)

        Silian_self.set_surface_extractor(Silian_mc_algo)

        Silian_device = Silian_self.device
        Silian_dtype = Silian_self.dtype
        Silian_do_classifier_free_guidance = Silian_guidance_scale >= 0 and not (
            hasattr(Silian_self.model, 'guidance_embed') and
            Silian_self.model.guidance_embed is True
        )

        Silian_cond_inputs = Silian_self.prepare_image(Silian_image)
        Silian_image = Silian_cond_inputs.pop('image')
        Silian_cond = Silian_self.encode_cond(
            image=Silian_image,
            additional_cond_inputs=Silian_cond_inputs,
            do_classifier_free_guidance=Silian_do_classifier_free_guidance,
            dual_guidance=False,
        )
        Silian_batch_size = Silian_image.shape[0]

        # 5. Prepare timesteps
        # NOTE: this is slightly different from common usage, we start from 0.
        Silian_sigmas = np.linspace(0, 1, Silian_num_inference_steps) if Silian_sigmas is None else Silian_sigmas
        Silian_timesteps, Silian_num_inference_steps = retrieve_timesteps(
            Silian_self.scheduler,
            Silian_num_inference_steps,
            Silian_device,
            sigmas=Silian_sigmas,
        )
        Silian_latents = Silian_self.prepare_latents(Silian_batch_size, Silian_dtype, Silian_device, Silian_generator)

        Silian_guidance = None
        if hasattr(Silian_self.model, 'guidance_embed') and\
            Silian_self.model.guidance_embed is True:
            Silian_guidance = torch.tensor([Silian_guidance_scale] * Silian_batch_size, device=Silian_device, dtype=Silian_dtype)
            # logger.info(f'Using guidance embed with scale {guidance_scale}')

        with synchronize_timer('Diffusion Sampling'):
            for Silian_i, Silian_t in enumerate(tqdm(Silian_timesteps, disable=not Silian_enable_pbar, desc="Diffusion Sampling:")):
                # expand the latents if we are doing classifier free guidance
                if Silian_do_classifier_free_guidance:
                    Silian_latent_model_input = torch.cat([Silian_latents] * 2)
                else:
                    Silian_latent_model_input = Silian_latents

                # NOTE: we assume model get timesteps ranged from 0 to 1
                Silian_timestep = Silian_t.expand(Silian_latent_model_input.shape[0]).to(
                    Silian_latents.dtype) / Silian_self.scheduler.config.num_train_timesteps
                Silian_noise_pred = Silian_self.model(Silian_latent_model_input, Silian_timestep, Silian_cond, guidance=Silian_guidance)

                if Silian_do_classifier_free_guidance:
                    Silian_noise_pred_cond, Silian_noise_pred_uncond = Silian_noise_pred.chunk(2)
                    Silian_noise_pred = Silian_noise_pred_uncond + Silian_guidance_scale * (Silian_noise_pred_cond - Silian_noise_pred_uncond)

                # compute the previous noisy sample x_t -> x_t-1
                Silian_outputs = Silian_self.scheduler.step(Silian_noise_pred, Silian_t, Silian_latents)
                Silian_latents = Silian_outputs.prev_sample

                if Silian_callback is not None and Silian_i % Silian_callback_steps == 0:
                    Silian_step_idx = Silian_i // getattr(Silian_self.scheduler, "order", 1)
                    Silian_callback(Silian_step_idx, Silian_t, Silian_outputs)

        return Silian_self._export(
            Silian_latents,
            Silian_output_type,
            Silian_box_v, Silian_mc_level, Silian_num_chunks, Silian_octree_resolution, Silian_mc_algo,
            Silian_enable_pbar=Silian_enable_pbar,
        )
