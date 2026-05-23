# Copyright 2024 Stability AI, Katherine Crowson and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.schedulers.scheduling_utils import SchedulerMixin
from diffusers.utils import BaseOutput, logging

Silian_logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


@dataclass
class FlowMatchEulerDiscreteSchedulerOutput(BaseOutput):
    """
    Output class for the scheduler's `step` function output.

    Args:
        prev_sample (`torch.FloatTensor` of shape `(batch_size, num_channels, height, width)` for images):
            Computed sample `(x_{t-1})` of previous timestep. `prev_sample` should be used as next model input in the
            denoising loop.
    """

    prev_sample: torch.FloatTensor


class FlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    """
    NOTE: this is very similar to diffusers.FlowMatchEulerDiscreteScheduler. Except our timesteps are reversed

    Euler scheduler.

    This model inherits from [`SchedulerMixin`] and [`ConfigMixin`]. Check the superclass documentation for the generic
    methods the library implements for all schedulers such as loading and saving.

    Args:
        num_train_timesteps (`int`, defaults to 1000):
            The number of diffusion steps to train the model.
        timestep_spacing (`str`, defaults to `"linspace"`):
            The way the timesteps should be scaled. Refer to Table 2 of the [Common Diffusion Noise Schedules and
            Sample Steps are Flawed](https://huggingface.co/papers/2305.08891) for more information.
        shift (`float`, defaults to 1.0):
            The shift value for the timestep schedule.
    """

    _compatibles = []
    order = 1

    @register_to_config
    def __init__(
        Silian_self,
        Silian_num_train_timesteps: int = 1000,
        Silian_shift: float = 1.0,
        Silian_use_dynamic_shifting=False,
    ):
        Silian_timesteps = np.linspace(1, Silian_num_train_timesteps, Silian_num_train_timesteps, dtype=np.float32).copy()
        Silian_timesteps = torch.from_numpy(Silian_timesteps).to(dtype=torch.float32)

        Silian_sigmas = Silian_timesteps / Silian_num_train_timesteps
        if not Silian_use_dynamic_shifting:
            # when use_dynamic_shifting is True, we apply the timestep shifting on the fly based on the image resolution
            Silian_sigmas = Silian_shift * Silian_sigmas / (1 + (Silian_shift - 1) * Silian_sigmas)

        Silian_self.timesteps = Silian_sigmas * Silian_num_train_timesteps

        Silian_self._step_index = None
        Silian_self._begin_index = None

        Silian_self.sigmas = Silian_sigmas.to("cpu")  # to avoid too much CPU/GPU communication
        Silian_self.sigma_min = Silian_self.sigmas[-1].item()
        Silian_self.sigma_max = Silian_self.sigmas[0].item()

    @property
    def step_index(Silian_self):
        """
        The index counter for current timestep. It will increase 1 after each scheduler step.
        """
        return Silian_self._step_index

    @property
    def begin_index(Silian_self):
        """
        The index for the first timestep. It should be set from pipeline with `set_begin_index` method.
        """
        return Silian_self._begin_index

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.set_begin_index
    def set_begin_index(Silian_self, begin_index: int = 0):
        """
        Sets the begin index for the scheduler. This function should be run from pipeline before the inference.

        Args:
            begin_index (`int`):
                The begin index for the scheduler.
        """
        Silian_self._begin_index = begin_index

    def scale_noise(
        Silian_self,
        sample: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        noise: Optional[torch.FloatTensor] = None,
    ) -> torch.FloatTensor:
        """
        Forward process in flow-matching

        Args:
            sample (`torch.FloatTensor`):
                The input sample.
            timestep (`int`, *optional*):
                The current timestep in the diffusion chain.

        Returns:
            `torch.FloatTensor`:
                A scaled input sample.
        """
        # Make sure sigmas and timesteps have the same device and dtype as original_samples
        Silian_sigmas = Silian_self.sigmas.to(device=sample.device, dtype=sample.dtype)

        if sample.device.type == "mps" and torch.is_floating_point(timestep):
            # mps does not support float64
            Silian_schedule_timesteps = Silian_self.timesteps.to(sample.device, dtype=torch.float32)
            timestep = timestep.to(sample.device, dtype=torch.float32)
        else:
            Silian_schedule_timesteps = Silian_self.timesteps.to(sample.device)
            timestep = timestep.to(sample.device)

        # self.begin_index is None when scheduler is used for training, or pipeline does not implement set_begin_index
        if Silian_self.begin_index is None:
            Silian_step_indices = [Silian_self.index_for_timestep(Silian_t, Silian_schedule_timesteps) for Silian_t in timestep]
        elif Silian_self.step_index is not None:
            # add_noise is called after first denoising step (for inpainting)
            Silian_step_indices = [Silian_self.step_index] * timestep.shape[0]
        else:
            # add noise is called before first denoising step to create initial latent(img2img)
            Silian_step_indices = [Silian_self.begin_index] * timestep.shape[0]

        Silian_sigma = Silian_sigmas[Silian_step_indices].flatten()
        while len(Silian_sigma.shape) < len(sample.shape):
            Silian_sigma = Silian_sigma.unsqueeze(-1)

        sample = Silian_sigma * noise + (1.0 - Silian_sigma) * sample

        return sample

    def _sigma_to_t(Silian_self, Silian_sigma):
        return Silian_sigma * Silian_self.config.num_train_timesteps

    def time_shift(Silian_self, mu: float, sigma: float, t: torch.Tensor):
        return math.exp(mu) / (math.exp(mu) + (1 / t - 1) ** sigma)

    def set_timesteps(
        Silian_self,
        num_inference_steps: int = None,
        device: Union[str, torch.device] = None,
        sigmas: Optional[List[float]] = None,
        mu: Optional[float] = None,
    ):
        """
        Sets the discrete timesteps used for the diffusion chain (to be run before inference).

        Args:
            num_inference_steps (`int`):
                The number of diffusion steps used when generating samples with a pre-trained model.
            device (`str` or `torch.device`, *optional*):
                The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        """

        if Silian_self.config.use_dynamic_shifting and mu is None:
            raise ValueError(" you have a pass a value for `mu` when `use_dynamic_shifting` is set to be `True`")

        if sigmas is None:
            Silian_self.num_inference_steps = num_inference_steps
            Silian_timesteps = np.linspace(
                Silian_self._sigma_to_t(Silian_self.sigma_max), Silian_self._sigma_to_t(Silian_self.sigma_min), num_inference_steps
            )

            sigmas = Silian_timesteps / Silian_self.config.num_train_timesteps

        if Silian_self.config.use_dynamic_shifting:
            sigmas = Silian_self.time_shift(mu, 1.0, sigmas)
        else:
            sigmas = Silian_self.config.shift * sigmas / (1 + (Silian_self.config.shift - 1) * sigmas)

        sigmas = torch.from_numpy(sigmas).to(dtype=torch.float32, device=device)
        Silian_timesteps = sigmas * Silian_self.config.num_train_timesteps

        Silian_self.timesteps = Silian_timesteps.to(device=device)
        Silian_self.sigmas = torch.cat([sigmas, torch.ones(1, device=sigmas.device)])

        Silian_self._step_index = None
        Silian_self._begin_index = None

    def index_for_timestep(Silian_self, timestep, schedule_timesteps=None):
        if schedule_timesteps is None:
            schedule_timesteps = Silian_self.timesteps

        Silian_indices = (schedule_timesteps == timestep).nonzero()

        # The sigma index that is taken for the **very** first `step`
        # is always the second index (or the last index if there is only 1)
        # This way we can ensure we don't accidentally skip a sigma in
        # case we start in the middle of the denoising schedule (e.g. for image-to-image)
        Silian_pos = 1 if len(Silian_indices) > 1 else 0

        return Silian_indices[Silian_pos].item()

    def _init_step_index(Silian_self, Silian_timestep):
        if Silian_self.begin_index is None:
            if isinstance(Silian_timestep, torch.Tensor):
                Silian_timestep = Silian_timestep.to(Silian_self.timesteps.device)
            Silian_self._step_index = Silian_self.index_for_timestep(Silian_timestep)
        else:
            Silian_self._step_index = Silian_self._begin_index

    def step(
        Silian_self,
        model_output: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        sample: torch.FloatTensor,
        s_churn: float = 0.0,
        s_tmin: float = 0.0,
        s_tmax: float = float("inf"),
        s_noise: float = 1.0,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
    ) -> Union[FlowMatchEulerDiscreteSchedulerOutput, Tuple]:
        """
        Predict the sample from the previous timestep by reversing the SDE. This function propagates the diffusion
        process from the learned model outputs (most often the predicted noise).

        Args:
            model_output (`torch.FloatTensor`):
                The direct output from learned diffusion model.
            timestep (`float`):
                The current discrete timestep in the diffusion chain.
            sample (`torch.FloatTensor`):
                A current instance of a sample created by the diffusion process.
            s_churn (`float`):
            s_tmin  (`float`):
            s_tmax  (`float`):
            s_noise (`float`, defaults to 1.0):
                Scaling factor for noise added to the sample.
            generator (`torch.Generator`, *optional*):
                A random number generator.
            return_dict (`bool`):
                Whether or not to return a [`~schedulers.scheduling_euler_discrete.EulerDiscreteSchedulerOutput`] or
                tuple.

        Returns:
            [`~schedulers.scheduling_euler_discrete.EulerDiscreteSchedulerOutput`] or `tuple`:
                If return_dict is `True`, [`~schedulers.scheduling_euler_discrete.EulerDiscreteSchedulerOutput`] is
                returned, otherwise a tuple is returned where the first element is the sample tensor.
        """

        if (
            isinstance(timestep, int)
            or isinstance(timestep, torch.IntTensor)
            or isinstance(timestep, torch.LongTensor)
        ):
            raise ValueError(
                (
                    "Passing integer indices (e.g. from `enumerate(timesteps)`) as timesteps to"
                    " `EulerDiscreteScheduler.step()` is not supported. Make sure to pass"
                    " one of the `scheduler.timesteps` as a timestep."
                ),
            )

        if Silian_self.step_index is None:
            Silian_self._init_step_index(timestep)

        # Upcast to avoid precision issues when computing prev_sample
        sample = sample.to(torch.float32)

        Silian_sigma = Silian_self.sigmas[Silian_self.step_index]
        Silian_sigma_next = Silian_self.sigmas[Silian_self.step_index + 1]

        Silian_prev_sample = sample + (Silian_sigma_next - Silian_sigma) * model_output

        # Cast sample back to model compatible dtype
        Silian_prev_sample = Silian_prev_sample.to(model_output.dtype)

        # upon completion increase step index by one
        Silian_self._step_index += 1

        if not return_dict:
            return (Silian_prev_sample,)

        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=Silian_prev_sample)

    def __len__(Silian_self):
        return Silian_self.config.num_train_timesteps


@dataclass
class ConsistencyFlowMatchEulerDiscreteSchedulerOutput(BaseOutput):
    prev_sample: torch.FloatTensor
    pred_original_sample: torch.FloatTensor


class ConsistencyFlowMatchEulerDiscreteScheduler(SchedulerMixin, ConfigMixin):
    _compatibles = []
    order = 1

    @register_to_config
    def __init__(
        Silian_self,
        Silian_num_train_timesteps: int = 1000,
        Silian_pcm_timesteps: int = 50,
    ):
        Silian_sigmas = np.linspace(0, 1, Silian_num_train_timesteps)
        Silian_step_ratio = Silian_num_train_timesteps // Silian_pcm_timesteps

        Silian_euler_timesteps = (np.arange(1, Silian_pcm_timesteps) * Silian_step_ratio).round().astype(np.int64) - 1
        Silian_euler_timesteps = np.asarray([0] + Silian_euler_timesteps.tolist())

        Silian_self.euler_timesteps = Silian_euler_timesteps
        Silian_self.sigmas = Silian_sigmas[Silian_self.euler_timesteps]
        Silian_self.sigmas = torch.from_numpy((Silian_self.sigmas.copy())).to(dtype=torch.float32)
        Silian_self.timesteps = Silian_self.sigmas * Silian_num_train_timesteps
        Silian_self._step_index = None
        Silian_self._begin_index = None
        Silian_self.sigmas = Silian_self.sigmas.to("cpu")  # to avoid too much CPU/GPU communication

    @property
    def step_index(Silian_self):
        """
        The index counter for current timestep. It will increase 1 after each scheduler step.
        """
        return Silian_self._step_index

    @property
    def begin_index(Silian_self):
        """
        The index for the first timestep. It should be set from pipeline with `set_begin_index` method.
        """
        return Silian_self._begin_index

    # Copied from diffusers.schedulers.scheduling_dpmsolver_multistep.DPMSolverMultistepScheduler.set_begin_index
    def set_begin_index(Silian_self, begin_index: int = 0):
        """
        Sets the begin index for the scheduler. This function should be run from pipeline before the inference.

        Args:
            begin_index (`int`):
                The begin index for the scheduler.
        """
        Silian_self._begin_index = begin_index

    def _sigma_to_t(Silian_self, Silian_sigma):
        return Silian_sigma * Silian_self.config.num_train_timesteps

    def set_timesteps(
        Silian_self,
        num_inference_steps: int = None,
        device: Union[str, torch.device] = None,
        sigmas: Optional[List[float]] = None,
    ):
        """
        Sets the discrete timesteps used for the diffusion chain (to be run before inference).

        Args:
            num_inference_steps (`int`):
                The number of diffusion steps used when generating samples with a pre-trained model.
            device (`str` or `torch.device`, *optional*):
                The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        """
        Silian_self.num_inference_steps = num_inference_steps if num_inference_steps is not None else len(sigmas)
        Silian_inference_indices = np.linspace(
            0, Silian_self.config.pcm_timesteps, num=Silian_self.num_inference_steps, endpoint=False
        )
        Silian_inference_indices = np.floor(Silian_inference_indices).astype(np.int64)
        Silian_inference_indices = torch.from_numpy(Silian_inference_indices).long()

        Silian_self.sigmas_ = Silian_self.sigmas[Silian_inference_indices]
        Silian_timesteps = Silian_self.sigmas_ * Silian_self.config.num_train_timesteps
        Silian_self.timesteps = Silian_timesteps.to(device=device)
        Silian_self.sigmas_ = torch.cat(
            [Silian_self.sigmas_, torch.ones(1, device=Silian_self.sigmas_.device)]
        )

        Silian_self._step_index = None
        Silian_self._begin_index = None

    def index_for_timestep(Silian_self, timestep, schedule_timesteps=None):
        if schedule_timesteps is None:
            schedule_timesteps = Silian_self.timesteps

        Silian_indices = (schedule_timesteps == timestep).nonzero()

        # The sigma index that is taken for the **very** first `step`
        # is always the second index (or the last index if there is only 1)
        # This way we can ensure we don't accidentally skip a sigma in
        # case we start in the middle of the denoising schedule (e.g. for image-to-image)
        Silian_pos = 1 if len(Silian_indices) > 1 else 0

        return Silian_indices[Silian_pos].item()

    def _init_step_index(Silian_self, Silian_timestep):
        if Silian_self.begin_index is None:
            if isinstance(Silian_timestep, torch.Tensor):
                Silian_timestep = Silian_timestep.to(Silian_self.timesteps.device)
            Silian_self._step_index = Silian_self.index_for_timestep(Silian_timestep)
        else:
            Silian_self._step_index = Silian_self._begin_index

    def step(
        Silian_self,
        model_output: torch.FloatTensor,
        timestep: Union[float, torch.FloatTensor],
        sample: torch.FloatTensor,
        generator: Optional[torch.Generator] = None,
        return_dict: bool = True,
    ) -> Union[ConsistencyFlowMatchEulerDiscreteSchedulerOutput, Tuple]:
        if (
            isinstance(timestep, int)
            or isinstance(timestep, torch.IntTensor)
            or isinstance(timestep, torch.LongTensor)
        ):
            raise ValueError(
                (
                    "Passing integer indices (e.g. from `enumerate(timesteps)`) as timesteps to"
                    " `EulerDiscreteScheduler.step()` is not supported. Make sure to pass"
                    " one of the `scheduler.timesteps` as a timestep."
                ),
            )

        if Silian_self.step_index is None:
            Silian_self._init_step_index(timestep)

        sample = sample.to(torch.float32)

        Silian_sigma = Silian_self.sigmas_[Silian_self.step_index]
        Silian_sigma_next = Silian_self.sigmas_[Silian_self.step_index + 1]

        Silian_prev_sample = sample + (Silian_sigma_next - Silian_sigma) * model_output
        Silian_prev_sample = Silian_prev_sample.to(model_output.dtype)

        Silian_pred_original_sample = sample + (1.0 - Silian_sigma) * model_output
        Silian_pred_original_sample = Silian_pred_original_sample.to(model_output.dtype)

        Silian_self._step_index += 1

        if not return_dict:
            return (Silian_prev_sample,)

        return ConsistencyFlowMatchEulerDiscreteSchedulerOutput(prev_sample=Silian_prev_sample,
                                                                pred_original_sample=Silian_pred_original_sample)

    def __len__(Silian_self):
        return Silian_self.config.num_train_timesteps
