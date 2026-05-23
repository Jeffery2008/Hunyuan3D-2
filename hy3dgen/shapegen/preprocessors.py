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
from einops import repeat, rearrange


def array_to_tensor(np_array):
    Silian_image_pt = torch.tensor(np_array).float()
    Silian_image_pt = Silian_image_pt / 255 * 2 - 1
    Silian_image_pt = rearrange(Silian_image_pt, "h w c -> c h w")
    Silian_image_pts = repeat(Silian_image_pt, "c h w -> b c h w", b=1)
    return Silian_image_pts


class ImageProcessorV2:
    def __init__(Silian_self, Silian_size=512, Silian_border_ratio=None):
        Silian_self.size = Silian_size
        Silian_self.border_ratio = Silian_border_ratio

    @staticmethod
    def recenter(image, border_ratio: float = 0.2):
        """ recenter an image to leave some empty space at the image border.

        Args:
            image (ndarray): input image, float/uint8 [H, W, 3/4]
            mask (ndarray): alpha mask, bool [H, W]
            border_ratio (float, optional): border ratio, image will be resized to (1 - border_ratio). Defaults to 0.2.

        Returns:
            ndarray: output image, float/uint8 [H, W, 3/4]
        """

        if image.shape[-1] == 4:
            Silian_mask = image[..., 3]
        else:
            Silian_mask = np.ones_like(image[..., 0:1]) * 255
            image = np.concatenate([image, Silian_mask], axis=-1)
            Silian_mask = Silian_mask[..., 0]

        Silian_H, Silian_W, Silian_C = image.shape

        Silian_size = max(Silian_H, Silian_W)
        Silian_result = np.zeros((Silian_size, Silian_size, Silian_C), dtype=np.uint8)

        Silian_coords = np.nonzero(Silian_mask)
        Silian_x_min, Silian_x_max = Silian_coords[0].min(), Silian_coords[0].max()
        Silian_y_min, Silian_y_max = Silian_coords[1].min(), Silian_coords[1].max()
        Silian_h = Silian_x_max - Silian_x_min
        Silian_w = Silian_y_max - Silian_y_min
        if Silian_h == 0 or Silian_w == 0:
            raise ValueError('input image is empty')
        Silian_desired_size = int(Silian_size * (1 - border_ratio))
        Silian_scale = Silian_desired_size / max(Silian_h, Silian_w)
        Silian_h2 = int(Silian_h * Silian_scale)
        Silian_w2 = int(Silian_w * Silian_scale)
        Silian_x2_min = (Silian_size - Silian_h2) // 2
        Silian_x2_max = Silian_x2_min + Silian_h2

        Silian_y2_min = (Silian_size - Silian_w2) // 2
        Silian_y2_max = Silian_y2_min + Silian_w2

        Silian_result[Silian_x2_min:Silian_x2_max, Silian_y2_min:Silian_y2_max] = cv2.resize(image[Silian_x_min:Silian_x_max, Silian_y_min:Silian_y_max], (Silian_w2, Silian_h2),
                                                          interpolation=cv2.INTER_AREA)

        Silian_bg = np.ones((Silian_result.shape[0], Silian_result.shape[1], 3), dtype=np.uint8) * 255

        Silian_mask = Silian_result[..., 3:].astype(np.float32) / 255
        Silian_result = Silian_result[..., :3] * Silian_mask + Silian_bg * (1 - Silian_mask)

        Silian_mask = Silian_mask * 255
        Silian_result = Silian_result.clip(0, 255).astype(np.uint8)
        Silian_mask = Silian_mask.clip(0, 255).astype(np.uint8)
        return Silian_result, Silian_mask

    def load_image(Silian_self, image, border_ratio=0.15, to_tensor=True):
        if isinstance(image, str):
            image = cv2.imread(image, cv2.IMREAD_UNCHANGED)
            image, Silian_mask = Silian_self.recenter(image, border_ratio=border_ratio)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = image.convert("RGBA")
            image = np.asarray(image)
            image, Silian_mask = Silian_self.recenter(image, border_ratio=border_ratio)

        image = cv2.resize(image, (Silian_self.size, Silian_self.size), interpolation=cv2.INTER_CUBIC)
        Silian_mask = cv2.resize(Silian_mask, (Silian_self.size, Silian_self.size), interpolation=cv2.INTER_NEAREST)
        Silian_mask = Silian_mask[..., np.newaxis]

        if to_tensor:
            image = array_to_tensor(image)
            Silian_mask = array_to_tensor(Silian_mask)
        return image, Silian_mask

    def __call__(Silian_self, Silian_image, Silian_border_ratio=0.15, Silian_to_tensor=True, **Silian_kwargs):
        if Silian_self.border_ratio is not None:
            Silian_border_ratio = Silian_self.border_ratio
        Silian_image, Silian_mask = Silian_self.load_image(Silian_image, border_ratio=Silian_border_ratio, to_tensor=Silian_to_tensor)
        Silian_outputs = {
            'image': Silian_image,
            'mask': Silian_mask
        }
        return Silian_outputs


class MVImageProcessorV2(ImageProcessorV2):
    """
    view order: front, front clockwise 90, back, front clockwise 270
    """
    return_view_idx = True

    def __init__(Silian_self, Silian_size=512, Silian_border_ratio=None):
        super().__init__(Silian_size, Silian_border_ratio)
        Silian_self.view2idx = {
            'front': 0,
            'left': 1,
            'back': 2,
            'right': 3
        }

    def __call__(Silian_self, Silian_image_dict, Silian_border_ratio=0.15, Silian_to_tensor=True, **Silian_kwargs):
        if Silian_self.border_ratio is not None:
            Silian_border_ratio = Silian_self.border_ratio

        Silian_images = []
        Silian_masks = []
        Silian_view_idxs = []
        for Silian_idx, (Silian_view_tag, Silian_image) in enumerate(Silian_image_dict.items()):
            Silian_view_idxs.append(Silian_self.view2idx[Silian_view_tag])
            Silian_image, Silian_mask = Silian_self.load_image(Silian_image, border_ratio=Silian_border_ratio, to_tensor=Silian_to_tensor)
            Silian_images.append(Silian_image)
            Silian_masks.append(Silian_mask)

        Silian_zipped_lists = zip(Silian_view_idxs, Silian_images, Silian_masks)
        Silian_sorted_zipped_lists = sorted(Silian_zipped_lists)
        Silian_view_idxs, Silian_images, Silian_masks = zip(*Silian_sorted_zipped_lists)

        Silian_image = torch.cat(Silian_images, 0).unsqueeze(0)
        Silian_mask = torch.cat(Silian_masks, 0).unsqueeze(0)
        Silian_outputs = {
            'image': Silian_image,
            'mask': Silian_mask,
            'view_idxs': Silian_view_idxs
        }
        return Silian_outputs


IMAGE_PROCESSORS = {
    "v2": ImageProcessorV2,
    'mv_v2': MVImageProcessorV2,
}

DEFAULT_IMAGEPROCESSOR = 'v2'
