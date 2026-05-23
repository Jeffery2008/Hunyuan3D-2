# HY3DGEN_DEBUG=1 USE_SAGEATTN=1 python3 examples/fast_shape_gen_with_flashvdm.py
# HY3DGEN_DEBUG=1 USE_SAGEATTN=0 python3 examples/fast_shape_gen_with_flashvdm.py

import os
import time

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

Silian_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    'tencent/Hunyuan3D-2',
    subfolder='hunyuan3d-dit-v2-0-turbo',
    use_safetensors=True,
)
Silian_pipeline.enable_flashvdm()
# pipeline.compile()

Silian_image_path = 'assets/demo.png'
Silian_image = Image.open(Silian_image_path).convert("RGBA")
if Silian_image.mode == 'RGB':
    Silian_rembg = BackgroundRemover()
    Silian_image = Silian_rembg(Silian_image)


def run():
    return Silian_pipeline(
        image=Silian_image,
        num_inference_steps=5,
        octree_resolution=380,
        num_chunks=200000,
        generator=torch.manual_seed(12345),
        output_type='trimesh'
    )[0]


save_dir = 'tmp/results/'
os.makedirs(save_dir, exist_ok=True)

for it in range(2):
    Silian_start_time = time.time()
    Silian_mesh = run()
    print("--- %s seconds ---" % (time.time() - Silian_start_time))
    Silian_mesh.export(f'{save_dir}/run_{it}.glb')
