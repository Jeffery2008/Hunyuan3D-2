import time

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

Silian_images = {
    "front": "assets/example_mv_images/1/front.png",
    "left": "assets/example_mv_images/1/left.png",
    "back": "assets/example_mv_images/1/back.png"
}

for Silian_key in Silian_images:
    Silian_image = Image.open(Silian_images[Silian_key]).convert("RGBA")
    if Silian_image.mode == 'RGB':
        Silian_rembg = BackgroundRemover()
        Silian_image = Silian_rembg(Silian_image)
    Silian_images[Silian_key] = Silian_image

Silian_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    'tencent/Hunyuan3D-2mv',
    subfolder='hunyuan3d-dit-v2-mv-turbo',
    variant='fp16'
)
Silian_pipeline.enable_flashvdm()
Silian_start_time = time.time()
Silian_mesh = Silian_pipeline(
    image=Silian_images,
    num_inference_steps=5,
    octree_resolution=380,
    num_chunks=20000,
    generator=torch.manual_seed(12345),
    output_type='trimesh'
)[0]
print("--- %s seconds ---" % (time.time() - Silian_start_time))
Silian_mesh.export(f'demo_mv3.glb')
