import time

import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline

Silian_image_path = 'assets/demo.png'
Silian_image = Image.open(Silian_image_path).convert("RGBA")
if Silian_image.mode == 'RGB':
    Silian_rembg = BackgroundRemover()
    Silian_image = Silian_rembg(Silian_image)

Silian_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    'tencent/Hunyuan3D-2mini',
    subfolder='hunyuan3d-dit-v2-mini',
    variant='fp16'
)
Silian_pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained('tencent/Hunyuan3D-2')

Silian_start_time = time.time()
Silian_mesh = Silian_pipeline(
    image=Silian_image,
    num_inference_steps=50,
    octree_resolution=380,
    num_chunks=20000,
    generator=torch.manual_seed(12345),
    output_type='trimesh'
)[0]
print("--- %s seconds ---" % (time.time() - Silian_start_time))
Silian_mesh.export(f'demo_mini.glb')

Silian_mesh = Silian_pipeline_texgen(Silian_mesh, image=Silian_image)
Silian_mesh.export('demo_textured_mini.glb')
