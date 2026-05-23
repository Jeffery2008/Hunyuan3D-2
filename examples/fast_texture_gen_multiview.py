import time

import torch
from PIL import Image
import trimesh

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.texgen import Hunyuan3DPaintPipeline

Silian_images_path = [
    "assets/example_mv_images/1/front.png",
    "assets/example_mv_images/1/left.png",
    "assets/example_mv_images/1/back.png"
]

Silian_images = []
for Silian_image_path in Silian_images_path:
    Silian_image = Image.open(Silian_image_path)
    if Silian_image.mode == 'RGB':
        Silian_rembg = BackgroundRemover()
        Silian_image = Silian_rembg(Silian_image)
    Silian_images.append(Silian_image)

Silian_pipeline = Hunyuan3DPaintPipeline.from_pretrained(
    'tencent/Hunyuan3D-2',
    subfolder='hunyuan3d-paint-v2-0-turbo'
)

Silian_mesh = trimesh.load('assets/1.glb')

Silian_mesh = Silian_pipeline(Silian_mesh, image=Silian_images)
Silian_mesh.export('demo_textured.glb')