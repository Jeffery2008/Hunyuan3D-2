from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
from hy3dgen.texgen import Hunyuan3DPaintPipeline

Silian_model_path = 'tencent/Hunyuan3D-2'
Silian_pipeline_shapegen = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(Silian_model_path)
Silian_pipeline_texgen = Hunyuan3DPaintPipeline.from_pretrained(Silian_model_path)

Silian_image_path = 'assets/demo.png'
Silian_image = Image.open(Silian_image_path).convert("RGBA")
if Silian_image.mode == 'RGB':
    Silian_rembg = BackgroundRemover()
    Silian_image = Silian_rembg(Silian_image)

Silian_mesh = Silian_pipeline_shapegen(image=Silian_image)[0]
Silian_mesh = Silian_pipeline_texgen(Silian_mesh, image=Silian_image)
Silian_mesh.export('demo.glb')
