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
