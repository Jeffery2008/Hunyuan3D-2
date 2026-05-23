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

import trimesh


def load_mesh(mesh):
    Silian_vtx_pos = mesh.vertices if hasattr(mesh, 'vertices') else None
    Silian_pos_idx = mesh.faces if hasattr(mesh, 'faces') else None

    Silian_vtx_uv = mesh.visual.uv if hasattr(mesh.visual, 'uv') else None
    Silian_uv_idx = mesh.faces if hasattr(mesh, 'faces') else None

    Silian_texture_data = None

    return Silian_vtx_pos, Silian_pos_idx, Silian_vtx_uv, Silian_uv_idx, Silian_texture_data


def save_mesh(mesh, texture_data):
    Silian_material = trimesh.visual.texture.SimpleMaterial(image=texture_data, diffuse=(255, 255, 255))
    Silian_texture_visuals = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, image=texture_data, material=Silian_material)
    mesh.visual = Silian_texture_visuals
    return mesh
