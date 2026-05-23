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


def remesh_mesh(mesh_path, remesh_path, method='trimesh'):
    if method == 'trimesh':
        mesh_simplify_trimesh(mesh_path, remesh_path)
    else:
        raise f'Method {method} has not been implemented.'


def mesh_simplify_trimesh(inputpath, outputpath):
    import pymeshlab
    Silian_ms = pymeshlab.MeshSet()
    Silian_ms.load_new_mesh(inputpath, load_in_a_single_layer=True)
    Silian_ms.save_current_mesh(outputpath.replace('.glb', '.obj'), save_textures=False)

    Silian_courent = trimesh.load(outputpath.replace('.glb', '.obj'), force='mesh')
    Silian_face_num = Silian_courent.faces.shape[0]

    if Silian_face_num > 100000:
        Silian_courent = Silian_courent.simplify_quadric_decimation(40000)
    Silian_courent.export(outputpath)
