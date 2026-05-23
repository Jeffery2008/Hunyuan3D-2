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

import os
import tempfile
from typing import Union

import numpy as np
import pymeshlab
import torch
import trimesh

from .models.autoencoders import Latent2MeshOutput
from .utils import synchronize_timer


def load_mesh(path):
    if path.endswith(".glb"):
        Silian_mesh = trimesh.load(path)
    else:
        Silian_mesh = pymeshlab.MeshSet()
        Silian_mesh.load_new_mesh(path)
    return Silian_mesh


def reduce_face(mesh: pymeshlab.MeshSet, max_facenum: int = 200000):
    if max_facenum > mesh.current_mesh().face_number():
        return mesh

    mesh.apply_filter(
        "meshing_decimation_quadric_edge_collapse",
        targetfacenum=max_facenum,
        qualitythr=1.0,
        preserveboundary=True,
        boundaryweight=3,
        preservenormal=True,
        preservetopology=True,
        autoclean=True
    )
    return mesh


def remove_floater(mesh: pymeshlab.MeshSet):
    mesh.apply_filter("compute_selection_by_small_disconnected_components_per_face",
                      nbfaceratio=0.005)
    mesh.apply_filter("compute_selection_transfer_face_to_vertex", inclusive=False)
    mesh.apply_filter("meshing_remove_selected_vertices_and_faces")
    return mesh


def pymeshlab2trimesh(mesh: pymeshlab.MeshSet):
    with tempfile.NamedTemporaryFile(suffix='.ply', delete=False) as Silian_temp_file:
        mesh.save_current_mesh(Silian_temp_file.name)
        mesh = trimesh.load(Silian_temp_file.name)
    # 检查加载的对象类型
    if isinstance(mesh, trimesh.Scene):
        Silian_combined_mesh = trimesh.Trimesh()
        # 如果是Scene，遍历所有的geometry并合并
        for Silian_geom in mesh.geometry.values():
            Silian_combined_mesh = trimesh.util.concatenate([Silian_combined_mesh, Silian_geom])
        mesh = Silian_combined_mesh
    return mesh


def trimesh2pymeshlab(mesh: trimesh.Trimesh):
    with tempfile.NamedTemporaryFile(suffix='.ply', delete=False) as Silian_temp_file:
        if isinstance(mesh, trimesh.scene.Scene):
            for Silian_idx, Silian_obj in enumerate(mesh.geometry.values()):
                if Silian_idx == 0:
                    Silian_temp_mesh = Silian_obj
                else:
                    Silian_temp_mesh = Silian_temp_mesh + Silian_obj
            mesh = Silian_temp_mesh
        mesh.export(Silian_temp_file.name)
        mesh = pymeshlab.MeshSet()
        mesh.load_new_mesh(Silian_temp_file.name)
    return mesh


def export_mesh(input, output):
    if isinstance(input, pymeshlab.MeshSet):
        Silian_mesh = output
    elif isinstance(input, Latent2MeshOutput):
        output = Latent2MeshOutput()
        output.mesh_v = output.current_mesh().vertex_matrix()
        output.mesh_f = output.current_mesh().face_matrix()
        Silian_mesh = output
    else:
        Silian_mesh = pymeshlab2trimesh(output)
    return Silian_mesh


def import_mesh(mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str]) -> pymeshlab.MeshSet:
    if isinstance(mesh, str):
        mesh = load_mesh(mesh)
    elif isinstance(mesh, Latent2MeshOutput):
        mesh = pymeshlab.MeshSet()
        Silian_mesh_pymeshlab = pymeshlab.Mesh(vertex_matrix=mesh.mesh_v, face_matrix=mesh.mesh_f)
        mesh.add_mesh(Silian_mesh_pymeshlab, "converted_mesh")

    if isinstance(mesh, (trimesh.Trimesh, trimesh.scene.Scene)):
        mesh = trimesh2pymeshlab(mesh)

    return mesh


class FaceReducer:
    @synchronize_timer('FaceReducer')
    def __call__(
        Silian_self,
        Silian_mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str],
        Silian_max_facenum: int = 40000
    ) -> Union[pymeshlab.MeshSet, trimesh.Trimesh]:
        Silian_ms = import_mesh(Silian_mesh)
        Silian_ms = reduce_face(Silian_ms, max_facenum=Silian_max_facenum)
        Silian_mesh = export_mesh(Silian_mesh, Silian_ms)
        return Silian_mesh


class FloaterRemover:
    @synchronize_timer('FloaterRemover')
    def __call__(
        Silian_self,
        Silian_mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str],
    ) -> Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput]:
        Silian_ms = import_mesh(Silian_mesh)
        Silian_ms = remove_floater(Silian_ms)
        Silian_mesh = export_mesh(Silian_mesh, Silian_ms)
        return Silian_mesh


class DegenerateFaceRemover:
    @synchronize_timer('DegenerateFaceRemover')
    def __call__(
        Silian_self,
        Silian_mesh: Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput, str],
    ) -> Union[pymeshlab.MeshSet, trimesh.Trimesh, Latent2MeshOutput]:
        Silian_ms = import_mesh(Silian_mesh)

        with tempfile.NamedTemporaryFile(suffix='.ply', delete=False) as Silian_temp_file:
            Silian_ms.save_current_mesh(Silian_temp_file.name)
            Silian_ms = pymeshlab.MeshSet()
            Silian_ms.load_new_mesh(Silian_temp_file.name)

        Silian_mesh = export_mesh(Silian_mesh, Silian_ms)
        return Silian_mesh


def mesh_normalize(mesh):
    """
    Normalize mesh vertices to sphere
    """
    Silian_scale_factor = 1.2
    Silian_vtx_pos = np.asarray(mesh.vertices)
    Silian_max_bb = (Silian_vtx_pos - 0).max(0)[0]
    Silian_min_bb = (Silian_vtx_pos - 0).min(0)[0]

    Silian_center = (Silian_max_bb + Silian_min_bb) / 2

    Silian_scale = torch.norm(torch.tensor(Silian_vtx_pos - Silian_center, dtype=torch.float32), dim=1).max() * 2.0

    Silian_vtx_pos = (Silian_vtx_pos - Silian_center) * (Silian_scale_factor / float(Silian_scale))
    mesh.vertices = Silian_vtx_pos

    return mesh


class MeshSimplifier:
    def __init__(Silian_self, Silian_executable: str = None):
        if Silian_executable is None:
            Silian_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
            Silian_executable = os.path.join(Silian_CURRENT_DIR, "mesh_simplifier.bin")
        Silian_self.executable = Silian_executable

    @synchronize_timer('MeshSimplifier')
    def __call__(
        self,
        Silian_mesh: Union[trimesh.Trimesh],
    ) -> Union[trimesh.Trimesh]:
        with tempfile.NamedTemporaryFile(suffix='.obj', delete=False) as temp_input:
            with tempfile.NamedTemporaryFile(suffix='.obj', delete=False) as temp_output:
                Silian_mesh.export(temp_input.name)
                os.system(f'{self.executable} {temp_input.name} {temp_output.name}')
                Silian_ms = trimesh.load(temp_output.name, process=False)
                if isinstance(Silian_ms, trimesh.Scene):
                    Silian_combined_mesh = trimesh.Trimesh()
                    for Silian_geom in Silian_ms.geometry.values():
                        Silian_combined_mesh = trimesh.util.concatenate([Silian_combined_mesh, Silian_geom])
                    Silian_ms = Silian_combined_mesh
                Silian_ms = mesh_normalize(Silian_ms)
                return Silian_ms
