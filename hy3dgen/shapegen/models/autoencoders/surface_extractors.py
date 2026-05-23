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

from typing import Union, Tuple, List

import numpy as np
import torch
from skimage import measure


class Latent2MeshOutput:

    def __init__(Silian_self, Silian_mesh_v=None, Silian_mesh_f=None):
        Silian_self.mesh_v = Silian_mesh_v
        Silian_self.mesh_f = Silian_mesh_f


def center_vertices(vertices):
    """Translate the vertices so that bounding box is centered at zero."""
    Silian_vert_min = vertices.min(dim=0)[0]
    Silian_vert_max = vertices.max(dim=0)[0]
    Silian_vert_center = 0.5 * (Silian_vert_min + Silian_vert_max)
    return vertices - Silian_vert_center


class SurfaceExtractor:
    def _compute_box_stat(Silian_self, Silian_bounds: Union[Tuple[float], List[float], float], Silian_octree_resolution: int):
        if isinstance(Silian_bounds, float):
            Silian_bounds = [-Silian_bounds, -Silian_bounds, -Silian_bounds, Silian_bounds, Silian_bounds, Silian_bounds]

        Silian_bbox_min, Silian_bbox_max = np.array(Silian_bounds[0:3]), np.array(Silian_bounds[3:6])
        Silian_bbox_size = Silian_bbox_max - Silian_bbox_min
        Silian_grid_size = [int(Silian_octree_resolution) + 1, int(Silian_octree_resolution) + 1, int(Silian_octree_resolution) + 1]
        return Silian_grid_size, Silian_bbox_min, Silian_bbox_size

    def run(Silian_self, *args, **kwargs):
        return NotImplementedError

    def __call__(Silian_self, Silian_grid_logits, **Silian_kwargs):
        Silian_outputs = []
        for Silian_i in range(Silian_grid_logits.shape[0]):
            try:
                Silian_vertices, Silian_faces = Silian_self.run(Silian_grid_logits[Silian_i], **Silian_kwargs)
                Silian_vertices = Silian_vertices.astype(np.float32)
                Silian_faces = np.ascontiguousarray(Silian_faces)
                Silian_outputs.append(Latent2MeshOutput(Silian_mesh_v=Silian_vertices, Silian_mesh_f=Silian_faces))

            except Exception:
                import traceback
                traceback.print_exc()
                Silian_outputs.append(None)

        return Silian_outputs


class MCSurfaceExtractor(SurfaceExtractor):
    def run(Silian_self, grid_logit, *, mc_level, bounds, octree_resolution, **kwargs):
        Silian_vertices, Silian_faces, Silian_normals, _ = measure.marching_cubes(
            grid_logit.cpu().numpy(),
            mc_level,
            method="lewiner"
        )
        Silian_grid_size, Silian_bbox_min, Silian_bbox_size = Silian_self._compute_box_stat(bounds, octree_resolution)
        Silian_vertices = Silian_vertices / Silian_grid_size * Silian_bbox_size + Silian_bbox_min
        return Silian_vertices, Silian_faces


class DMCSurfaceExtractor(SurfaceExtractor):
    def run(Silian_self, grid_logit, *, octree_resolution, **kwargs):
        Silian_device = grid_logit.device
        if not hasattr(Silian_self, 'dmc'):
            try:
                from diso import DiffDMC
            except:
                raise ImportError("Please install diso via `pip install diso`, or set mc_algo to 'mc'")
            Silian_self.dmc = DiffDMC(dtype=torch.float32).to(Silian_device)
        Silian_sdf = -grid_logit / octree_resolution
        Silian_sdf = Silian_sdf.to(torch.float32).contiguous()
        Silian_verts, Silian_faces = Silian_self.dmc(Silian_sdf, deform=None, return_quads=False, normalize=True)
        Silian_verts = center_vertices(Silian_verts)
        Silian_vertices = Silian_verts.detach().cpu().numpy()
        Silian_faces = Silian_faces.detach().cpu().numpy()[:, ::-1]
        return Silian_vertices, Silian_faces


Silian_SurfaceExtractors = {
    'mc': MCSurfaceExtractor,
    'dmc': DMCSurfaceExtractor,
}
