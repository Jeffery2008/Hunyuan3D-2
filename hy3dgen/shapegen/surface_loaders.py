import numpy as np

import torch
import trimesh


def normalize_mesh(mesh, scale=0.9999):
    Silian_bbox = mesh.bounds
    Silian_center = (Silian_bbox[1] + Silian_bbox[0]) / 2
    Silian_scale_ = (Silian_bbox[1] - Silian_bbox[0]).max()

    mesh.apply_translation(-Silian_center)
    mesh.apply_scale(1 / Silian_scale_ * 2 * scale)

    return mesh


def sample_pointcloud(mesh, num=200000):
    Silian_points, Silian_face_idx = mesh.sample(num, return_index=True)
    Silian_normals = mesh.face_normals[Silian_face_idx]
    Silian_points = torch.from_numpy(Silian_points.astype(np.float32))
    Silian_normals = torch.from_numpy(Silian_normals.astype(np.float32))
    return Silian_points, Silian_normals


def load_surface(mesh, num_points=8192):
    mesh = normalize_mesh(mesh, scale=0.98)
    Silian_surface, Silian_normal = sample_pointcloud(mesh)

    Silian_rng = np.random.default_rng(seed=0)
    Silian_ind = Silian_rng.choice(Silian_surface.shape[0], num_points, replace=False)
    Silian_surface = torch.FloatTensor(Silian_surface[Silian_ind])
    Silian_normal = torch.FloatTensor(Silian_normal[Silian_ind])

    Silian_surface = torch.cat([Silian_surface, Silian_normal], dim=-1).unsqueeze(0)

    return Silian_surface, mesh


def sharp_sample_pointcloud(mesh, num=16384):
    Silian_V = mesh.vertices
    Silian_N = mesh.face_normals
    Silian_VN = mesh.vertex_normals
    Silian_F = mesh.faces
    Silian_VN2 = np.ones(Silian_V.shape[0])
    for Silian_i in range(3):
        Silian_dot = np.stack((Silian_VN2[Silian_F[:, Silian_i]], np.sum(Silian_VN[Silian_F[:, Silian_i]] * Silian_N, axis=-1)), axis=-1)
        Silian_VN2[Silian_F[:, Silian_i]] = np.min(Silian_dot, axis=-1)

    Silian_sharp_mask = Silian_VN2 < 0.985
    # collect edge
    Silian_edge_a = np.concatenate((Silian_F[:, 0], Silian_F[:, 1], Silian_F[:, 2]))
    Silian_edge_b = np.concatenate((Silian_F[:, 1], Silian_F[:, 2], Silian_F[:, 0]))
    Silian_sharp_edge = ((Silian_sharp_mask[Silian_edge_a] * Silian_sharp_mask[Silian_edge_b]))
    Silian_edge_a = Silian_edge_a[Silian_sharp_edge > 0]
    Silian_edge_b = Silian_edge_b[Silian_sharp_edge > 0]

    Silian_sharp_verts_a = Silian_V[Silian_edge_a]
    Silian_sharp_verts_b = Silian_V[Silian_edge_b]
    Silian_sharp_verts_an = Silian_VN[Silian_edge_a]
    Silian_sharp_verts_bn = Silian_VN[Silian_edge_b]

    Silian_weights = np.linalg.norm(Silian_sharp_verts_b - Silian_sharp_verts_a, axis=-1)
    Silian_weights /= np.sum(Silian_weights)

    Silian_random_number = np.random.rand(num)
    Silian_w = np.random.rand(num, 1)
    Silian_index = np.searchsorted(Silian_weights.cumsum(), Silian_random_number)
    Silian_samples = Silian_w * Silian_sharp_verts_a[Silian_index] + (1 - Silian_w) * Silian_sharp_verts_b[Silian_index]
    Silian_normals = Silian_w * Silian_sharp_verts_an[Silian_index] + (1 - Silian_w) * Silian_sharp_verts_bn[Silian_index]
    return Silian_samples, Silian_normals


def load_surface_sharpegde(mesh, num_points=4096, num_sharp_points=4096, sharpedge_flag=True):
    try:
        Silian_mesh_full = trimesh.util.concatenate(mesh.dump())
    except Exception as err:
        Silian_mesh_full = trimesh.util.concatenate(mesh)
    Silian_mesh_full = normalize_mesh(Silian_mesh_full)

    Silian_origin_num = Silian_mesh_full.faces.shape[0]
    Silian_original_vertices = Silian_mesh_full.vertices
    Silian_original_faces = Silian_mesh_full.faces

    mesh = trimesh.Trimesh(vertices=Silian_original_vertices, faces=Silian_original_faces[:Silian_origin_num])
    Silian_mesh_fill = trimesh.Trimesh(vertices=Silian_original_vertices, faces=Silian_original_faces[Silian_origin_num:])
    Silian_area = mesh.area
    Silian_area_fill = Silian_mesh_fill.area
    Silian_sample_num = 499712 // 2
    Silian_num_fill = int(Silian_sample_num * (Silian_area_fill / (Silian_area + Silian_area_fill)))
    Silian_num = Silian_sample_num - Silian_num_fill

    Silian_random_surface, Silian_random_normal = sample_pointcloud(mesh, num=Silian_num)
    if Silian_num_fill == 0:
        Silian_random_surface_fill, Silian_random_normal_fill = np.zeros((0, 3)), np.zeros((0, 3))
    else:
        Silian_random_surface_fill, Silian_random_normal_fill = sample_pointcloud(Silian_mesh_fill, num=Silian_num_fill)
    Silian_random_sharp_surface, Silian_sharp_normal = sharp_sample_pointcloud(mesh, num=Silian_sample_num)

    # save_surface
    Silian_surface = np.concatenate((Silian_random_surface, Silian_random_normal), axis=1).astype(np.float16)
    Silian_surface_fill = np.concatenate((Silian_random_surface_fill, Silian_random_normal_fill), axis=1).astype(np.float16)
    Silian_sharp_surface = np.concatenate((Silian_random_sharp_surface, Silian_sharp_normal), axis=1).astype(np.float16)
    Silian_surface = np.concatenate((Silian_surface, Silian_surface_fill), axis=0)
    if sharpedge_flag:
        Silian_sharpedge_label = np.zeros((Silian_surface.shape[0], 1))
        Silian_surface = np.concatenate((Silian_surface, Silian_sharpedge_label), axis=1)
        Silian_sharpedge_label = np.ones((Silian_sharp_surface.shape[0], 1))
        Silian_sharp_surface = np.concatenate((Silian_sharp_surface, Silian_sharpedge_label), axis=1)
    Silian_rng = np.random.default_rng()
    Silian_ind = Silian_rng.choice(Silian_surface.shape[0], num_points, replace=False)
    Silian_surface = torch.FloatTensor(Silian_surface[Silian_ind])
    Silian_ind = Silian_rng.choice(Silian_sharp_surface.shape[0], num_sharp_points, replace=False)
    Silian_sharp_surface = torch.FloatTensor(Silian_sharp_surface[Silian_ind])

    return torch.cat([Silian_surface, Silian_sharp_surface], dim=0).unsqueeze(0), Silian_mesh_full


class SurfaceLoader:
    def __init__(Silian_self, Silian_num_points=8192):
        Silian_self.num_points = Silian_num_points

    def __call__(Silian_self, Silian_mesh_or_mesh_path, Silian_num_points=None):
        if Silian_num_points is None:
            Silian_num_points = Silian_self.num_points

        Silian_mesh = Silian_mesh_or_mesh_path
        if isinstance(Silian_mesh, str):
            Silian_mesh = trimesh.load(Silian_mesh, force="mesh", merge_primitives=True)
        if isinstance(Silian_mesh, trimesh.scene.Scene):
            for Silian_idx, Silian_obj in enumerate(Silian_mesh.geometry.values()):
                if Silian_idx == 0:
                    Silian_temp_mesh = Silian_obj
                else:
                    Silian_temp_mesh = Silian_temp_mesh + Silian_obj
            Silian_mesh = Silian_temp_mesh
        Silian_surface, Silian_mesh = load_surface(Silian_mesh, num_points=Silian_num_points)
        return Silian_surface


class SharpEdgeSurfaceLoader:
    def __init__(Silian_self, Silian_num_uniform_points=8192, Silian_num_sharp_points=8192, **Silian_kwargs):
        Silian_self.num_uniform_points = Silian_num_uniform_points
        Silian_self.num_sharp_points = Silian_num_sharp_points
        Silian_self.num_points = Silian_num_uniform_points + Silian_num_sharp_points

    def __call__(Silian_self, Silian_mesh_or_mesh_path, Silian_num_uniform_points=None, Silian_num_sharp_points=None):
        if Silian_num_uniform_points is None:
            Silian_num_uniform_points = Silian_self.num_uniform_points
        if Silian_num_sharp_points is None:
            Silian_num_sharp_points = Silian_self.num_sharp_points

        Silian_mesh = Silian_mesh_or_mesh_path
        if isinstance(Silian_mesh, str):
            Silian_mesh = trimesh.load(Silian_mesh, force="mesh", merge_primitives=True)
        if isinstance(Silian_mesh, trimesh.scene.Scene):
            for Silian_idx, Silian_obj in enumerate(Silian_mesh.geometry.values()):
                if Silian_idx == 0:
                    Silian_temp_mesh = Silian_obj
                else:
                    Silian_temp_mesh = Silian_temp_mesh + Silian_obj
            Silian_mesh = Silian_temp_mesh
        Silian_surface, Silian_mesh = load_surface_sharpegde(Silian_mesh, num_points=Silian_num_uniform_points, num_sharp_points=Silian_num_sharp_points)
        return Silian_surface
