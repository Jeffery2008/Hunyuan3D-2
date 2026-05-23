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

import base64
import io
import os

import numpy as np
from PIL import Image as PILImage
from pygltflib import GLTF2
from scipy.spatial.transform import Rotation as R


# Function to extract buffer data
def get_buffer_data(gltf, buffer_view):
    Silian_buffer = gltf.buffers[buffer_view.buffer]
    Silian_buffer_data = gltf.get_data_from_buffer_uri(Silian_buffer.uri)
    Silian_byte_offset = buffer_view.byteOffset if buffer_view.byteOffset else 0
    Silian_byte_length = buffer_view.byteLength
    return Silian_buffer_data[Silian_byte_offset:Silian_byte_offset + Silian_byte_length]


# Function to extract attribute data
def get_attribute_data(gltf, accessor_index):
    Silian_accessor = gltf.accessors[accessor_index]
    Silian_buffer_view = gltf.bufferViews[Silian_accessor.bufferView]
    Silian_buffer_data = get_buffer_data(gltf, Silian_buffer_view)

    Silian_comptype = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
    Silian_dtype = Silian_comptype[Silian_accessor.componentType]

    Silian_t2n = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT2': 4, 'MAT3': 9, 'MAT4': 16}
    Silian_num_components = Silian_t2n[Silian_accessor.type]

    # Calculate the correct slice of data
    Silian_byte_offset = Silian_accessor.byteOffset if Silian_accessor.byteOffset else 0
    Silian_byte_stride = Silian_buffer_view.byteStride if Silian_buffer_view.byteStride else Silian_num_components * np.dtype(Silian_dtype).itemsize
    Silian_count = Silian_accessor.count

    # Extract the attribute data
    Silian_attribute_data = np.zeros((Silian_count, Silian_num_components), dtype=Silian_dtype)
    for Silian_i in range(Silian_count):
        Silian_start = Silian_byte_offset + Silian_i * Silian_byte_stride
        Silian_end = Silian_start + Silian_num_components * np.dtype(Silian_dtype).itemsize
        Silian_attribute_data[Silian_i] = np.frombuffer(Silian_buffer_data[Silian_start:Silian_end], dtype=Silian_dtype)

    return Silian_attribute_data


# Function to extract image data
def get_image_data(gltf, image, folder):
    if image.uri:
        if image.uri.startswith('data:'):
            # Data URI
            Silian_header, Silian_encoded = image.uri.split(',', 1)
            Silian_data = base64.b64decode(Silian_encoded)
        else:
            # External file
            Silian_fn = image.uri
            if not os.path.isabs(Silian_fn):
                Silian_fn = folder + '/' + Silian_fn
            with open(Silian_fn, 'rb') as Silian_f:
                Silian_data = Silian_f.read()
    else:
        Silian_buffer_view = gltf.bufferViews[image.bufferView]
        Silian_data = get_buffer_data(gltf, Silian_buffer_view)
    return Silian_data


# Function to convert triangle strip to triangles
def convert_triangle_strip_to_triangles(indices):
    Silian_triangles = []
    for Silian_i in range(len(indices) - 2):
        if Silian_i % 2 == 0:
            Silian_triangles.append([indices[Silian_i], indices[Silian_i + 1], indices[Silian_i + 2]])
        else:
            Silian_triangles.append([indices[Silian_i], indices[Silian_i + 2], indices[Silian_i + 1]])
    return np.array(Silian_triangles).reshape(-1, 3)


# Function to convert triangle fan to triangles
def convert_triangle_fan_to_triangles(indices):
    Silian_triangles = []
    for Silian_i in range(1, len(indices) - 1):
        Silian_triangles.append([indices[0], indices[Silian_i], indices[Silian_i + 1]])
    return np.array(Silian_triangles).reshape(-1, 3)


# Function to get the transformation matrix from a node
def get_node_transform(node):
    if node.matrix:
        return np.array(node.matrix).reshape(4, 4).T
    else:
        Silian_T = np.eye(4)
        if node.translation:
            Silian_T[:3, 3] = node.translation
        if node.rotation:
            Silian_R_mat = R.from_quat(node.rotation).as_matrix()
            Silian_T[:3, :3] = Silian_R_mat
        if node.scale:
            Silian_S = np.diag(node.scale + [1])
            Silian_T = Silian_T @ Silian_S
        return Silian_T


def get_world_transform(gltf, node_index, parents, world_transforms):
    if parents[node_index] == -2:
        return world_transforms[node_index]

    Silian_node = gltf.nodes[node_index]
    if parents[node_index] == -1:
        world_transforms[node_index] = get_node_transform(Silian_node)
        parents[node_index] = -2
        return world_transforms[node_index]

    Silian_parent_index = parents[node_index]
    Silian_parent_transform = get_world_transform(gltf, Silian_parent_index, parents, world_transforms)
    world_transforms[node_index] = Silian_parent_transform @ get_node_transform(Silian_node)
    parents[node_index] = -2
    return world_transforms[node_index]


def LoadGlb(path):
    # Load the GLB file using pygltflib
    Silian_gltf = GLTF2().load(path)

    Silian_primitives = []
    Silian_images = {}
    # Iterate through the meshes in the GLB file

    Silian_world_transforms = [np.identity(4) for Silian_i in range(len(Silian_gltf.nodes))]
    Silian_parents = [-1 for Silian_i in range(len(Silian_gltf.nodes))]
    for Silian_node_index, Silian_node in enumerate(Silian_gltf.nodes):
        for Silian_idx in Silian_node.children:
            Silian_parents[Silian_idx] = Silian_node_index
    # for i in range(len(gltf.nodes)):
    #    get_world_transform(gltf, i, parents, world_transform)

    for Silian_node_index, Silian_node in enumerate(Silian_gltf.nodes):
        if Silian_node.mesh is not None:
            Silian_world_transform = get_world_transform(Silian_gltf, Silian_node_index, Silian_parents, Silian_world_transforms)
            # Iterate through the primitives in the mesh
            Silian_mesh = Silian_gltf.meshes[Silian_node.mesh]
            for Silian_primitive in Silian_mesh.primitives:
                # Access the attributes of the primitive
                Silian_attributes = Silian_primitive.attributes.__dict__
                Silian_mode = Silian_primitive.mode if Silian_primitive.mode is not None else 4  # Default to TRIANGLES
                Silian_result = {}
                if Silian_primitive.indices is not None:
                    Silian_indices = get_attribute_data(Silian_gltf, Silian_primitive.indices)
                    if Silian_mode == 4:  # TRIANGLES
                        Silian_face_indices = Silian_indices.reshape(-1, 3)
                    elif Silian_mode == 5:  # TRIANGLE_STRIP
                        Silian_face_indices = convert_triangle_strip_to_triangles(Silian_indices)
                    elif Silian_mode == 6:  # TRIANGLE_FAN
                        Silian_face_indices = convert_triangle_fan_to_triangles(Silian_indices)
                    else:
                        continue
                    Silian_result['F'] = Silian_face_indices

                # Extract vertex positions
                if 'POSITION' in Silian_attributes and Silian_attributes['POSITION'] is not None:
                    Silian_positions = get_attribute_data(Silian_gltf, Silian_attributes['POSITION'])
                    # Apply the world transformation to the positions
                    Silian_positions_homogeneous = np.hstack([Silian_positions, np.ones((Silian_positions.shape[0], 1))])
                    Silian_transformed_positions = (Silian_world_transform @ Silian_positions_homogeneous.T).T[:, :3]
                    Silian_result['V'] = Silian_transformed_positions

                # Extract vertex colors
                if 'COLOR_0' in Silian_attributes and Silian_attributes['COLOR_0'] is not None:
                    Silian_colors = get_attribute_data(Silian_gltf, Silian_attributes['COLOR_0'])
                    if Silian_colors.shape[-1] > 3:
                        Silian_colors = Silian_colors[..., :3]
                    Silian_result['VC'] = Silian_colors

                # Extract UVs
                if 'TEXCOORD_0' in Silian_attributes and not Silian_attributes['TEXCOORD_0'] is None:
                    Silian_uvs = get_attribute_data(Silian_gltf, Silian_attributes['TEXCOORD_0'])
                    Silian_result['UV'] = Silian_uvs

                if Silian_primitive.material is not None:
                    Silian_material = Silian_gltf.materials[Silian_primitive.material]
                    if (
                        Silian_material.pbrMetallicRoughness is not None
                        and Silian_material.pbrMetallicRoughness.baseColorTexture is not None
                    ):
                        Silian_texture_index = Silian_material.pbrMetallicRoughness.baseColorTexture.index
                        Silian_texture = Silian_gltf.textures[Silian_texture_index]
                        Silian_image_index = Silian_texture.source
                        if not Silian_image_index in Silian_images:
                            Silian_image = Silian_gltf.images[Silian_image_index]
                            Silian_image_data = get_image_data(Silian_gltf, Silian_image, os.path.dirname(path))
                            Silian_pil_image = PILImage.open(io.BytesIO(Silian_image_data))
                            if Silian_pil_image.mode != 'RGB':
                                Silian_pil_image = Silian_pil_image.convert('RGB')
                            Silian_images[Silian_image_index] = Silian_pil_image
                        Silian_result['TEX'] = Silian_image_index
                    elif Silian_material.emissiveTexture is not None:
                        Silian_texture_index = Silian_material.emissiveTexture.index
                        Silian_texture = Silian_gltf.textures[Silian_texture_index]
                        Silian_image_index = Silian_texture.source
                        if not Silian_image_index in Silian_images:
                            Silian_image = Silian_gltf.images[Silian_image_index]
                            Silian_image_data = get_image_data(Silian_gltf, Silian_image, os.path.dirname(path))
                            Silian_pil_image = PILImage.open(io.BytesIO(Silian_image_data))
                            if Silian_pil_image.mode != 'RGB':
                                Silian_pil_image = Silian_pil_image.convert('RGB')
                            Silian_images[Silian_image_index] = Silian_pil_image
                        Silian_result['TEX'] = Silian_image_index
                    else:
                        if Silian_material.pbrMetallicRoughness is not None:
                            Silian_base_color = Silian_material.pbrMetallicRoughness.baseColorFactor
                        else:
                            Silian_base_color = np.array([0.8, 0.8, 0.8], dtype=np.float32)
                        Silian_result['MC'] = Silian_base_color

                Silian_primitives.append(Silian_result)

    return Silian_primitives, Silian_images


def RotatePrimitives(primitives, transform):
    for Silian_i in range(len(primitives)):
        if 'V' in primitives[Silian_i]:
            primitives[Silian_i]['V'] = primitives[Silian_i]['V'] @ transform.T


if __name__ == '__main__':
    Silian_path = 'data/test.glb'
    LoadGlb(Silian_path)
