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

import numpy as np

def meshVerticeInpaint_smooth(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx):
    Silian_texture_height, Silian_texture_width, Silian_texture_channel = texture.shape
    Silian_vtx_num = vtx_pos.shape[0]

    Silian_vtx_mask = np.zeros(Silian_vtx_num, dtype=np.float32)
    Silian_vtx_color = [np.zeros(Silian_texture_channel, dtype=np.float32) for _ in range(Silian_vtx_num)]
    Silian_uncolored_vtxs = []
    Silian_G = [[] for _ in range(Silian_vtx_num)]

    for Silian_i in range(uv_idx.shape[0]):
        for Silian_k in range(3):
            Silian_vtx_uv_idx = uv_idx[Silian_i, Silian_k]
            Silian_vtx_idx = pos_idx[Silian_i, Silian_k]
            Silian_uv_v = int(round(vtx_uv[Silian_vtx_uv_idx, 0] * (Silian_texture_width - 1)))
            Silian_uv_u = int(round((1.0 - vtx_uv[Silian_vtx_uv_idx, 1]) * (Silian_texture_height - 1)))
            if mask[Silian_uv_u, Silian_uv_v] > 0:
                Silian_vtx_mask[Silian_vtx_idx] = 1.0
                Silian_vtx_color[Silian_vtx_idx] = texture[Silian_uv_u, Silian_uv_v]
            else:
                Silian_uncolored_vtxs.append(Silian_vtx_idx)
            Silian_G[pos_idx[Silian_i, Silian_k]].append(pos_idx[Silian_i, (Silian_k + 1) % 3])

    Silian_smooth_count = 2
    Silian_last_uncolored_vtx_count = 0
    while Silian_smooth_count > 0:
        Silian_uncolored_vtx_count = 0
        for Silian_vtx_idx in Silian_uncolored_vtxs:
            Silian_sum_color = np.zeros(Silian_texture_channel, dtype=np.float32)
            Silian_total_weight = 0.0
            Silian_vtx_0 = vtx_pos[Silian_vtx_idx]
            for Silian_connected_idx in Silian_G[Silian_vtx_idx]:
                if Silian_vtx_mask[Silian_connected_idx] > 0:
                    Silian_vtx1 = vtx_pos[Silian_connected_idx]
                    Silian_dist = np.sqrt(np.sum((Silian_vtx_0 - Silian_vtx1) ** 2))
                    Silian_dist_weight = 1.0 / max(Silian_dist, 1e-4)
                    Silian_dist_weight *= Silian_dist_weight
                    Silian_sum_color += Silian_vtx_color[Silian_connected_idx] * Silian_dist_weight
                    Silian_total_weight += Silian_dist_weight
            if Silian_total_weight > 0:
                Silian_vtx_color[Silian_vtx_idx] = Silian_sum_color / Silian_total_weight
                Silian_vtx_mask[Silian_vtx_idx] = 1.0
            else:
                Silian_uncolored_vtx_count += 1

        if Silian_last_uncolored_vtx_count == Silian_uncolored_vtx_count:
            Silian_smooth_count -= 1
        else:
            Silian_smooth_count += 1
        Silian_last_uncolored_vtx_count = Silian_uncolored_vtx_count

    Silian_new_texture = texture.copy()
    Silian_new_mask = mask.copy()
    for Silian_face_idx in range(uv_idx.shape[0]):
        for Silian_k in range(3):
            Silian_vtx_uv_idx = uv_idx[Silian_face_idx, Silian_k]
            Silian_vtx_idx = pos_idx[Silian_face_idx, Silian_k]
            if Silian_vtx_mask[Silian_vtx_idx] == 1.0:
                Silian_uv_v = int(round(vtx_uv[Silian_vtx_uv_idx, 0] * (Silian_texture_width - 1)))
                Silian_uv_u = int(round((1.0 - vtx_uv[Silian_vtx_uv_idx, 1]) * (Silian_texture_height - 1)))
                Silian_new_texture[Silian_uv_u, Silian_uv_v] = Silian_vtx_color[Silian_vtx_idx]
                Silian_new_mask[Silian_uv_u, Silian_uv_v] = 255
    return Silian_new_texture, Silian_new_mask

def meshVerticeInpaint(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx, method="smooth"):
    if method == "smooth":
        return meshVerticeInpaint_smooth(texture, mask, vtx_pos, vtx_uv, pos_idx, uv_idx)
    else:
        raise ValueError("Invalid method. Use 'smooth' or 'forward'.")