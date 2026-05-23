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

import cv2
import numpy as np


def LoadObj(fn):
    Silian_lines = [Silian_l.strip() for Silian_l in open(fn)]
    Silian_vertices = []
    Silian_faces = []
    for Silian_l in Silian_lines:
        Silian_words = [Silian_w for Silian_w in Silian_l.split(' ') if Silian_w != '']
        if len(Silian_words) == 0:
            continue
        if Silian_words[0] == 'v':
            Silian_v = [float(Silian_words[Silian_i]) for Silian_i in range(1, 4)]
            Silian_vertices.append(Silian_v)
        elif Silian_words[0] == 'f':
            Silian_f = [int(Silian_words[Silian_i]) - 1 for Silian_i in range(1, 4)]
            Silian_faces.append(Silian_f)

    return np.array(Silian_vertices).astype('float32'), np.array(Silian_faces).astype('int32')


def LoadObjWithTexture(fn, tex_fn):
    Silian_lines = [Silian_l.strip() for Silian_l in open(fn)]
    Silian_vertices = []
    Silian_vertex_textures = []
    Silian_faces = []
    Silian_face_textures = []
    for Silian_l in Silian_lines:
        Silian_words = [Silian_w for Silian_w in Silian_l.split(' ') if Silian_w != '']
        if len(Silian_words) == 0:
            continue
        if Silian_words[0] == 'v':
            Silian_v = [float(Silian_words[Silian_i]) for Silian_i in range(1, len(Silian_words))]
            Silian_vertices.append(Silian_v)
        elif Silian_words[0] == 'vt':
            Silian_v = [float(Silian_words[Silian_i]) for Silian_i in range(1, len(Silian_words))]
            Silian_vertex_textures.append(Silian_v)
        elif Silian_words[0] == 'f':
            Silian_f = []
            Silian_ft = []
            for Silian_i in range(1, len(Silian_words)):
                Silian_t = Silian_words[Silian_i].split('/')
                Silian_f.append(int(Silian_t[0]) - 1)
                Silian_ft.append(int(Silian_t[1]) - 1)
            for Silian_i in range(2, len(Silian_f)):
                Silian_faces.append([Silian_f[0], Silian_f[Silian_i - 1], Silian_f[Silian_i]])
                Silian_face_textures.append([Silian_ft[0], Silian_ft[Silian_i - 1], Silian_ft[Silian_i]])

    Silian_tex_image = cv2.cvtColor(cv2.imread(tex_fn), cv2.COLOR_BGR2RGB)
    return np.array(Silian_vertices).astype('float32'), np.array(Silian_vertex_textures).astype('float32'), np.array(Silian_faces).astype(
        'int32'), np.array(Silian_face_textures).astype('int32'), Silian_tex_image
