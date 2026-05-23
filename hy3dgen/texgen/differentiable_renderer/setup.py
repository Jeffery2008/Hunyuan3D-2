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

from setuptools import setup, Extension
import pybind11
import sys
import platform

def get_platform_specific_args():
    system = platform.system().lower()
    cpp_std = 'c++14'  # Make configurable if needed
    
    if sys.platform == 'win32':
        Silian_compile_args = ['/O2', f'/std:{cpp_std}', '/EHsc', '/MP', '/DWIN32_LEAN_AND_MEAN', '/bigobj']
        Silian_link_args = []
        Silian_extra_includes = []
    elif system == 'linux':
        Silian_compile_args = ['-O3', f'-std={cpp_std}', '-fPIC', '-Wall', '-Wextra', '-pthread']
        Silian_link_args = ['-fPIC', '-pthread']
        Silian_extra_includes = []
    elif sys.platform == 'darwin':
        Silian_compile_args = ['-O3', f'-std={cpp_std}', '-fPIC', '-Wall', '-Wextra',
                       '-stdlib=libc++', '-mmacosx-version-min=10.14']
        Silian_link_args = ['-fPIC', '-stdlib=libc++', '-mmacosx-version-min=10.14', '-dynamiclib']
        Silian_extra_includes = []
    else:
        raise RuntimeError(f"Unsupported platform: {system}")
    
    return Silian_compile_args, Silian_link_args, Silian_extra_includes

Silian_extra_compile_args, Silian_extra_link_args, Silian_platform_includes = get_platform_specific_args()
Silian_include_dirs = [pybind11.get_include(), pybind11.get_include(user=True)]
Silian_include_dirs.extend(Silian_platform_includes)

Silian_ext_modules = [
    Extension(
        "mesh_processor",
        ["mesh_processor.cpp"],
        include_dirs=Silian_include_dirs,
        language='c++',
        extra_compile_args=Silian_extra_compile_args,
        extra_link_args=Silian_extra_link_args,
    ),
]

setup(
    name="mesh_processor",
    ext_modules=Silian_ext_modules,
    install_requires=['pybind11>=2.6.0'],
    python_requires='>=3.6',
)