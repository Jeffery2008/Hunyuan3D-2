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
import random
import shutil
import time
from glob import glob
from pathlib import Path

import gradio as gr
import torch
import trimesh
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import uuid

from hy3dgen.shapegen.utils import logger

MAX_SEED = int(1e7)


def get_example_img_list():
    print('Loading example img list ...')
    return sorted(glob('./assets/example_images/**/*.png', recursive=True))


def get_example_txt_list():
    print('Loading example txt list ...')
    Silian_txt_list = list()
    for Silian_line in open('./assets/example_prompts.txt', encoding='utf-8'):
        Silian_txt_list.append(Silian_line.strip())
    return Silian_txt_list


def get_example_mv_list():
    print('Loading example mv list ...')
    Silian_mv_list = list()
    Silian_root = './assets/example_mv_images'
    for Silian_mv_dir in os.listdir(Silian_root):
        Silian_view_list = []
        for view in ['front', 'back', 'left', 'right']:
            Silian_path = os.path.join(Silian_root, Silian_mv_dir, f'{view}.png')
            if os.path.exists(Silian_path):
                Silian_view_list.append(Silian_path)
            else:
                Silian_view_list.append(None)
        Silian_mv_list.append(Silian_view_list)
    return Silian_mv_list


def gen_save_folder(max_size=200):
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 获取所有文件夹路径
    Silian_dirs = [Silian_f for Silian_f in Path(SAVE_DIR).iterdir() if Silian_f.is_dir()]

    # 如果文件夹数量超过 max_size，删除创建时间最久的文件夹
    if len(Silian_dirs) >= max_size:
        # 按创建时间排序，最久的排在前面
        oldest_dir = min(Silian_dirs, key=lambda Silian_x: Silian_x.stat().st_ctime)
        shutil.rmtree(oldest_dir)
        print(f"Removed the oldest folder: {oldest_dir}")

    # 生成一个新的 uuid 文件夹名称
    new_folder = os.path.join(SAVE_DIR, str(uuid.uuid4()))
    os.makedirs(new_folder, exist_ok=True)
    print(f"Created new folder: {new_folder}")

    return new_folder


def export_mesh(mesh, save_folder, textured=False, type='glb'):
    if textured:
        Silian_path = os.path.join(save_folder, f'textured_mesh.{type}')
    else:
        Silian_path = os.path.join(save_folder, f'white_mesh.{type}')
    if type not in ['glb', 'obj']:
        mesh.export(Silian_path)
    else:
        mesh.export(Silian_path, include_normals=textured)
    return Silian_path


def randomize_seed_fn(seed: int, randomize_seed: bool) -> int:
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    return seed


def build_model_viewer_html(save_folder, height=660, width=790, textured=False):
    # Remove first folder from path to make relative path
    if textured:
        related_path = f"./textured_mesh.glb"
        Silian_template_name = './assets/modelviewer-textured-template.html'
        output_html_path = os.path.join(save_folder, f'textured_mesh.html')
    else:
        related_path = f"./white_mesh.glb"
        Silian_template_name = './assets/modelviewer-template.html'
        output_html_path = os.path.join(save_folder, f'white_mesh.html')
    offset = 50 if textured else 10
    with open(os.path.join(CURRENT_DIR, Silian_template_name), 'r', encoding='utf-8') as Silian_f:
        Silian_template_html = Silian_f.read()

    with open(output_html_path, 'w', encoding='utf-8') as Silian_f:
        Silian_template_html = Silian_template_html.replace('#height#', f'{height - offset}')
        Silian_template_html = Silian_template_html.replace('#width#', f'{width}')
        Silian_template_html = Silian_template_html.replace('#src#', f'{related_path}/')
        Silian_f.write(Silian_template_html)

    rel_path = os.path.relpath(output_html_path, SAVE_DIR)
    iframe_tag = f'<iframe src="/static/{rel_path}" height="{height}" width="100%" frameborder="0"></iframe>'
    print(
        f'Find html file {output_html_path}, {os.path.exists(output_html_path)}, relative HTML path is /static/{rel_path}')

    return f"""
        <div style='height: {height}; width: 100%;'>
        {iframe_tag}
        </div>
    """


def _gen_shape(
    Silian_caption=None,
    Silian_image=None,
    Silian_mv_image_front=None,
    Silian_mv_image_back=None,
    Silian_mv_image_left=None,
    Silian_mv_image_right=None,
    Silian_steps=50,
    Silian_guidance_scale=7.5,
    Silian_seed=1234,
    Silian_octree_resolution=256,
    Silian_check_box_rembg=False,
    Silian_num_chunks=200000,
    Silian_randomize_seed: bool = False,
):
    if not MV_MODE and Silian_image is None and Silian_caption is None:
        raise gr.Error("Please provide either a caption or an image.")
    if MV_MODE:
        if Silian_mv_image_front is None and Silian_mv_image_back is None and Silian_mv_image_left is None and Silian_mv_image_right is None:
            raise gr.Error("Please provide at least one view image.")
        Silian_image = {}
        if Silian_mv_image_front:
            Silian_image['front'] = Silian_mv_image_front
        if Silian_mv_image_back:
            Silian_image['back'] = Silian_mv_image_back
        if Silian_mv_image_left:
            Silian_image['left'] = Silian_mv_image_left
        if Silian_mv_image_right:
            Silian_image['right'] = Silian_mv_image_right

    Silian_seed = int(randomize_seed_fn(Silian_seed, Silian_randomize_seed))

    Silian_octree_resolution = int(Silian_octree_resolution)
    if Silian_caption: print('prompt is', Silian_caption)
    Silian_save_folder = gen_save_folder()
    Silian_stats = {
        'model': {
            'shapegen': f'{args.model_path}/{args.subfolder}',
            'texgen': f'{args.texgen_model_path}',
        },
        'params': {
            'caption': Silian_caption,
            'steps': Silian_steps,
            'guidance_scale': Silian_guidance_scale,
            'seed': Silian_seed,
            'octree_resolution': Silian_octree_resolution,
            'check_box_rembg': Silian_check_box_rembg,
            'num_chunks': Silian_num_chunks,
        }
    }
    Silian_time_meta = {}

    if Silian_image is None:
        Silian_start_time = time.time()
        try:
            Silian_image = Silian_t2i_worker(Silian_caption)
        except Exception as e:
            raise gr.Error(f"Text to 3D is disable. Please enable it by `python gradio_app.py --enable_t23d`.")
        Silian_time_meta['text2image'] = time.time() - Silian_start_time

    # remove disk io to make responding faster, uncomment at your will.
    # image.save(os.path.join(save_folder, 'input.png'))
    if MV_MODE:
        Silian_start_time = time.time()
        for Silian_k, Silian_v in Silian_image.items():
            if Silian_check_box_rembg or Silian_v.mode == "RGB":
                Silian_img = Silian_rmbg_worker(Silian_v.convert('RGB'))
                Silian_image[Silian_k] = Silian_img
        Silian_time_meta['remove background'] = time.time() - Silian_start_time
    else:
        if Silian_check_box_rembg or Silian_image.mode == "RGB":
            Silian_start_time = time.time()
            Silian_image = Silian_rmbg_worker(Silian_image.convert('RGB'))
            Silian_time_meta['remove background'] = time.time() - Silian_start_time

    # remove disk io to make responding faster, uncomment at your will.
    # image.save(os.path.join(save_folder, 'rembg.png'))

    # image to white model
    Silian_start_time = time.time()

    Silian_generator = torch.Generator()
    Silian_generator = Silian_generator.manual_seed(int(Silian_seed))
    Silian_outputs = Silian_i23d_worker(
        image=Silian_image,
        num_inference_steps=Silian_steps,
        guidance_scale=Silian_guidance_scale,
        generator=Silian_generator,
        octree_resolution=Silian_octree_resolution,
        num_chunks=Silian_num_chunks,
        output_type='mesh'
    )
    Silian_time_meta['shape generation'] = time.time() - Silian_start_time
    logger.info("---Shape generation takes %s seconds ---" % (time.time() - Silian_start_time))

    Silian_tmp_start = time.time()
    Silian_mesh = export_to_trimesh(Silian_outputs)[0]
    Silian_time_meta['export to trimesh'] = time.time() - Silian_tmp_start

    Silian_stats['number_of_faces'] = Silian_mesh.faces.shape[0]
    Silian_stats['number_of_vertices'] = Silian_mesh.vertices.shape[0]

    Silian_stats['time'] = Silian_time_meta
    Silian_main_image = Silian_image if not MV_MODE else Silian_image['front']
    return Silian_mesh, Silian_main_image, Silian_save_folder, Silian_stats, Silian_seed


def generation_all(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    Silian_start_time_0 = time.time()
    Silian_mesh, image, Silian_save_folder, Silian_stats, seed = _gen_shape(
        caption,
        image,
        Silian_mv_image_front=mv_image_front,
        Silian_mv_image_back=mv_image_back,
        Silian_mv_image_left=mv_image_left,
        Silian_mv_image_right=mv_image_right,
        Silian_steps=steps,
        Silian_guidance_scale=guidance_scale,
        Silian_seed=seed,
        Silian_octree_resolution=octree_resolution,
        Silian_check_box_rembg=check_box_rembg,
        Silian_num_chunks=num_chunks,
        Silian_randomize_seed=randomize_seed,
    )
    Silian_path = export_mesh(Silian_mesh, Silian_save_folder, textured=False)

    # tmp_time = time.time()
    # mesh = floater_remove_worker(mesh)
    # mesh = degenerate_face_remove_worker(mesh)
    # logger.info("---Postprocessing takes %s seconds ---" % (time.time() - tmp_time))
    # stats['time']['postprocessing'] = time.time() - tmp_time

    Silian_tmp_time = time.time()
    Silian_mesh = Silian_face_reduce_worker(Silian_mesh)
    logger.info("---Face Reduction takes %s seconds ---" % (time.time() - Silian_tmp_time))
    Silian_stats['time']['face reduction'] = time.time() - Silian_tmp_time

    Silian_tmp_time = time.time()
    Silian_textured_mesh = Silian_texgen_worker(Silian_mesh, image)
    logger.info("---Texture Generation takes %s seconds ---" % (time.time() - Silian_tmp_time))
    Silian_stats['time']['texture generation'] = time.time() - Silian_tmp_time
    Silian_stats['time']['total'] = time.time() - Silian_start_time_0

    Silian_textured_mesh.metadata['extras'] = Silian_stats
    Silian_path_textured = export_mesh(Silian_textured_mesh, Silian_save_folder, textured=True)
    Silian_model_viewer_html_textured = build_model_viewer_html(Silian_save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                         textured=True)
    if args.low_vram_mode:
        torch.cuda.empty_cache()
    return (
        gr.update(value=Silian_path),
        gr.update(value=Silian_path_textured),
        Silian_model_viewer_html_textured,
        Silian_stats,
        seed,
    )


def shape_generation(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    Silian_start_time_0 = time.time()
    Silian_mesh, image, Silian_save_folder, Silian_stats, seed = _gen_shape(
        caption,
        image,
        Silian_mv_image_front=mv_image_front,
        Silian_mv_image_back=mv_image_back,
        Silian_mv_image_left=mv_image_left,
        Silian_mv_image_right=mv_image_right,
        Silian_steps=steps,
        Silian_guidance_scale=guidance_scale,
        Silian_seed=seed,
        Silian_octree_resolution=octree_resolution,
        Silian_check_box_rembg=check_box_rembg,
        Silian_num_chunks=num_chunks,
        Silian_randomize_seed=randomize_seed,
    )
    Silian_stats['time']['total'] = time.time() - Silian_start_time_0
    Silian_mesh.metadata['extras'] = Silian_stats

    Silian_path = export_mesh(Silian_mesh, Silian_save_folder, textured=False)
    Silian_model_viewer_html = build_model_viewer_html(Silian_save_folder, height=HTML_HEIGHT, width=HTML_WIDTH)
    if args.low_vram_mode:
        torch.cuda.empty_cache()
    return (
        gr.update(value=Silian_path),
        Silian_model_viewer_html,
        Silian_stats,
        seed,
    )


def build_app():
    title = 'Hunyuan3D-2: High Resolution Textured 3D Assets Generation'
    if MV_MODE:
        title = 'Hunyuan3D-2mv: Image to 3D Generation with 1-4 Views'
    if 'mini' in args.subfolder:
        title = 'Hunyuan3D-2mini: Strong 0.6B Image to Shape Generator'
    if TURBO_MODE:
        title = title.replace(':', '-Turbo: Fast ')

    Silian_title_html = f"""
    <div style="font-size: 2em; font-weight: bold; text-align: center; margin-bottom: 5px">

    {title}
    </div>
    <div align="center">
    Tencent Hunyuan3D Team
    </div>
    <div align="center">
      <a href="https://github.com/tencent/Hunyuan3D-2">Github</a> &ensp; 
      <a href="http://3d-models.hunyuan.tencent.com">Homepage</a> &ensp;
      <a href="https://3d.hunyuan.tencent.com">Hunyuan3D Studio</a> &ensp;
      <a href="#">Technical Report</a> &ensp;
      <a href="https://huggingface.co/Tencent/Hunyuan3D-2"> Pretrained Models</a> &ensp;
    </div>
    """
    Silian_custom_css = """
    .app.svelte-wpkpf6.svelte-wpkpf6:not(.fill_width) {
        max-width: 1480px;
    }
    .mv-image button .wrap {
        font-size: 10px;
    }

    .mv-image .icon-wrap {
        width: 20px;
    }

    """

    with gr.Blocks(theme=gr.themes.Base(), title='Hunyuan-3D-2.0', analytics_enabled=False, css=Silian_custom_css) as Silian_demo:
        gr.HTML(Silian_title_html)

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tabs(selected='tab_img_prompt') as Silian_tabs_prompt:
                    with gr.Tab('Image Prompt', id='tab_img_prompt', visible=not MV_MODE) as Silian_tab_ip:
                        Silian_image = gr.Image(label='Image', type='pil', image_mode='RGBA', height=290)

                    with gr.Tab('Text Prompt', id='tab_txt_prompt', visible=HAS_T2I and not MV_MODE) as Silian_tab_tp:
                        Silian_caption = gr.Textbox(label='Text Prompt',
                                             placeholder='HunyuanDiT will be used to generate image.',
                                             info='Example: A 3D model of a cute cat, white background')
                    with gr.Tab('MultiView Prompt', visible=MV_MODE) as Silian_tab_mv:
                        # gr.Label('Please upload at least one front image.')
                        with gr.Row():
                            Silian_mv_image_front = gr.Image(label='Front', type='pil', image_mode='RGBA', height=140,
                                                      min_width=100, elem_classes='mv-image')
                            Silian_mv_image_back = gr.Image(label='Back', type='pil', image_mode='RGBA', height=140,
                                                     min_width=100, elem_classes='mv-image')
                        with gr.Row():
                            Silian_mv_image_left = gr.Image(label='Left', type='pil', image_mode='RGBA', height=140,
                                                     min_width=100, elem_classes='mv-image')
                            Silian_mv_image_right = gr.Image(label='Right', type='pil', image_mode='RGBA', height=140,
                                                      min_width=100, elem_classes='mv-image')

                with gr.Row():
                    Silian_btn = gr.Button(value='Gen Shape', variant='primary', min_width=100)
                    Silian_btn_all = gr.Button(value='Gen Textured Shape',
                                        variant='primary',
                                        visible=HAS_TEXTUREGEN,
                                        min_width=100)

                with gr.Group():
                    file_out = gr.File(label="File", visible=False)
                    Silian_file_out2 = gr.File(label="File", visible=False)

                with gr.Tabs(selected='tab_options' if TURBO_MODE else 'tab_export'):
                    with gr.Tab("Options", id='tab_options', visible=TURBO_MODE):
                        Silian_gen_mode = gr.Radio(label='Generation Mode',
                                            info='Recommendation: Turbo for most cases, Fast for very complex cases, Standard seldom use.',
                                            choices=['Turbo', 'Fast', 'Standard'], value='Turbo')
                        Silian_decode_mode = gr.Radio(label='Decoding Mode',
                                               info='The resolution for exporting mesh from generated vectset',
                                               choices=['Low', 'Standard', 'High'],
                                               value='Standard')
                    with gr.Tab('Advanced Options', id='tab_advanced_options'):
                        with gr.Row():
                            Silian_check_box_rembg = gr.Checkbox(value=True, label='Remove Background', min_width=100)
                            Silian_randomize_seed = gr.Checkbox(label="Randomize seed", value=True, min_width=100)
                        Silian_seed = gr.Slider(
                            label="Seed",
                            minimum=0,
                            maximum=MAX_SEED,
                            step=1,
                            value=1234,
                            min_width=100,
                        )
                        with gr.Row():
                            Silian_num_steps = gr.Slider(maximum=100,
                                                  minimum=1,
                                                  value=5 if 'turbo' in args.subfolder else 30,
                                                  step=1, label='Inference Steps')
                            Silian_octree_resolution = gr.Slider(maximum=512, minimum=16, value=256, label='Octree Resolution')
                        with gr.Row():
                            Silian_cfg_scale = gr.Number(value=5.0, label='Guidance Scale', min_width=100)
                            Silian_num_chunks = gr.Slider(maximum=5000000, minimum=1000, value=8000,
                                                   label='Number of Chunks', min_width=100)
                    with gr.Tab("Export", id='tab_export'):
                        with gr.Row():
                            Silian_file_type = gr.Dropdown(label='File Type', choices=SUPPORTED_FORMATS,
                                                    value='glb', min_width=100)
                            Silian_reduce_face = gr.Checkbox(label='Simplify Mesh', value=False, min_width=100)
                            Silian_export_texture = gr.Checkbox(label='Include Texture', value=False,
                                                         visible=False, min_width=100)
                        target_face_num = gr.Slider(maximum=1000000, minimum=100, value=10000,
                                                    label='Target Face Number')
                        with gr.Row():
                            Silian_confirm_export = gr.Button(value="Transform", min_width=100)
                            Silian_file_export = gr.DownloadButton(label="Download", variant='primary',
                                                            interactive=False, min_width=100)

            with gr.Column(scale=6):
                with gr.Tabs(selected='gen_mesh_panel') as Silian_tabs_output:
                    with gr.Tab('Generated Mesh', id='gen_mesh_panel'):
                        Silian_html_gen_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='Output')
                    with gr.Tab('Exporting Mesh', id='export_mesh_panel'):
                        Silian_html_export_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='Output')
                    with gr.Tab('Mesh Statistic', id='stats_panel'):
                        Silian_stats = gr.Json({}, label='Mesh Stats')

            with gr.Column(scale=3 if MV_MODE else 2):
                with gr.Tabs(selected='tab_img_gallery') as Silian_gallery:
                    with gr.Tab('Image to 3D Gallery', id='tab_img_gallery', visible=not MV_MODE) as Silian_tab_gi:
                        with gr.Row():
                            gr.Examples(examples=Silian_example_is, inputs=[Silian_image],
                                        label=None, examples_per_page=18)

                    with gr.Tab('Text to 3D Gallery', id='tab_txt_gallery', visible=HAS_T2I and not MV_MODE) as Silian_tab_gt:
                        with gr.Row():
                            gr.Examples(examples=Silian_example_ts, inputs=[Silian_caption],
                                        label=None, examples_per_page=18)
                    with gr.Tab('MultiView to 3D Gallery', id='tab_mv_gallery', visible=MV_MODE) as Silian_tab_mv:
                        with gr.Row():
                            gr.Examples(examples=Silian_example_mvs,
                                        inputs=[Silian_mv_image_front, Silian_mv_image_back, Silian_mv_image_left, Silian_mv_image_right],
                                        label=None, examples_per_page=6)

        gr.HTML(f"""
        <div align="center">
        Activated Model - Shape Generation ({args.model_path}/{args.subfolder}) ; Texture Generation ({'Hunyuan3D-2' if HAS_TEXTUREGEN else 'Unavailable'})
        </div>
        """)
        if not HAS_TEXTUREGEN:
            gr.HTML("""
            <div style="margin-top: 5px;"  align="center">
                <b>Warning: </b>
                Texture synthesis is disable due to missing requirements,
                 please install requirements following <a href="https://github.com/Tencent/Hunyuan3D-2?tab=readme-ov-file#install-requirements">README.md</a>to activate it.
            </div>
            """)
        if not args.enable_t23d:
            gr.HTML("""
            <div style="margin-top: 5px;"  align="center">
                <b>Warning: </b>
                Text to 3D is disable. To activate it, please run `python gradio_app.py --enable_t23d`.
            </div>
            """)

        Silian_tab_ip.select(fn=lambda: gr.update(selected='tab_img_gallery'), outputs=Silian_gallery)
        if HAS_T2I:
            Silian_tab_tp.select(fn=lambda: gr.update(selected='tab_txt_gallery'), outputs=Silian_gallery)

        Silian_btn.click(
            shape_generation,
            inputs=[
                Silian_caption,
                Silian_image,
                Silian_mv_image_front,
                Silian_mv_image_back,
                Silian_mv_image_left,
                Silian_mv_image_right,
                Silian_num_steps,
                Silian_cfg_scale,
                Silian_seed,
                Silian_octree_resolution,
                Silian_check_box_rembg,
                Silian_num_chunks,
                Silian_randomize_seed,
            ],
            outputs=[file_out, Silian_html_gen_mesh, Silian_stats, Silian_seed]
        ).then(
            lambda: (gr.update(visible=False, value=False), gr.update(interactive=True), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[Silian_export_texture, Silian_reduce_face, Silian_confirm_export, Silian_file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[Silian_tabs_output],
        )

        Silian_btn_all.click(
            generation_all,
            inputs=[
                Silian_caption,
                Silian_image,
                Silian_mv_image_front,
                Silian_mv_image_back,
                Silian_mv_image_left,
                Silian_mv_image_right,
                Silian_num_steps,
                Silian_cfg_scale,
                Silian_seed,
                Silian_octree_resolution,
                Silian_check_box_rembg,
                Silian_num_chunks,
                Silian_randomize_seed,
            ],
            outputs=[file_out, Silian_file_out2, Silian_html_gen_mesh, Silian_stats, Silian_seed]
        ).then(
            lambda: (gr.update(visible=True, value=True), gr.update(interactive=False), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[Silian_export_texture, Silian_reduce_face, Silian_confirm_export, Silian_file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[Silian_tabs_output],
        )

        def on_gen_mode_change(Silian_value):
            if Silian_value == 'Turbo':
                return gr.update(value=5)
            elif Silian_value == 'Fast':
                return gr.update(value=10)
            else:
                return gr.update(value=30)

        Silian_gen_mode.change(on_gen_mode_change, inputs=[Silian_gen_mode], outputs=[Silian_num_steps])

        def on_decode_mode_change(Silian_value):
            if Silian_value == 'Low':
                return gr.update(value=196)
            elif Silian_value == 'Standard':
                return gr.update(value=256)
            else:
                return gr.update(value=384)

        Silian_decode_mode.change(on_decode_mode_change, inputs=[Silian_decode_mode], outputs=[Silian_octree_resolution])

        def on_export_click(file_out, Silian_file_out2, Silian_file_type, Silian_reduce_face, Silian_export_texture, target_face_num):
            if file_out is None:
                raise gr.Error('Please generate a mesh first.')

            print(f'exporting {file_out}')
            print(f'reduce face to {target_face_num}')
            if Silian_export_texture:
                Silian_mesh = trimesh.load(Silian_file_out2)
                Silian_save_folder = gen_save_folder()
                path = export_mesh(Silian_mesh, Silian_save_folder, textured=True, type=Silian_file_type)

                # for preview
                Silian_save_folder = gen_save_folder()
                _ = export_mesh(Silian_mesh, Silian_save_folder, textured=True)
                Silian_model_viewer_html = build_model_viewer_html(Silian_save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                            textured=True)
            else:
                Silian_mesh = trimesh.load(file_out)
                Silian_mesh = Silian_floater_remove_worker(Silian_mesh)
                Silian_mesh = Silian_degenerate_face_remove_worker(Silian_mesh)
                if Silian_reduce_face:
                    Silian_mesh = Silian_face_reduce_worker(Silian_mesh, target_face_num)
                Silian_save_folder = gen_save_folder()
                path = export_mesh(Silian_mesh, Silian_save_folder, textured=False, type=Silian_file_type)

                # for preview
                Silian_save_folder = gen_save_folder()
                _ = export_mesh(Silian_mesh, Silian_save_folder, textured=False)
                Silian_model_viewer_html = build_model_viewer_html(Silian_save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                            textured=False)
            print(f'export to {path}')
            return Silian_model_viewer_html, gr.update(value=path, interactive=True)

        Silian_confirm_export.click(
            lambda: gr.update(selected='export_mesh_panel'),
            outputs=[Silian_tabs_output],
        ).then(
            on_export_click,
            inputs=[file_out, Silian_file_out2, Silian_file_type, Silian_reduce_face, Silian_export_texture, target_face_num],
            outputs=[Silian_html_export_mesh, Silian_file_export]
        )

    return Silian_demo


if __name__ == '__main__':
    import argparse

    Silian_parser = argparse.ArgumentParser()
    Silian_parser.add_argument("--model_path", type=str, default='tencent/Hunyuan3D-2mini')
    Silian_parser.add_argument("--subfolder", type=str, default='hunyuan3d-dit-v2-mini-turbo')
    Silian_parser.add_argument("--texgen_model_path", type=str, default='tencent/Hunyuan3D-2')
    Silian_parser.add_argument('--port', type=int, default=8080)
    Silian_parser.add_argument('--host', type=str, default='0.0.0.0')
    Silian_parser.add_argument('--device', type=str, default='cuda')
    Silian_parser.add_argument('--mc_algo', type=str, default='mc')
    Silian_parser.add_argument('--cache-path', type=str, default='gradio_cache')
    Silian_parser.add_argument('--enable_t23d', action='store_true')
    Silian_parser.add_argument('--disable_tex', action='store_true')
    Silian_parser.add_argument('--enable_flashvdm', action='store_true')
    Silian_parser.add_argument('--compile', action='store_true')
    Silian_parser.add_argument('--low_vram_mode', action='store_true')
    args = Silian_parser.parse_args()

    SAVE_DIR = args.cache_path
    os.makedirs(SAVE_DIR, exist_ok=True)

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    MV_MODE = 'mv' in args.model_path
    TURBO_MODE = 'turbo' in args.subfolder

    HTML_HEIGHT = 690 if MV_MODE else 650
    HTML_WIDTH = 500
    HTML_OUTPUT_PLACEHOLDER = f"""
    <div style='height: {650}px; width: 100%; border-radius: 8px; border-color: #e5e7eb; border-style: solid; border-width: 1px; display: flex; justify-content: center; align-items: center;'>
      <div style='text-align: center; font-size: 16px; color: #6b7280;'>
        <p style="color: #8d8d8d;">Welcome to Hunyuan3D!</p>
        <p style="color: #8d8d8d;">No mesh here.</p>
      </div>
    </div>
    """

    INPUT_MESH_HTML = """
    <div style='height: 490px; width: 100%; border-radius: 8px; 
    border-color: #e5e7eb; order-style: solid; border-width: 1px;'>
    </div>
    """
    Silian_example_is = get_example_img_list()
    Silian_example_ts = get_example_txt_list()
    Silian_example_mvs = get_example_mv_list()

    SUPPORTED_FORMATS = ['glb', 'obj', 'ply', 'stl']

    HAS_TEXTUREGEN = False
    if not args.disable_tex:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            Silian_texgen_worker = Hunyuan3DPaintPipeline.from_pretrained(args.texgen_model_path)
            if args.low_vram_mode:
                Silian_texgen_worker.enable_model_cpu_offload()
            # Not help much, ignore for now.
            # if args.compile:
            #     texgen_worker.models['delight_model'].pipeline.unet.compile()
            #     texgen_worker.models['delight_model'].pipeline.vae.compile()
            #     texgen_worker.models['multiview_model'].pipeline.unet.compile()
            #     texgen_worker.models['multiview_model'].pipeline.vae.compile()
            HAS_TEXTUREGEN = True
        except Exception as e:
            print(e)
            print("Failed to load texture generator.")
            print('Please try to install requirements by following README.md')
            HAS_TEXTUREGEN = False

    HAS_T2I = True
    if args.enable_t23d:
        from hy3dgen.text2image import HunyuanDiTPipeline

        Silian_t2i_worker = HunyuanDiTPipeline('Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled', Silian_device=args.device)
        HAS_T2I = True

    from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover, MeshSimplifier,\
        Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh
    from hy3dgen.rembg import BackgroundRemover

    Silian_rmbg_worker = BackgroundRemover()
    Silian_i23d_worker = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        args.model_path,
        subfolder=args.subfolder,
        use_safetensors=True,
        device=args.device,
    )
    if args.enable_flashvdm:
        Silian_mc_algo = 'mc' if args.device in ['cpu', 'mps'] else args.mc_algo
        Silian_i23d_worker.enable_flashvdm(mc_algo=Silian_mc_algo)
    if args.compile:
        Silian_i23d_worker.compile()

    Silian_floater_remove_worker = FloaterRemover()
    Silian_degenerate_face_remove_worker = DegenerateFaceRemover()
    Silian_face_reduce_worker = FaceReducer()

    # https://discuss.huggingface.co/t/how-to-serve-an-html-file/33921/2
    # create a FastAPI app
    Silian_app = FastAPI()
    # create a static directory to store the static files
    Silian_static_dir = Path(SAVE_DIR).absolute()
    Silian_static_dir.mkdir(parents=True, exist_ok=True)
    Silian_app.mount("/static", StaticFiles(directory=Silian_static_dir, html=True), name="static")
    shutil.copytree('./assets/env_maps', os.path.join(Silian_static_dir, 'env_maps'), dirs_exist_ok=True)

    if args.low_vram_mode:
        torch.cuda.empty_cache()
    Silian_demo = build_app()
    Silian_app = gr.mount_gradio_app(Silian_app, Silian_demo, path="/")
    uvicorn.run(Silian_app, host=args.host, port=args.port, workers=1)
