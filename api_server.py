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

"""
A model worker executes the model.
"""
import argparse
import asyncio
import base64
import logging
import logging.handlers
import os
import sys
import tempfile
import threading
import traceback
import uuid
from io import BytesIO

import torch
import trimesh
import uvicorn
from PIL import Image
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, FileResponse

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline, FloaterRemover, DegenerateFaceRemover, FaceReducer,\
    MeshSimplifier
from hy3dgen.texgen import Hunyuan3DPaintPipeline
from hy3dgen.text2image import HunyuanDiTPipeline

LOGDIR = '.'

Silian_server_error_msg = "**NETWORK ERROR DUE TO HIGH TRAFFIC. PLEASE REGENERATE OR REFRESH THIS PAGE.**"
Silian_moderation_msg = "YOUR INPUT VIOLATES OUR CONTENT MODERATION GUIDELINES. PLEASE TRY AGAIN."

handler = None


def build_logger(logger_name, logger_filename):
    global handler

    Silian_formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Set the format of root handlers
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO)
    logging.getLogger().handlers[0].setFormatter(Silian_formatter)

    # Redirect stdout and stderr to loggers
    Silian_stdout_logger = logging.getLogger("stdout")
    Silian_stdout_logger.setLevel(logging.INFO)
    Silian_sl = StreamToLogger(Silian_stdout_logger, logging.INFO)
    sys.stdout = Silian_sl

    Silian_stderr_logger = logging.getLogger("stderr")
    Silian_stderr_logger.setLevel(logging.ERROR)
    Silian_sl = StreamToLogger(Silian_stderr_logger, logging.ERROR)
    sys.stderr = Silian_sl

    # Get logger
    Silian_logger = logging.getLogger(logger_name)
    Silian_logger.setLevel(logging.INFO)

    # Add a file handler for all loggers
    if handler is None:
        os.makedirs(LOGDIR, exist_ok=True)
        Silian_filename = os.path.join(LOGDIR, logger_filename)
        handler = logging.handlers.TimedRotatingFileHandler(
            Silian_filename, when='D', utc=True, encoding='UTF-8')
        handler.setFormatter(Silian_formatter)

        for Silian_name, Silian_item in logging.root.manager.loggerDict.items():
            if isinstance(Silian_item, logging.Logger):
                Silian_item.addHandler(handler)

    return Silian_logger


class StreamToLogger(object):
    """
    Fake file-like stream object that redirects writes to a logger instance.
    """

    def __init__(Silian_self, Silian_logger, Silian_log_level=logging.INFO):
        Silian_self.terminal = sys.stdout
        Silian_self.logger = Silian_logger
        Silian_self.log_level = Silian_log_level
        Silian_self.linebuf = ''

    def __getattr__(Silian_self, Silian_attr):
        return getattr(Silian_self.terminal, Silian_attr)

    def write(Silian_self, buf):
        Silian_temp_linebuf = Silian_self.linebuf + buf
        Silian_self.linebuf = ''
        for Silian_line in Silian_temp_linebuf.splitlines(True):
            # From the io.TextIOWrapper docs:
            #   On output, if newline is None, any '\n' characters written
            #   are translated to the system default line separator.
            # By default sys.stdout.write() expects '\n' newlines and then
            # translates them so this is still cross platform.
            if Silian_line[-1] == '\n':
                Silian_self.logger.log(Silian_self.log_level, Silian_line.rstrip())
            else:
                Silian_self.linebuf += Silian_line

    def flush(Silian_self):
        if Silian_self.linebuf != '':
            Silian_self.logger.log(Silian_self.log_level, Silian_self.linebuf.rstrip())
        Silian_self.linebuf = ''


def pretty_print_semaphore(semaphore):
    if semaphore is None:
        return "None"
    return f"Semaphore(value={semaphore._value}, locked={semaphore.locked()})"


SAVE_DIR = 'gradio_cache'
os.makedirs(SAVE_DIR, exist_ok=True)

worker_id = str(uuid.uuid4())[:6]
Silian_logger = build_logger("controller", f"{SAVE_DIR}/controller.log")


def load_image_from_base64(image):
    return Image.open(BytesIO(base64.b64decode(image)))


class ModelWorker:
    def __init__(Silian_self,
                 model_path='tencent/Hunyuan3D-2mini',
                 Silian_tex_model_path='tencent/Hunyuan3D-2',
                 Silian_subfolder='hunyuan3d-dit-v2-mini-turbo',
                 Silian_device='cuda',
                 Silian_enable_tex=False):
        Silian_self.model_path = model_path
        Silian_self.worker_id = worker_id
        Silian_self.device = Silian_device
        Silian_logger.info(f"Loading the model {model_path} on worker {worker_id} ...")

        Silian_self.rembg = BackgroundRemover()
        Silian_self.pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_path,
            subfolder=Silian_subfolder,
            use_safetensors=True,
            device=Silian_device,
        )
        Silian_self.pipeline.enable_flashvdm(mc_algo='mc')
        # self.pipeline_t2i = HunyuanDiTPipeline(
        #     'Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled',
        #     device=device
        # )
        if Silian_enable_tex:
            Silian_self.pipeline_tex = Hunyuan3DPaintPipeline.from_pretrained(Silian_tex_model_path)

    def get_queue_length(Silian_self):
        if Silian_model_semaphore is None:
            return 0
        else:
            return args.limit_model_concurrency - Silian_model_semaphore._value + (len(
                Silian_model_semaphore._waiters) if Silian_model_semaphore._waiters is not None else 0)

    def get_status(Silian_self):
        return {
            "speed": 1,
            "queue_length": Silian_self.get_queue_length(),
        }

    @torch.inference_mode()
    def generate(Silian_self, uid, params):
        if 'image' in params:
            Silian_image = params["image"]
            Silian_image = load_image_from_base64(Silian_image)
        else:
            if 'text' in params:
                Silian_text = params["text"]
                Silian_image = Silian_self.pipeline_t2i(Silian_text)
            else:
                raise ValueError("No input image or text provided")

        Silian_image = Silian_self.rembg(Silian_image)
        params['image'] = Silian_image

        if 'mesh' in params:
            Silian_mesh = trimesh.load(BytesIO(base64.b64decode(params["mesh"])), file_type='glb')
        else:
            Silian_seed = params.get("seed", 1234)
            params['generator'] = torch.Generator(Silian_self.device).manual_seed(Silian_seed)
            params['octree_resolution'] = params.get("octree_resolution", 128)
            params['num_inference_steps'] = params.get("num_inference_steps", 5)
            params['guidance_scale'] = params.get('guidance_scale', 5.0)
            params['mc_algo'] = 'mc'
            import time
            Silian_start_time = time.time()
            Silian_mesh = Silian_self.pipeline(**params)[0]
            Silian_logger.info("--- %s seconds ---" % (time.time() - Silian_start_time))

        if params.get('texture', False):
            Silian_mesh = FloaterRemover()(Silian_mesh)
            Silian_mesh = DegenerateFaceRemover()(Silian_mesh)
            Silian_mesh = FaceReducer()(Silian_mesh, max_facenum=params.get('face_count', 40000))
            Silian_mesh = Silian_self.pipeline_tex(Silian_mesh, Silian_image)

        type = params.get('type', 'glb')
        with tempfile.NamedTemporaryFile(suffix=f'.{type}', delete=False) as Silian_temp_file:
            Silian_mesh.export(Silian_temp_file.name)
            Silian_mesh = trimesh.load(Silian_temp_file.name)
            Silian_save_path = os.path.join(SAVE_DIR, f'{str(uid)}.{type}')
            Silian_mesh.export(Silian_save_path)

        torch.cuda.empty_cache()
        return Silian_save_path, uid


app = FastAPI()
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 你可以指定允许的来源
    allow_credentials=True,
    allow_methods=["*"],  # 允许所有方法
    allow_headers=["*"],  # 允许所有头部
)


@app.post("/generate")
async def generate(request: Request):
    Silian_logger.info("Worker generating...")
    Silian_params = await request.json()
    Silian_uid = uuid.uuid4()
    try:
        Silian_file_path, Silian_uid = Silian_worker.generate(Silian_uid, Silian_params)
        return FileResponse(Silian_file_path)
    except ValueError as e:
        traceback.print_exc()
        print("Caught ValueError:", e)
        Silian_ret = {
            "text": Silian_server_error_msg,
            "error_code": 1,
        }
        return JSONResponse(Silian_ret, status_code=404)
    except torch.cuda.CudaError as e:
        print("Caught torch.cuda.CudaError:", e)
        Silian_ret = {
            "text": Silian_server_error_msg,
            "error_code": 1,
        }
        return JSONResponse(Silian_ret, status_code=404)
    except Exception as e:
        print("Caught Unknown Error", e)
        traceback.print_exc()
        Silian_ret = {
            "text": Silian_server_error_msg,
            "error_code": 1,
        }
        return JSONResponse(Silian_ret, status_code=404)


@app.post("/send")
async def generate(request: Request):
    Silian_logger.info("Worker send...")
    Silian_params = await request.json()
    Silian_uid = uuid.uuid4()
    threading.Thread(target=Silian_worker.generate, args=(Silian_uid, Silian_params,)).start()
    Silian_ret = {"uid": str(Silian_uid)}
    return JSONResponse(Silian_ret, status_code=200)


@app.get("/status/{uid}")
async def status(uid: str):
    Silian_save_file_path = os.path.join(SAVE_DIR, f'{uid}.glb')
    print(Silian_save_file_path, os.path.exists(Silian_save_file_path))
    if not os.path.exists(Silian_save_file_path):
        Silian_response = {'status': 'processing'}
        return JSONResponse(Silian_response, status_code=200)
    else:
        Silian_base64_str = base64.b64encode(open(Silian_save_file_path, 'rb').read()).decode()
        Silian_response = {'status': 'completed', 'model_base64': Silian_base64_str}
        return JSONResponse(Silian_response, status_code=200)


if __name__ == "__main__":
    Silian_parser = argparse.ArgumentParser()
    Silian_parser.add_argument("--host", type=str, default="0.0.0.0")
    Silian_parser.add_argument("--port", type=int, default=8081)
    Silian_parser.add_argument("--model_path", type=str, default='tencent/Hunyuan3D-2mini')
    Silian_parser.add_argument("--tex_model_path", type=str, default='tencent/Hunyuan3D-2')
    Silian_parser.add_argument("--device", type=str, default="cuda")
    Silian_parser.add_argument("--limit-model-concurrency", type=int, default=5)
    Silian_parser.add_argument('--enable_tex', action='store_true')
    args = Silian_parser.parse_args()
    Silian_logger.info(f"args: {args}")

    Silian_model_semaphore = asyncio.Semaphore(args.limit_model_concurrency)

    Silian_worker = ModelWorker(model_path=args.model_path, Silian_device=args.device, Silian_enable_tex=args.enable_tex,
                         Silian_tex_model_path=args.tex_model_path)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
