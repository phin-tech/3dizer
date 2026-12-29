FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    FORCE_CUDA=1 \
    UNIRIG_DIR=/opt/UniRig \
    HF_HOME=/runpod-volume/3dizer-cache/hf \
    HF_HUB_CACHE=/runpod-volume/3dizer-cache/hf/hub \
    TORCH_HOME=/runpod-volume/3dizer-cache/torch

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    ninja-build \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cu124 \
        torch==2.5.1 torchvision==0.20.1 \
    && pip install \
        runpod \
        trimesh \
        Pillow \
        rembg \
        einops \
        timm \
        diffusers \
        transformers \
        accelerate \
        huggingface_hub \
        spconv-cu120 \
        omegaconf \
        pymeshlab \
        scikit-image \
        scipy

RUN pip install --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git \
    && git clone --depth 1 https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git /opt/Hunyuan3D-2.1 \
    && pip install -e /opt/Hunyuan3D-2.1/hy3dshape \
    && pip install -e /opt/Hunyuan3D-2.1/hy3dpaint \
    && mkdir -p /opt/Hunyuan3D-2.1/hy3dpaint/ckpt \
    && wget -q -O /opt/Hunyuan3D-2.1/hy3dpaint/ckpt/RealESRGAN_x4plus.pth \
        https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth \
    && git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.git /opt/TRELLIS \
    && (pip install -e /opt/TRELLIS || true) \
    && (git clone --depth 1 https://github.com/microsoft/TRELLIS.2.git /opt/TRELLIS.2 || true) \
    && (pip install -e /opt/TRELLIS.2 || true) \
    && git clone --depth 1 https://github.com/VAST-AI-Research/TripoSG.git /opt/TripoSG \
    && pip install -e /opt/TripoSG \
    && git clone --depth 1 https://github.com/VAST-AI-Research/UniRig.git /opt/UniRig \
    && (pip install -r /opt/UniRig/requirements.txt || true)

WORKDIR /app
COPY handler.py /app/handler.py

CMD ["python3", "-u", "/app/handler.py"]
