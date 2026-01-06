import os
import torch


class Config:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    MODEL_NAME = "ViT-L/14@336px"

    # 可用模型配置参考（切换模型时需要同时修改MODEL_NAME、BATCH_SIZE和VECTOR_DIM）:
    # ViT-B/32:   VECTOR_DIM=512, BATCH_SIZE=16, 参数=151M, Vision Transformer Base, patch size 32
    # ViT-B/16:   VECTOR_DIM=512, BATCH_SIZE=12, 参数=151M, Vision Transformer Base, patch size 16
    # ViT-L/14:   VECTOR_DIM=768, BATCH_SIZE=8,  参数=428M, Vision Transformer Large, patch size 14
    # ViT-L/14@336px: VECTOR_DIM=768, BATCH_SIZE=6,  参数=428M, Vision Transformer Large, patch size 14, 336px resolution
    # RN50:       VECTOR_DIM=1024, BATCH_SIZE=20, 参数=77M,  ResNet-50
    # RN101:      VECTOR_DIM=512,  BATCH_SIZE=18, 参数=64M,  ResNet-101
    # RN50x4:     VECTOR_DIM=640,  BATCH_SIZE=10, 参数=305M, ResNet-50 4x
    # RN50x16:    VECTOR_DIM=768,  BATCH_SIZE=6,  参数=942M, ResNet-50 16x
    # RN50x64:    VECTOR_DIM=1024, BATCH_SIZE=3,  参数=3.4B, ResNet-50 64x

    BATCH_SIZE = 14

    PHOTO_DIR = os.path.join(PROJECT_ROOT, "photos")
    INDEX_DIR = os.path.join(PROJECT_ROOT, "indices")
    VECTOR_DIM = 768

    TOP_K = 10

    @classmethod
    def setup_dirs(cls):
        os.makedirs(cls.INDEX_DIR, exist_ok=True)
        os.makedirs(cls.PHOTO_DIR, exist_ok=True)
