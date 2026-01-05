import os
import torch


class Config:
    # 系统配置
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    # 模型配置
    MODEL_NAME = "ViT-B/32"  # 可改为: RN50, ViT-B/16, ViT-L/14等
    BATCH_SIZE = 16  # 根据GPU内存调整

    # 数据路径
    PHOTO_DIR = os.path.join(PROJECT_ROOT, "photos")
    INDEX_DIR = os.path.join(PROJECT_ROOT, "indices")
    VECTOR_DIM = 512  # ViT-B/32的特征维度

    # 搜索配置
    TOP_K = 10

    @classmethod
    def setup_dirs(cls):
        """创建必要的目录"""
        os.makedirs(cls.INDEX_DIR, exist_ok=True)
        os.makedirs(cls.PHOTO_DIR, exist_ok=True)
