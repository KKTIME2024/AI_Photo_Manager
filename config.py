import os
import torch
import json
from pathlib import Path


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

    # 配置文件路径
    CONFIG_FILE = os.path.join(PROJECT_ROOT, "gallery_config.json")

    # 默认图库路径
    DEFAULT_PHOTO_DIR = os.path.join(PROJECT_ROOT, "photos")
    INDEX_DIR = os.path.join(PROJECT_ROOT, "indices")
    VECTOR_DIM = 768

    TOP_K = 10

    @classmethod
    def setup_dirs(cls):
        os.makedirs(cls.INDEX_DIR, exist_ok=True)
        os.makedirs(cls.DEFAULT_PHOTO_DIR, exist_ok=True)

    @classmethod
    def get_photo_dir(cls):
        """获取当前图库路径"""
        if os.path.exists(cls.CONFIG_FILE):
            try:
                with open(cls.CONFIG_FILE, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                    photo_dir = config.get('photo_dir')
                    if photo_dir and os.path.isdir(photo_dir):
                        return photo_dir
            except Exception as e:
                print(f"读取配置文件失败: {e}")
        return cls.DEFAULT_PHOTO_DIR

    @classmethod
    def set_photo_dir(cls, photo_dir):
        """设置当前图库路径"""
        if not os.path.isdir(photo_dir):
            raise ValueError(f"图库路径不存在: {photo_dir}")
        
        config = {'photo_dir': photo_dir}
        os.makedirs(os.path.dirname(cls.CONFIG_FILE), exist_ok=True)
        with open(cls.CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(config, f, ensure_ascii=False, indent=2)
        return True

    @classmethod
    def get_index_name(cls, photo_dir=None):
        """根据图库路径生成索引名称"""
        if photo_dir is None:
            photo_dir = cls.get_photo_dir()
        # 使用图库路径的哈希值作为索引名称，避免路径中的特殊字符
        import hashlib
        path_hash = hashlib.md5(photo_dir.encode('utf-8')).hexdigest()[:8]
        return f"gallery_{path_hash}"

    @classmethod
    def get_index_path(cls, photo_dir=None):
        """获取索引文件路径"""
        if photo_dir is None:
            photo_dir = cls.get_photo_dir()
        index_name = cls.get_index_name(photo_dir)
        return os.path.join(cls.INDEX_DIR, index_name)
