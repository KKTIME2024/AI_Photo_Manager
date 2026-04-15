import os
from glob import glob
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase


def get_image_files(directory, extensions=('.jpg', '.jpeg', '.png', '.bmp')):
    """获取目录下所有图片文件"""
    image_files = []
    for ext in extensions:
        pattern = os.path.join(directory, f'**/*{ext}')
        image_files.extend(glob(pattern, recursive=True))
    return image_files


def build_index(photo_dir=None, index_name=None):
    """构建图片索引

    Args:
        photo_dir: 图库路径，如果为None则使用配置文件中的路径
        index_name: 索引名称，如果为None则根据图库路径自动生成
    """
    # 初始化
    extractor = FeatureExtractor()
    db = VectorDatabase()

    # 确定图库路径
    if photo_dir is None:
        photo_dir = Config.get_photo_dir()

    # 确定索引路径
    if index_name is None:
        index_path = Config.get_index_path(photo_dir)
    else:
        index_path = os.path.join(Config.INDEX_DIR, index_name)

    # 获取所有图片
    print(f"扫描目录: {photo_dir}")
    image_files = get_image_files(photo_dir)
    print(f"找到 {len(image_files)} 张图片")

    if not image_files:
        print("没有找到图片文件")
        return

    # 批量提取特征
    print("正在提取图片特征...")
    features, valid_paths = extractor.batch_extract(image_files)

    if features is None:
        print("特征提取失败")
        return

    print(f"成功提取 {len(valid_paths)} 张图片的特征")

    # 创建并保存索引
    print("正在构建索引...")
    db.create_index(features.shape[1])
    db.add_vectors(features, valid_paths)
    db.photo_dir = photo_dir  # 记录图库路径

    # 保存索引
    db.save(index_path)
    print(f"索引已保存到: {index_path}")

    # 统计信息
    print(f"\n索引统计:")
    print(f"- 图片数量: {len(valid_paths)}")
    print(f"- 特征维度: {features.shape[1]}")
    print(f"- 索引类型: {type(db.index).__name__}")
    print(f"- 图库路径: {photo_dir}")


if __name__ == "__main__":
    import argparse

    Config.setup_dirs()

    parser = argparse.ArgumentParser(description='构建图片索引')
    parser.add_argument('--photo-dir', type=str, default=None,
                        help='图库路径（可选，默认使用配置文件中的路径）')
    parser.add_argument('--index-name', type=str, default=None,
                        help='索引名称（可选，默认根据图库路径自动生成）')

    args = parser.parse_args()

    build_index(photo_dir=args.photo_dir, index_name=args.index_name)
