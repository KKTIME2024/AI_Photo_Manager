import os
import json
import glob
from datetime import datetime
from pathlib import Path
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase


class IncrementalUpdater:
    def __init__(self, index_name="photo_index",
                 metadata_path="indices/metadata.json"):
        self.index_path = os.path.join(Config.INDEX_DIR, index_name)
        self.metadata_path = os.path.join(Config.PROJECT_ROOT, metadata_path)

    def get_existing_files(self):
        """获取已索引的文件列表"""
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
                    return set(metadata.get("indexed_files", []))
            except Exception as e:
                print(f"⚠️ 读取元数据文件失败: {e}")
                return set()
        return set()

    def find_new_files(self, photo_dir):
        """找出新文件"""
        existing = self.get_existing_files()
        all_files = set()

        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            pattern = os.path.join(photo_dir, f'**/*{ext}')
            for filepath in glob.glob(pattern, recursive=True):
                all_files.add(os.path.abspath(filepath))

        new_files = all_files - existing
        return list(new_files)

    def find_deleted_files(self, photo_dir):
        """找出已删除的文件"""
        existing = self.get_existing_files()
        all_files = set()

        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            pattern = os.path.join(photo_dir, f'**/*{ext}')
            for filepath in glob.glob(pattern, recursive=True):
                all_files.add(os.path.abspath(filepath))

        deleted_files = existing - all_files
        return list(deleted_files)

    def update_index(self, photo_dir=None):
        """执行增量更新"""
        if photo_dir is None:
            photo_dir = Config.PHOTO_DIR
            
        print("🔄 开始增量更新...")
        
        # 1. 找出新文件和已删除文件
        new_files = self.find_new_files(photo_dir)
        deleted_files = self.find_deleted_files(photo_dir)
        
        # 2. 处理已删除的文件
        if deleted_files:
            print(f"🗑️  发现 {len(deleted_files)} 个已删除的文件")
            self.handle_deleted_files(deleted_files)
        
        # 3. 处理新文件
        if not new_files:
            if not deleted_files:
                print("✅ 没有发现新文件")
            else:
                # 只有删除操作，需要更新元数据
                self.update_metadata([], deleted_files)
            return
        
        print(f"📁 发现 {len(new_files)} 个新文件")
        
        # 4. 提取新特征
        extractor = FeatureExtractor()
        features, valid_paths = extractor.batch_extract(new_files)
        
        if features is None or len(features) == 0:
            print("⚠️ 没有成功提取特征")
            # 即使没有成功提取特征，如果有删除操作也需要更新元数据
            if deleted_files:
                self.update_metadata([], deleted_files)
            return
        
        print(f"✅ 成功提取 {len(valid_paths)} 张图片的特征")
        
        # 5. 加载现有索引
        db = VectorDatabase(self.index_path)
        if os.path.exists(f"{self.index_path}.faiss"):
            db.load()
            old_count = db.index.ntotal
            print(f"📊 加载现有索引，当前包含 {old_count} 张图片")
        else:
            db.create_index(Config.VECTOR_DIM)
            old_count = 0
            print("📊 创建新索引")
        
        # 6. 添加新向量
        db.add_vectors(features, valid_paths)
        new_count = db.index.ntotal
        
        # 7. 保存更新后的索引
        db.save()
        
        # 8. 更新元数据
        self.update_metadata(valid_paths, deleted_files)
        
        print(f"✅ 更新完成！新增 {new_count - old_count} 张图片，删除 {len(deleted_files)} 张图片")
        print(f"📊 索引总数: {new_count}")

    def handle_deleted_files(self, deleted_files):
        """处理已删除的文件"""
        if not os.path.exists(f"{self.index_path}.faiss"):
            print("⚠️ 索引文件不存在，跳过删除处理")
            return

        # 加载索引
        db = VectorDatabase(self.index_path)
        db.load()

        # 删除对应的向量
        removed_count = db.remove_by_path(deleted_files)

        if removed_count > 0:
            print(f"✅ 已从索引中删除 {removed_count} 张图片")
            # 保存更新后的索引
            db.save()
        else:
            print("⚠️ 没有找到对应的向量")

    def update_metadata(self, new_paths, deleted_paths=None):
        """更新元数据文件"""
        metadata = {}
        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, 'r', encoding='utf-8') as f:
                    metadata = json.load(f)
            except Exception as e:
                print(f"⚠️ 读取元数据文件失败: {e}")

        # 更新已索引文件列表
        indexed_files = set(metadata.get("indexed_files", []))

        # 添加新文件
        indexed_files.update([os.path.abspath(p) for p in new_paths])

        # 删除已删除的文件
        if deleted_paths:
            indexed_files.difference_update(
                [os.path.abspath(p) for p in deleted_paths])

        metadata["indexed_files"] = list(indexed_files)

        # 更新统计信息
        metadata["last_update"] = datetime.now().isoformat()
        metadata["total_files"] = len(indexed_files)

        # 保存元数据
        os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

    def rebuild_index(self, photo_dir=None):
        """完全重建索引"""
        if photo_dir is None:
            photo_dir = Config.PHOTO_DIR

        print("🔄 开始重建索引...")

        # 1. 扫描所有文件
        all_files = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            pattern = os.path.join(photo_dir, f'**/*{ext}')
            all_files.extend(glob.glob(pattern, recursive=True))

        if not all_files:
            print("⚠️ 没有找到图片文件")
            return

        print(f"📁 找到 {len(all_files)} 张图片")

        # 2. 提取所有特征
        extractor = FeatureExtractor()
        features, valid_paths = extractor.batch_extract(all_files)

        if features is None or len(features) == 0:
            print("⚠️ 没有成功提取特征")
            return

        print(f"✅ 成功提取 {len(valid_paths)} 张图片的特征")

        # 3. 创建新索引
        db = VectorDatabase(self.index_path)
        db.create_index(Config.VECTOR_DIM)

        # 4. 添加所有向量
        db.add_vectors(features, valid_paths)

        # 5. 保存索引
        db.save()

        # 6. 更新元数据
        indexed_files = [os.path.abspath(p) for p in valid_paths]
        metadata = {
            "indexed_files": indexed_files,
            "last_update": datetime.now().isoformat(),
            "total_files": len(indexed_files)
        }

        os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"✅ 索引重建完成！总计 {len(valid_paths)} 张图片")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="增量更新或重建索引")
    parser.add_argument("--rebuild", action="store_true", help="完全重建索引")
    parser.add_argument("--photo-dir", type=str, help="照片目录路径")

    args = parser.parse_args()

    updater = IncrementalUpdater()

    if args.rebuild:
        updater.rebuild_index(args.photo_dir)
    else:
        updater.update_index(args.photo_dir)
