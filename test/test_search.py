import os
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase

def search_photos(query_text, index_name="photo_index", top_k=10):
    """搜索图片"""
    # 加载索引
    index_path = os.path.join(Config.INDEX_DIR, index_name)
    if not os.path.exists(f"{index_path}.faiss"):
        print(f"索引文件不存在: {index_path}.faiss")
        return []

    # 初始化
    extractor = FeatureExtractor()
    db = VectorDatabase(index_path)
    
    # 加载索引
    db.load()
    print(f"索引加载成功，包含 {len(db.image_paths)} 张图片")

    # 提取查询文本特征
    print(f"正在提取查询 '{query_text}' 的特征...")
    query_features = extractor.extract_text_features(query_text)
    
    # 搜索
    print("正在搜索...")
    results = db.search(query_features, k=top_k)
    
    return results

# 测试几个查询
print("📸 测试照片搜索功能")
print("=" * 50)

queries = ["狗", "猫", "风景", "建筑物", "植物"]

for query in queries:
    print(f"\n🔍 查询: '{query}'")
    print("-" * 30)
    results = search_photos(query)
    
    if not results:
        print("没有找到相关图片")
        continue
    
    for i, result in enumerate(results, 1):
        filename = os.path.basename(result['path'])
        score = result['score']
        print(f"{i}. {filename} (相似度: {score:.3f})")
