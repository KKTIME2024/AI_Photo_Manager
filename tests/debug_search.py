import os
import numpy as np
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase

def debug_index_and_search():
    print("=" * 60)
    print("索引和搜索调试")
    print("=" * 60)
    
    index_path = os.path.join(Config.INDEX_DIR, "photo_index")
    if not os.path.exists(f"{index_path}.faiss"):
        print(f"索引文件不存在: {index_path}.faiss")
        print("请先运行 python batch_index.py 构建索引")
        return
    
    extractor = FeatureExtractor()
    db = VectorDatabase(index_path)
    db.load()
    
    print(f"\n索引信息:")
    print(f"- 索引类型: {type(db.index).__name__}")
    print(f"- 向量维度: {db.index.d}")
    print(f"- 向量数量: {db.index.ntotal}")
    print(f"- 距离度量: {db.index.metric_type}")
    
    print(f"\n图片数量: {len(db.image_paths)}")
    
    print(f"\n{'='*60}")
    print("测试搜索")
    print('='*60)
    
    test_queries = ["猫", "牛排", "运输机", "鸟", "cosplay", "城市"]
    
    for query in test_queries:
        print(f"\n查询: '{query}'")
        print("-" * 40)
        
        query_features = extractor.extract_text_features(query)
        
        print(f"查询特征形状: {query_features.shape}")
        print(f"查询特征范数 (L2): {np.linalg.norm(query_features):.6f}")
        print(f"查询特征均值: {query_features.mean():.6f}")
        print(f"查询特征标准差: {query_features.std():.6f}")
        
        results = db.search(query_features, k=5)
        
        print(f"\n搜索结果 (Top 5):")
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename}")
            print(f"     相似度: {result['score']:.6f}")
            print(f"     路径: {result['path']}")
        
        if len(results) > 1:
            score_range = results[0]['score'] - results[-1]['score']
            print(f"\n分数范围: {score_range:.6f}")
            print(f"区分度: {'高' if score_range > 0.1 else '中' if score_range > 0.05 else '低'}")
    
    print(f"\n{'='*60}")
    print("分析问题图片")
    print('='*60)
    
    print(f"\n检查是否有'泉奈cosplay'图片...")
    cosplay_images = [path for path in db.image_paths if 'cosplay' in path.lower() or '泉奈' in path.lower()]
    
    if cosplay_images:
        print(f"找到 {len(cosplay_images)} 张cosplay相关图片:")
        for img_path in cosplay_images[:5]:
            print(f"  - {os.path.basename(img_path)}")
        
        print(f"\n测试这些图片在不同查询中的表现...")
        for query in ["猫", "牛排", "运输机", "鸟"]:
            query_features = extractor.extract_text_features(query)
            results = db.search(query_features, k=10)
            
            cosplay_rank = None
            cosplay_score = None
            for i, result in enumerate(results):
                if 'cosplay' in result['path'].lower() or '泉奈' in result['path'].lower():
                    cosplay_rank = i + 1
                    cosplay_score = result['score']
                    break
            
            if cosplay_rank:
                print(f"  查询 '{query}': cosplay图片排第{cosplay_rank}位, 分数={cosplay_score:.6f}")
            else:
                print(f"  查询 '{query}': cosplay图片未进入Top 10")
    else:
        print("未找到cosplay相关图片")

if __name__ == "__main__":
    debug_index_and_search()
