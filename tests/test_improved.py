import os
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase

def test_improved_search():
    """测试改进后的搜索效果"""
    Config.setup_dirs()
    
    print("=" * 60)
    print("测试改进后的搜索效果")
    print("=" * 60)
    
    extractor = FeatureExtractor()
    index_path = os.path.join(Config.INDEX_DIR, "photo_index")
    db = VectorDatabase(index_path)
    db.load()
    
    test_queries = [
        ("猫", "a photo of a cat"),
        ("牛排", "a juicy steak on a plate"),
        ("运输机", "a military transport aircraft"),
        ("鸟", "a bird in nature"),
        ("cosplay", "anime character cosplay"),
    ]
    
    for query_cn, query_en in test_queries:
        print(f"\n{'='*60}")
        print(f"查询: '{query_cn}' -> '{query_en}'")
        print('='*60)
        
        query_features = extractor.extract_text_features(query_en)
        
        print(f"\n原始搜索（不使用softmax）:")
        results = db.search(query_features, k=5, use_softmax=False)
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename} (相似度: {result['score']:.4f})")
        
        print(f"\n改进搜索（使用softmax）:")
        results = db.search(query_features, k=5, use_softmax=True, temperature=100.0)
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename} (相似度: {result['score']:.4f} = {result['score']*100:.2f}%)")
        
        if len(results) > 1:
            score_range = results[0]['score'] - results[-1]['score']
            print(f"\n分数范围: {score_range:.4f}")
            print(f"区分度: {'高' if score_range > 0.5 else '中' if score_range > 0.2 else '低'}")
        
        print(f"\n第一和第二名的差异:")
        if len(results) >= 2:
            diff = results[0]['score'] - results[1]['score']
            print(f"  {diff:.4f} ({diff*100:.2f}%)")

if __name__ == "__main__":
    test_improved_search()
