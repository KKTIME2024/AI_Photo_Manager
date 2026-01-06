import os
import numpy as np
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase

def test_temperature_scaling():
    """测试不同温度系数的效果"""
    Config.setup_dirs()
    
    print("=" * 60)
    print("测试不同温度系数的效果")
    print("=" * 60)
    
    extractor = FeatureExtractor()
    index_path = os.path.join(Config.INDEX_DIR, "photo_index")
    db = VectorDatabase(index_path)
    db.load()
    
    test_query = ("猫", "a photo of a cat")
    query_cn, query_en = test_query
    
    print(f"\n查询: '{query_cn}' -> '{query_en}'")
    print("=" * 60)
    
    query_features = extractor.extract_text_features(query_en)
    
    temperatures = [50, 100, 200, 500, 1000]
    
    for temp in temperatures:
        print(f"\n温度系数: {temp}")
        print("-" * 40)
        
        results = db.search(query_features, k=5, use_softmax=True, temperature=temp)
        
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename} (相似度: {result['score']:.4f} = {result['score']*100:.2f}%)")
        
        if len(results) > 1:
            score_range = results[0]['score'] - results[-1]['score']
            print(f"\n分数范围: {score_range:.4f}")
            print(f"区分度: {'高' if score_range > 0.5 else '中' if score_range > 0.2 else '低'}")

def test_all_results_softmax():
    """使用所有结果计算softmax"""
    Config.setup_dirs()
    
    print("\n" + "=" * 60)
    print("使用所有结果计算Softmax")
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
        
        # 获取所有结果
        all_results = db.search(query_features, k=db.index.ntotal, use_softmax=False)
        
        if not all_results:
            continue
        
        # 提取所有原始分数
        all_scores = np.array([r['score'] for r in all_results])
        
        # 计算softmax（使用所有结果）
        temperature = 100.0
        exp_scores = np.exp(all_scores * temperature / 100.0)
        softmax_scores = exp_scores / np.sum(exp_scores)
        
        # 更新结果
        for i, result in enumerate(all_results):
            result['softmax_score'] = float(softmax_scores[i])
        
        # 按softmax分数排序
        all_results.sort(key=lambda x: x['softmax_score'], reverse=True)
        
        print(f"\nTop 5 结果（使用所有结果计算softmax）:")
        for i, result in enumerate(all_results[:5], 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename}")
            print(f"     Softmax分数: {result['softmax_score']:.4f} = {result['softmax_score']*100:.2f}%")
            print(f"     原始分数: {result['score']:.4f}")
        
        if len(all_results) > 1:
            score_range = all_results[0]['softmax_score'] - all_results[4]['softmax_score']
            print(f"\n分数范围: {score_range:.4f}")
            print(f"区分度: {'高' if score_range > 0.5 else '中' if score_range > 0.2 else '低'}")

if __name__ == "__main__":
    test_temperature_scaling()
    test_all_results_softmax()
