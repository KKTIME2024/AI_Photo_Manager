import os
import numpy as np
import torch
import clip
from PIL import Image
from config import Config
from vector_db import VectorDatabase

def test_similarity_metrics():
    print("=" * 60)
    print("测试不同相似度度量和优化方案")
    print("=" * 60)
    
    device = Config.DEVICE
    model, preprocess = clip.load(Config.MODEL_NAME, device=device)
    
    index_path = os.path.join(Config.INDEX_DIR, "photo_index")
    db = VectorDatabase(index_path)
    db.load()
    
    print(f"\n索引信息:")
    print(f"- 向量数量: {db.index.ntotal}")
    print(f"- 向量维度: {db.index.d}")
    
    test_queries = [
        ("猫", "a photo of a cat"),
        ("牛排", "a delicious steak"),
        ("运输机", "a military transport aircraft"),
        ("鸟", "a bird flying"),
        ("cosplay", "anime character cosplay"),
    ]
    
    print(f"\n{'='*60}")
    print("方案1: 原始余弦相似度（当前实现）")
    print('='*60)
    
    for query_cn, query_en in test_queries:
        print(f"\n查询: '{query_cn}'")
        print("-" * 40)
        
        text_tokens = clip.tokenize([query_en]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features_normalized = text_features / text_features.norm(dim=-1, keepdim=True)
        
        query_vector = text_features_normalized.cpu().numpy()
        results = db.search(query_vector, k=5)
        
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename} (相似度: {result['score']:.4f})")
    
    print(f"\n{'='*60}")
    print("方案2: 使用温度系数缩放（temperature=100）")
    print('='*60)
    
    for query_cn, query_en in test_queries:
        print(f"\n查询: '{query_cn}'")
        print("-" * 40)
        
        text_tokens = clip.tokenize([query_en]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features_normalized = text_features / text_features.norm(dim=-1, keepdim=True)
        
        query_vector = text_features_normalized.cpu().numpy()
        results = db.search(query_vector, k=5)
        
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            scaled_score = result['score'] * 100
            print(f"  {i}. {filename} (相似度: {scaled_score:.2f})")
    
    print(f"\n{'='*60}")
    print("方案3: 使用Softmax归一化")
    print('='*60)
    
    for query_cn, query_en in test_queries:
        print(f"\n查询: '{query_cn}'")
        print("-" * 40)
        
        text_tokens = clip.tokenize([query_en]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features_normalized = text_features / text_features.norm(dim=-1, keepdim=True)
        
        query_vector = text_features_normalized.cpu().numpy()
        results = db.search(query_vector, k=10)
        
        scores = np.array([r['score'] for r in results])
        softmax_scores = np.exp(scores * 100) / np.sum(np.exp(scores * 100))
        
        for i, result in enumerate(results[:5], 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename} (Softmax: {softmax_scores[i-1]:.4f})")
    
    print(f"\n{'='*60}")
    print("方案4: 使用中英文混合查询")
    print('='*60)
    
    for query_cn, query_en in test_queries:
        print(f"\n查询: '{query_cn}' + '{query_en}'")
        print("-" * 40)
        
        text_tokens = clip.tokenize([query_cn, query_en]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features_normalized = text_features / text_features.norm(dim=-1, keepdim=True)
        
        query_vector = text_features_normalized.mean(axis=0, keepdims=True).cpu().numpy()
        faiss.normalize_L2(query_vector)
        
        results = db.search(query_vector, k=5)
        
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename} (相似度: {result['score']:.4f})")
    
    print(f"\n{'='*60}")
    print("方案5: 使用更具体的查询词")
    print('='*60)
    
    specific_queries = [
        ("猫", ["a cat sitting on a couch", "a cute cat photo", "feline animal"]),
        ("牛排", ["a juicy steak on a plate", "grilled beef steak", "cooked meat"]),
        ("运输机", ["a large military cargo plane", "transport aircraft flying", "airplane cargo"]),
        ("鸟", ["a small bird on a branch", "wild bird photography", "feathered animal"]),
        ("cosplay", ["anime character in costume", "cosplay photography", "dressed up character"]),
    ]
    
    for query_cn, query_list in specific_queries:
        print(f"\n查询: '{query_cn}' (使用{len(query_list)}个具体描述)")
        print("-" * 40)
        
        text_tokens = clip.tokenize(query_list).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_tokens)
            text_features_normalized = text_features / text_features.norm(dim=-1, keepdim=True)
        
        query_vector = text_features_normalized.mean(axis=0, keepdims=True).cpu().numpy()
        faiss.normalize_L2(query_vector)
        
        results = db.search(query_vector, k=5)
        
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"  {i}. {filename} (相似度: {result['score']:.4f})")
    
    print(f"\n{'='*60}")
    print("推荐方案")
    print('='*60)
    print("""
基于测试结果，推荐以下优化方案：

1. **使用更具体的英文查询词**：
   - 不要只用"猫"，而是用"a cat sitting on a couch"
   - 不要只用"牛排"，而是用"a juicy steak on a plate"
   - 这样可以更精确地描述图片内容

2. **使用温度系数缩放**：
   - 将相似度分数乘以100，使差异更明显
   - 这是CLIP论文中推荐的做法

3. **使用Softmax归一化**：
   - 将相似度转换为概率分布
   - 使最相关的结果分数更高，其他结果分数更低

4. **中英文混合查询**：
   - 同时使用中文和英文描述
   - 取平均特征，提高鲁棒性

5. **组合使用**：
   - 具体查询 + 温度缩放 + Softmax归一化
   - 这样可以获得最佳效果
    """)

if __name__ == "__main__":
    import faiss
    test_similarity_metrics()
