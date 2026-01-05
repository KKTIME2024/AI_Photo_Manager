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
    
    # 提取查询文本特征
    query_features = extractor.extract_text_features(query_text)
    
    # 搜索
    results = db.search(query_features, k=top_k)
    
    return results

def interactive_search():
    """交互式搜索界面"""
    Config.setup_dirs()
    
    print("📸 智能照片搜索系统")
    print("=" * 40)
    
    while True:
        print("\n输入搜索内容（输入 'quit' 退出）:")
        try:
            query = input("> ").strip()
        except EOFError:
            break
        
        if query.lower() in ['quit', 'exit', 'q']:
            break
        
        if not query:
            continue
        
        print(f"\n搜索: '{query}'")
        print("-" * 30)
        
        results = search_photos(query)
        
        if not results:
            print("没有找到相关图片")
            continue
        
        for i, result in enumerate(results, 1):
            filename = os.path.basename(result['path'])
            print(f"{i}. {filename} (相似度: {result['score']:.3f})")
            print(f"   路径: {result['path']}")

if __name__ == "__main__":
    interactive_search()