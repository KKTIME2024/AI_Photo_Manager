import os
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase

class ImprovedSearchEngine:
    def __init__(self, index_name="photo_index"):
        self.index_path = os.path.join(Config.INDEX_DIR, index_name)
        self.extractor = FeatureExtractor()
        self.db = VectorDatabase(self.index_path)
        
        if os.path.exists(f"{self.index_path}.faiss"):
            self.db.load()
        else:
            raise FileNotFoundError(f"索引文件不存在: {self.index_path}.faiss")
    
    def translate_query(self, query_cn):
        """将中文查询转换为更具体的英文查询"""
        query_map = {
            # 基础查询
            "猫": "a photo of a cat",
            "牛排": "a juicy steak on a plate",
            "运输机": "a military transport aircraft",
            "鸟": "a bird in nature",
            "cosplay": "anime character cosplay",
            "城市": "cityscape urban scene",
            "花": "beautiful flowers",
            "夜景": "night city lights",
            "相机": "camera equipment photography",
            
            # 扩展查询 - 飞机相关
            "飞机": "airplane",
            "军用飞机": "military aircraft",
            "运输机": "transport aircraft",
            "战斗机": "fighter jet",
            "客机": "passenger airplane",
            "直升机": "helicopter",
            "flight": "airplane flight",
            "plane": "airplane",
            "aircraft": "aircraft",
            
            # 扩展查询 - 动物相关
            "橘猫": "orange tabby cat",
            "狐狸": "fox animal",
            "鸟": "bird",
            "白头鹎": "bird",
            
            # 扩展查询 - 建筑相关
            "高楼大厦": "tall buildings skyscraper",
            "建筑": "architecture building",
            "城市": "cityscape",
            
            # 扩展查询 - 其他
            "狐狸女孩": "foxy girl anime character",
            "foxy girl": "foxy girl anime character",
        }
        
        return query_map.get(query_cn, query_cn)
    
    def search(self, query, top_k=10, use_softmax=True, temperature=500.0):
        """
        执行搜索
        
        Args:
            query: 查询文本（中文或英文）
            top_k: 返回前k个结果
            use_softmax: 是否使用softmax归一化
            temperature: 温度系数（推荐500）
        
        Returns:
            搜索结果列表
        """
        # 转换为英文查询
        query_en = self.translate_query(query)
        
        # 提取查询特征
        query_features = self.extractor.extract_text_features(query_en)
        
        # 执行搜索
        results = self.db.search(
            query_features,
            k=top_k,
            use_softmax=use_softmax,
            temperature=temperature
        )
        
        return results
    
    def search_with_details(self, query, top_k=10, temperature=500.0):
        """
        执行搜索并返回详细信息
        
        Args:
            query: 查询文本
            top_k: 返回前k个结果
            temperature: 温度系数
        
        Returns:
            包含详细信息的搜索结果
        """
        # 使用softmax搜索
        results_softmax = self.search(query, top_k=top_k, use_softmax=True, temperature=temperature)
        
        # 使用原始分数搜索
        results_raw = self.search(query, top_k=top_k, use_softmax=False)
        
        # 合并结果
        merged_results = []
        for i, (r_softmax, r_raw) in enumerate(zip(results_softmax, results_raw)):
            merged_results.append({
                'path': r_softmax['path'],
                'filename': os.path.basename(r_softmax['path']),
                'rank': i + 1,
                'softmax_score': r_softmax['score'],
                'raw_score': r_raw['score'],
                'softmax_percentage': r_softmax['score'] * 100,
            })
        
        return merged_results

def test_queries():
    """测试多个查询"""
    Config.setup_dirs()
    
    print("=" * 70)
    print("📸 搜索系统测试 - 中文查询优化")
    print("=" * 70)
    
    try:
        engine = ImprovedSearchEngine()
    except FileNotFoundError as e:
        print(f"错误: {e}")
        return
    
    print(f"\n索引已加载，包含 {engine.db.index.ntotal} 张图片\n")
    
    # 测试查询列表
    test_queries = [
        "军用飞机",
        "橘猫",
        "狐狸",
        "高楼大厦",
        "牛排",
        "飞机",
    ]
    
    for query in test_queries:
        print("=" * 70)
        print(f"搜索: '{query}'")
        print("-" * 70)
        
        # 获取翻译后的查询
        translated = engine.translate_query(query)
        print(f"翻译为: '{translated}'")
        print()
        
        try:
            results = engine.search_with_details(query, top_k=5, temperature=500.0)
            
            if not results:
                print("没有找到相关图片")
                continue
            
            print(f"找到 {len(results)} 个结果:\n")
            
            for result in results:
                print(f"【排名 {result['rank']}】")
                print(f"  文件名: {result['filename']}")
                print(f"  归一化分数: {result['softmax_score']:.4f} ({result['softmax_percentage']:.2f}%)")
                print(f"  原始分数: {result['raw_score']:.4f}")
                print()
            
            # 分析结果
            analyze_results(results, query)
            
        except Exception as e:
            print(f"搜索出错: {e}")
        
        print()

def analyze_results(results, query):
    """分析搜索结果"""
    print("-" * 70)
    
    if len(results) >= 2:
        score_range = results[0]['softmax_score'] - results[-1]['softmax_score']
        print(f"分数范围: {score_range:.4f}")
        
        if score_range > 0.3:
            print(f"区分度: 高（最相关结果非常突出）")
        elif score_range > 0.1:
            print(f"区分度: 中（最相关结果比较突出）")
        else:
            print(f"区分度: 低（结果差异不大，可能需要更具体的查询）")
    
    first_second_diff = results[0]['softmax_score'] - results[1]['softmax_score']
    print(f"第一和第二名的差异: {first_second_diff:.4f} ({first_second_diff*100:.2f}%)")
    
    # 检查cosplay图片
    cosplay_rank = None
    for r in results:
        if 'cosplay' in r['filename'].lower():
            cosplay_rank = r['rank']
            break
    
    if cosplay_rank:
        if cosplay_rank == 1:
            print(f"⚠ 注意: cosplay图片排在第1位（可能需要更具体的查询词）")
        else:
            print(f"✓ cosplay图片排在第{cosplay_rank}位（不影响主要结果）")

if __name__ == "__main__":
    test_queries()
