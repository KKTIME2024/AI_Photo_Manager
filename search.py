import os
from config import Config
from feature_extractor import FeatureExtractor
from vector_db import VectorDatabase


class SearchEngine:
    def __init__(self, index_name=None):
        if index_name is None:
            self.index_path = Config.get_index_path()
        else:
            self.index_path = os.path.join(Config.INDEX_DIR, index_name)
        self.extractor = FeatureExtractor()
        self.db = VectorDatabase(self.index_path)

        if os.path.exists(f"{self.index_path}.faiss"):
            self.db.load()
        else:
            raise FileNotFoundError(f"索引文件不存在: {self.index_path}.faiss")

    def reload_gallery(self, photo_dir=None):
        """重新加载图库索引"""
        if photo_dir is None:
            photo_dir = Config.get_photo_dir()

        new_index_path = Config.get_index_path(photo_dir)

        # 创建新的数据库实例
        new_db = VectorDatabase(new_index_path)

        if os.path.exists(f"{new_index_path}.faiss"):
            new_db.load()
            self.db = new_db
            self.index_path = new_index_path
            return True
        else:
            raise FileNotFoundError(f"索引文件不存在: {new_index_path}.faiss")

    def search(self, query, top_k=10, use_softmax=True, temperature=100.0):
        """
        执行搜索

        Args:
            query: 查询文本（英文）
            top_k: 返回前k个结果
            use_softmax: 是否使用softmax归一化
            temperature: 温度系数（推荐100，小数据集使用较低值）

        Returns:
            搜索结果列表
        """
        # 提取查询特征
        query_features = self.extractor.extract_text_features(query)

        # 执行搜索
        results = self.db.search(
            query_features,
            k=top_k,
            use_softmax=use_softmax,
            temperature=temperature
        )

        return results

    def search_by_image(self, image_path, top_k=10,
                        use_softmax=True, temperature=100.0):
        """
        以图搜图

        Args:
            image_path: 查询图片路径
            top_k: 返回前k个结果
            use_softmax: 是否使用softmax归一化
            temperature: 温度系数（推荐100，小数据集使用较低值）

        Returns:
            搜索结果列表
        """
        # 提取查询图片特征
        query_features = self.extractor.extract_image_features(image_path)

        if query_features is None:
            return []

        # 执行搜索
        results = self.db.search(
            query_features,
            k=top_k,
            use_softmax=use_softmax,
            temperature=temperature
        )

        return results

    def hybrid_search(self, query_text, image_path, top_k=10, use_softmax=True,
                      temperature=100.0, text_weight=0.5, image_weight=0.5):
        """
        混合检索：结合文本和图片进行搜索

        Args:
            query_text: 查询文本（英文）
            image_path: 查询图片路径
            top_k: 返回前k个结果
            use_softmax: 是否使用softmax归一化
            temperature: 温度系数（推荐100，小数据集使用较低值）
            text_weight: 文本权重（0-1）
            image_weight: 图片权重（0-1）

        Returns:
            搜索结果列表
        """
        # 提取文本特征
        text_features = self.extractor.extract_text_features(query_text)

        # 提取图片特征
        image_features = self.extractor.extract_image_features(image_path)

        if text_features is None or image_features is None:
            return []

        # 归一化权重
        total_weight = text_weight + image_weight
        text_weight = text_weight / total_weight
        image_weight = image_weight / total_weight

        # 加权平均特征
        hybrid_features = text_weight * text_features + image_weight * image_features

        # 执行搜索
        results = self.db.search(
            hybrid_features,
            k=top_k,
            use_softmax=use_softmax,
            temperature=temperature
        )

        return results

    def search_with_details(self, query, top_k=10, temperature=100.0):
        """
        执行搜索并返回详细信息

        Args:
            query: 查询文本（英文）
            top_k: 返回前k个结果
            temperature: 温度系数（推荐100，小数据集使用较低值）

        Returns:
            包含详细信息的搜索结果
        """
        # 使用softmax搜索
        results_softmax = self.search(
            query,
            top_k=top_k,
            use_softmax=True,
            temperature=temperature)

        # 使用原始分数搜索
        results_raw = self.search(query, top_k=top_k, use_softmax=False)

        # 合并结果
        merged_results = []
        for i, (r_softmax, r_raw) in enumerate(
                zip(results_softmax, results_raw)):
            merged_results.append({
                'path': r_softmax['path'],
                'filename': os.path.basename(r_softmax['path']),
                'rank': i + 1,
                'softmax_score': r_softmax['score'],
                'raw_score': r_raw['score'],
                'softmax_percentage': r_softmax['score'] * 100,
            })

        return merged_results


def interactive_search():
    """交互式搜索界面"""
    Config.setup_dirs()

    print("=" * 70)
    print("📸 智能照片搜索系统")
    print("=" * 70)
    print("特性：")
    print("  ✓ 使用原始余弦相似度分数")
    print("  ✓ 不使用归一化，直接显示真实相似度")
    print("  ✓ 提供详细的结果分析")
    print("  ✓ 支持切换图库")
    print("=" * 70)

    try:
        engine = SearchEngine()
    except FileNotFoundError as e:
        print(f"错误: {e}")
        print("请先运行 python batch_index.py 构建索引")
        return

    print(f"\n索引已加载，包含 {engine.db.index.ntotal} 张图片")
    print(f"当前图库路径: {Config.get_photo_dir()}")

    while True:
        print("\n" + "=" * 70)
        print("命令选项：")
        print("  - 输入搜索内容进行搜索")
        print("  - 'switch' 或 'change': 切换图库")
        print("  - 'info': 显示当前图库信息")
        print("  - 'help': 查看帮助")
        print("  - 'quit': 退出")
        print("\n输入搜索内容或命令:")
        try:
            query = input("> ").strip()
        except EOFError:
            break

        if query.lower() in ['quit', 'exit', 'q']:
            break

        if query.lower() == 'help':
            print_help()
            continue

        if query.lower() in ['switch', 'change']:
            switch_gallery(engine)
            continue

        if query.lower() == 'info':
            show_gallery_info(engine)
            continue

        if not query:
            continue

        print(f"\n搜索: '{query}'")
        print("-" * 70)

        try:
            results = engine.search(query, top_k=5, use_softmax=False)

            if not results:
                print("没有找到相关图片")
                continue

            print(f"\n找到 {len(results)} 个结果:\n")

            for i, result in enumerate(results):
                print(f"【排名 {i + 1}】")
                print(f"  文件名: {os.path.basename(result['path'])}")
                print(f"  相似度分数: {result['score']:.4f}")
                print(f"  路径: {result['path']}")
                print()

            # 分析结果
            analyze_results_raw(results, query)

        except Exception as e:
            print(f"搜索出错: {e}")


def print_help():
    """打印帮助信息"""
    print("""
【帮助信息】

搜索示例（使用英文查询）：
  - person, people, man, woman
  - soldier, military, camouflage uniform
  - cat, bird, flower
  - aircraft, airplane
  - cosplay
  - night city
  - tall buildings
  - orange tabby cat

查询建议：
  ✓ 使用具体词汇（如"person"而非"human"）
  ✓ 使用描述性短语（如"people in military uniform"）
  ✓ 避免使用"human"和"human face"（模型理解有偏差）
  ✓ 尝试不同的表达方式（如"military" vs "soldier"）

优化说明：
  1. 使用原始余弦相似度分数
  2. 不使用归一化，直接显示真实相似度
  3. CLIP模型对某些词汇理解有偏差，建议使用具体词汇

分数说明：
  - 相似度分数：原始的余弦相似度，范围通常在0.1-0.4之间
  - 分数越高表示越相关

退出命令：
  - quit
  - exit
  - q
    """)


def analyze_results_raw(results, query):
    """分析原始分数的搜索结果"""
    print("=" * 70)
    print("结果分析:")
    print("-" * 70)

    if len(results) >= 2:
        score_range = results[0]['score'] - results[-1]['score']
        print(f"✓ 分数范围: {score_range:.4f}")

        if score_range > 0.15:
            print(f"✓ 区分度: 高（最相关结果非常突出）")
        elif score_range > 0.05:
            print(f"✓ 区分度: 中（最相关结果比较突出）")
        else:
            print(f"⚠ 区分度: 低（结果差异不大，可能需要更具体的查询）")

    first_second_diff = results[0]['score'] - results[1]['score']
    print(
        f"✓ 第一和第二名的差异: {first_second_diff:.4f} ({first_second_diff * 100:.2f}%)")

    if first_second_diff > 0.05:
        print(f"✓ 第一名明显优于第二名")
    elif first_second_diff > 0.01:
        print(f"⚠ 第一名略优于第二名")
    else:
        print(f"⚠ 第一名和第二名差异不大")

    # 检查cosplay图片
    cosplay_rank = None
    for i, result in enumerate(results):
        if 'cosplay' in result['path'].lower():
            cosplay_rank = i + 1
            break

    if cosplay_rank:
        print(f"✓ cosplay图片排在第{cosplay_rank}位（不影响主要结果）")
    else:
        print(f"✓ cosplay图片未出现在前{len(results)}名中")

    print("=" * 70)


def analyze_results(results, query):
    """分析搜索结果"""
    print("=" * 70)
    print("结果分析:")
    print("-" * 70)

    if len(results) >= 2:
        score_range = results[0]['softmax_score'] - \
            results[-1]['softmax_score']
        print(f"✓ 分数范围: {score_range:.4f}")

        if score_range > 0.3:
            print(f"✓ 区分度: 高（最相关结果非常突出）")
        elif score_range > 0.1:
            print(f"✓ 区分度: 中（最相关结果比较突出）")
        else:
            print(f"⚠ 区分度: 低（结果差异不大，可能需要更具体的查询）")

    first_second_diff = results[0]['softmax_score'] - \
        results[1]['softmax_score']
    print(
        f"✓ 第一和第二名的差异: {first_second_diff:.4f} ({first_second_diff*100:.2f}%)")

    if first_second_diff > 0.1:
        print(f"✓ 第一名明显优于第二名")
    elif first_second_diff > 0.05:
        print(f"✓ 第一名优于第二名")
    else:
        print(f"⚠ 第一名和第二名差异不大")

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


def switch_gallery(engine):
    """切换图库"""
    print("\n" + "=" * 70)
    print("切换图库")
    print("-" * 70)
    print(f"当前图库路径: {Config.get_photo_dir()}")
    print("\n请输入新的图库路径（或输入 'cancel' 取消）:")

    try:
        new_path = input("> ").strip()
    except EOFError:
        print("操作已取消")
        return

    if new_path.lower() == 'cancel':
        print("操作已取消")
        return

    if not new_path:
        print("路径不能为空")
        return

    if not os.path.isdir(new_path):
        print(f"错误: 路径不存在或不是目录: {new_path}")
        return

    try:
        # 设置新的图库路径
        Config.set_photo_dir(new_path)

        # 重新加载索引
        engine.reload_gallery(new_path)

        print(f"\n✓ 图库已切换到: {new_path}")
        print(f"✓ 索引已重新加载，包含 {engine.db.index.ntotal} 张图片")
    except FileNotFoundError as e:
        print(f"\n错误: {e}")
        print(f"请先为新图库构建索引: python batch_index.py --photo-dir {new_path}")
    except Exception as e:
        print(f"\n切换图库失败: {e}")


def show_gallery_info(engine):
    """显示当前图库信息"""
    print("\n" + "=" * 70)
    print("图库信息")
    print("-" * 70)
    print(f"图库路径: {Config.get_photo_dir()}")
    print(f"索引路径: {engine.index_path}")
    print(f"图片数量: {engine.db.index.ntotal}")
    print(f"特征维度: {Config.VECTOR_DIM}")
    print("=" * 70)


if __name__ == "__main__":
    interactive_search()
