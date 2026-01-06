import numpy as np
import faiss
import pickle
import os
from config import Config


class VectorDatabase:
    def __init__(self, index_path=None):
        self.index_path = index_path
        self.index = None
        self.image_paths = []

    def create_index(self, dimension=Config.VECTOR_DIM):
        """创建FAISS索引"""
        self.index = faiss.IndexFlatIP(dimension)  # 内积相似度
        return self.index

    def add_vectors(self, vectors, image_paths):
        """添加向量到索引"""
        if self.index is None:
            self.create_index(vectors.shape[1])
        # 确保向量是float32类型
        vectors = vectors.astype('float32')
        # 归一化向量（CLIP特征需要归一化）
        faiss.normalize_L2(vectors)
        # 添加到索引
        self.index.add(vectors)
        self.image_paths.extend(image_paths)

    def search(self, query_vector, k=Config.TOP_K, use_softmax=True, temperature=100.0):
        """搜索相似向量
        
        Args:
            query_vector: 查询向量
            k: 返回前k个结果
            use_softmax: 是否使用softmax归一化分数（推荐True，提高区分度）
            temperature: 温度系数，用于放大相似度差异（推荐100.0）
        """
        if self.index is None or self.index.ntotal == 0:
            return []
        # 确保查询向量是float32类型
        query_vector = query_vector.astype('float32')
        # 归一化查询向量
        faiss.normalize_L2(query_vector)
        # 搜索
        distances, indices = self.index.search(query_vector, k)
        # 返回结果
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1 and idx < len(self.image_paths):
                raw_score = float(distances[0][i])
                
                if use_softmax:
                    # 使用softmax归一化，提高区分度
                    # 需要获取所有结果的分数来计算softmax
                    all_scores = distances[0][indices[0] != -1]
                    if len(all_scores) > 0:
                        # 应用温度系数并计算softmax
                        exp_scores = np.exp(all_scores * temperature / 100.0)
                        softmax_scores = exp_scores / np.sum(exp_scores)
                        # 找到当前结果的softmax分数
                        valid_indices = indices[0][indices[0] != -1]
                        current_idx = np.where(valid_indices == idx)[0]
                        if len(current_idx) > 0:
                            score = float(softmax_scores[current_idx[0]])
                        else:
                            score = 0.0
                    else:
                        score = 0.0
                else:
                    # 使用原始余弦相似度
                    score = raw_score
                
                results.append({
                    'path': self.image_paths[idx],
                    'score': score,
                    'raw_score': raw_score,
                    'rank': i + 1
                })
        return results

    def save(self, path=None):
        """保存索引和路径映射"""
        if path is None:
            path = self.index_path
        if path is None:
            raise ValueError("需要指定保存路径")
        # 保存FAISS索引
        faiss.write_index(self.index, f"{path}.faiss")
        # 保存路径映射
        with open(f"{path}_paths.pkl", "wb") as f:
            pickle.dump(self.image_paths, f)

    def load(self, path=None):
        """加载索引和路径映射"""
        if path is None:
            path = self.index_path
        if path is None:
            raise ValueError("需要指定加载路径")
        # 加载FAISS索引
        self.index = faiss.read_index(f"{path}.faiss")
        # 加载路径映射
        with open(f"{path}_paths.pkl", "rb") as f:
            self.image_paths = pickle.load(f)
