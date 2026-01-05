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
        
        # 归一化向量（CLIP特征需要归一化） 
        faiss.normalize_L2(vectors) 
        
        # 添加到索引 
        self.index.add(vectors) 
        self.image_paths.extend(image_paths) 
        
    def search(self, query_vector, k=Config.TOP_K): 
        """搜索相似向量"""
        if self.index is None or self.index.ntotal == 0: 
            return [] 
        
        # 归一化查询向量 
        faiss.normalize_L2(query_vector) 
        
        # 搜索 
        distances, indices = self.index.search(query_vector, k) 
        
        # 返回结果 
        results = [] 
        for i, idx in enumerate(indices[0]): 
            if idx < len(self.image_paths): 
                results.append({ 
                    'path': self.image_paths[idx], 
                    'score': float(distances[0][i]), 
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
