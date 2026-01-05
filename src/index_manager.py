from typing import List, Dict, Optional
import os
from datetime import datetime

class IndexManager:
    def __init__(self, metadata_path: str = "data/metadata/metadata.json",
                 enable_exif_extraction: bool = True):
        """初始化元数据管理器"""
        pass
    
    def add_image(self, image_path: str, vector_id: int, 
                  metadata: Dict = None) -> bool:
        """添加图片记录"""
        pass
    
    def add_images_batch(self, image_paths: List[str], vector_ids: List[int],
                        metadata_list: List[Dict] = None) -> List[bool]:
        """批量添加图片记录"""
        pass
    
    def remove_image(self, image_path: str, logical: bool = True) -> bool:
        """删除图片记录"""
        pass
    
    def remove_images_batch(self, image_paths: List[str], logical: bool = True) -> List[bool]:
        """批量删除图片记录"""
        pass
    
    def update_image(self, image_path: str, new_metadata: Dict) -> bool:
        """更新图片元数据"""
        pass
    
    def get_image_info(self, vector_id: int) -> Dict:
        """根据向量ID获取图片信息"""
        pass
    
    def get_image_info_by_path(self, image_path: str) -> Dict:
        """根据图片路径获取信息"""
        pass
    
    def get_active_images(self) -> List[Dict]:
        """获取所有活跃图片"""
        pass
    
    def extract_exif_metadata(self, image_path: str) -> Dict:
        """提取图片EXIF信息"""
        pass
    
    def search_metadata(self, query: Dict) -> List[Dict]:
        """根据元数据查询图片"""
        pass
