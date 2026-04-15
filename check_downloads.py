import hashlib
from config import Config
import os

path = r'D:\Users\康嘉文\Downloads'
index_name = Config.get_index_name(path)
index_path = Config.get_index_path(path)

print(f'路径: {path}')
print(f'索引名称: {index_name}')
print(f'索引路径: {index_path}')
print(f'索引文件存在: {os.path.exists(index_path + ".faiss")}')