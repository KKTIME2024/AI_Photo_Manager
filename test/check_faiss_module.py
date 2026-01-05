import faiss

print('Faiss模块路径:', faiss.__file__)
print('\nFaiss模块内容:')
for item in dir(faiss):
    if not item.startswith('_'):
        print(f'  - {item}')

# 检查是否有GPU相关功能
print('\nGPU相关功能检查:')
gpu_items = [item for item in dir(faiss) if 'gpu' in item.lower() or 'GPU' in item]
if gpu_items:
    print('找到GPU相关功能:', gpu_items)
else:
    print('未找到GPU相关功能')

# 尝试导入faiss的子模块
print('\n尝试导入子模块:')
try:
    from faiss import swigfaiss
    print('成功导入faiss.swigfaiss')
    print('swigfaiss内容:', [item for item in dir(swigfaiss) if not item.startswith('_')])
except Exception as e:
    print('导入faiss.swigfaiss失败:', e)
