import faiss
import torch

print('Faiss版本:', faiss.__version__)
print('Faiss是否支持GPU:', hasattr(faiss, 'GpuIndexFlatIP'))
print('PyTorch是否可用CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA设备数量:', torch.cuda.device_count())
    print('当前CUDA设备:', torch.cuda.current_device())
    print('CUDA设备名称:', torch.cuda.get_device_name(0))

# 测试创建GPU索引
if hasattr(faiss, 'GpuIndexFlatIP') and torch.cuda.is_available():
    try:
        # 创建GPU资源
        res = faiss.StandardGpuResources()
        print('创建GPU资源成功')
        
        # 创建CPU索引
        index_cpu = faiss.IndexFlatIP(512)
        print('创建CPU索引成功')
        
        # 将CPU索引转换为GPU索引
        index_gpu = faiss.index_cpu_to_gpu(res, 0, index_cpu)
        print('GPU索引创建成功:', type(index_gpu).__name__)
        print('Faiss GPU加速可用')
        
        # 测试添加向量
        import numpy as np
        vectors = np.random.rand(10, 512).astype('float32')
        index_gpu.add(vectors)
        print('向GPU索引添加向量成功')
        print('GPU索引中向量数量:', index_gpu.ntotal)
        
    except Exception as e:
        print('测试GPU索引时出错:', e)