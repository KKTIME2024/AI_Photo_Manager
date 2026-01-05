import sys
import os
import faiss
import torch

# 检查Python路径和faiss模块路径
print('Python版本:', sys.version)
print('Python路径:', sys.executable)
print('Faiss模块路径:', faiss.__file__)
print('当前工作目录:', os.getcwd())

# 检查环境变量
print('\n环境变量:')
for var in ['PATH', 'PYTHONPATH', 'CONDA_PREFIX']:
    if var in os.environ:
        print(f'{var}: {os.environ[var]}')

# 检查CUDA和GPU
print('\nCUDA和GPU信息:')
print('PyTorch是否可用CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA版本:', torch.version.cuda)
    print('CUDA设备数量:', torch.cuda.device_count())
    print('当前CUDA设备:', torch.cuda.current_device())
    print('CUDA设备名称:', torch.cuda.get_device_name(0))

# 检查faiss详细信息
print('\nFaiss详细信息:')
print('Faiss版本:', faiss.__version__)
print('Faiss是否支持GPU:', hasattr(faiss, 'GpuIndexFlatIP'))
print('Faiss模块内容:', dir(faiss))

# 尝试导入GPU模块
print('\n尝试导入GPU模块:')
try:
    from faiss import gpu
    print('成功导入faiss.gpu')
    print('faiss.gpu内容:', dir(gpu))
except Exception as e:
    print('导入faiss.gpu失败:', e)

# 尝试使用不同的GPU检测方法
print('\n其他GPU检测方法:')
print('是否有gpu模块:', hasattr(faiss, 'gpu'))
print('是否有StandardGpuResources:', hasattr(faiss, 'StandardGpuResources'))
print('是否有index_cpu_to_gpu:', hasattr(faiss, 'index_cpu_to_gpu'))
