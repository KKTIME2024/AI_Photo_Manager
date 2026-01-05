import sys
import faiss

print('Python版本:', sys.version)
print('Faiss版本:', faiss.__version__)
print('Faiss模块路径:', faiss.__file__)
print('\nFaiss是否支持GPU:')
print('hasattr(faiss, "GpuIndexFlatIP"):', hasattr(faiss, 'GpuIndexFlatIP'))
print('hasattr(faiss, "StandardGpuResources"):', hasattr(faiss, 'StandardGpuResources'))
print('hasattr(faiss, "index_cpu_to_gpu"):', hasattr(faiss, 'index_cpu_to_gpu'))
print('hasattr(faiss, "gpu"):', hasattr(faiss, 'gpu'))
