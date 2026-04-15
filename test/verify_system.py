import os
import sys
import torch
import clip
from PIL import Image

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + '/..')

# 检查系统状态
print('📸 AI照片管理器系统验证')
print('=' * 50)

# 检查CUDA和GPU
print('\n1. CUDA和GPU状态:')
print('PyTorch是否可用CUDA:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('CUDA版本:', torch.version.cuda)
    print('CUDA设备数量:', torch.cuda.device_count())
    print('当前CUDA设备:', torch.cuda.current_device())
    print('CUDA设备名称:', torch.cuda.get_device_name(0))
else:
    print('⚠️  未检测到CUDA设备，将使用CPU')

# 检查CLIP模型
print('\n2. CLIP模型状态:')
try:
    # 加载CLIP模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    print('CLIP模型加载成功')
    print('模型名称:', "ViT-B/32")
    print('模型设备:', device)
    print('模型类型:', type(model))
    
    # 测试模型在GPU上运行
    if device == "cuda":
        print('\n3. 测试CLIP模型GPU加速:')
        # 创建一张测试图片
        test_image = Image.new('RGB', (224, 224), color='red')
        processed_image = preprocess(test_image).unsqueeze(0).to(device)
        
        # 测量特征提取时间
        import time
        start_time = time.time()
        with torch.no_grad():
            features = model.encode_image(processed_image)
        end_time = time.time()
        
        print('图像特征提取成功，耗时:', end_time - start_time, '秒')
        print('特征形状:', features.shape)
        print('特征设备:', features.device)
        print('✅ CLIP模型成功在GPU上运行')
        
except Exception as e:
    print('CLIP模型加载或测试失败:', e)

# 检查Faiss
print('\n4. Faiss状态:')
try:
    import faiss
    print('Faiss版本:', faiss.__version__)
    print('Faiss模块路径:', faiss.__file__)
    print('Faiss索引类型:', [item for item in dir(faiss) if item.startswith('Index')][:10])
    
    # 测试Faiss索引创建
    index = faiss.IndexFlatIP(512)
    print('✅ Faiss CPU索引创建成功')
    
except Exception as e:
    print('Faiss加载或测试失败:', e)

# 检查配置文件
print('\n5. 配置文件状态:')
try:
    from config import Config
    print('配置文件加载成功')
    print('设备配置:', Config.DEVICE)
    print('项目根目录:', Config.PROJECT_ROOT)
    print('模型名称:', Config.MODEL_NAME)
    print('照片目录:', Config.DEFAULT_PHOTO_DIR)
    print('索引目录:', Config.INDEX_DIR)
    
    # 创建必要的目录
    Config.setup_dirs()
    print('✅ 必要目录创建成功')
    
except Exception as e:
    print('配置文件加载或测试失败:', e)

print('\n' + '=' * 50)
print('系统验证完成！')
print('虽然当前使用的是faiss-cpu版本，但CLIP模型可以在GPU上运行以加速特征提取。')
