import os
import numpy as np
import torch
import clip
from PIL import Image
from config import Config
from vector_db import VectorDatabase

def analyze_cosplay_image():
    print("=" * 60)
    print("深入分析cosplay图片特征")
    print("=" * 60)
    
    device = Config.DEVICE
    model, preprocess = clip.load(Config.MODEL_NAME, device=device)
    
    index_path = os.path.join(Config.INDEX_DIR, "photo_index")
    db = VectorDatabase(index_path)
    db.load()
    
    cosplay_path = "d:\\01_Development\\AI_Photo_Manager\\photos\\test\\泉奈cosplay20250601-AKK03788-已增强-降噪.jpg"
    
    if not os.path.exists(cosplay_path):
        print(f"cosplay图片不存在: {cosplay_path}")
        return
    
    print(f"\n分析图片: {os.path.basename(cosplay_path)}")
    print("-" * 60)
    
    image = preprocess(Image.open(cosplay_path)).unsqueeze(0).to(device)
    
    with torch.no_grad():
        cosplay_features = model.encode_image(image)
    
    cosplay_features_np = cosplay_features.cpu().numpy()
    
    print(f"\ncosplay图片特征统计:")
    print(f"- 特征范数 (L2): {np.linalg.norm(cosplay_features_np):.6f}")
    print(f"- 特征均值: {cosplay_features_np.mean():.6f}")
    print(f"- 特征标准差: {cosplay_features_np.std():.6f}")
    print(f"- 特征最小值: {cosplay_features_np.min():.6f}")
    print(f"- 特征最大值: {cosplay_features_np.max():.6f}")
    
    cosplay_features_normalized = cosplay_features / cosplay_features.norm(dim=-1, keepdim=True)
    print(f"\n归一化后:")
    print(f"- 特征范数: {torch.norm(cosplay_features_normalized, dim=-1).item():.6f}")
    
    test_texts = ["猫", "牛排", "运输机", "鸟", "cosplay", "城市", "a cat", "a person", "anime", "character"]
    text_inputs = clip.tokenize(test_texts).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(text_inputs)
        text_features_normalized = text_features / text_features.norm(dim=-1, keepdim=True)
    
    print(f"\n{'='*60}")
    print("cosplay图片与不同文本的相似度")
    print('='*60)
    
    similarities = (cosplay_features_normalized @ text_features_normalized.T).squeeze()
    
    print("\n余弦相似度:")
    for i, text in enumerate(test_texts):
        score = similarities[i].item()
        print(f"  {text:15s}: {score:.6f}")
    
    print(f"\n{'='*60}")
    print("与其他图片对比")
    print('='*60)
    
    other_images = [
        ("猫", "d:\\01_Development\\AI_Photo_Manager\\photos\\test\\猫20250303-AKK01907-已增强-降噪.jpg"),
        ("牛排", "d:\\01_Development\\AI_Photo_Manager\\photos\\test\\安格斯牛排20250929-AKK07839.jpg"),
        ("鸟", "d:\\01_Development\\AI_Photo_Manager\\photos\\test\\白头鹎20250403-AKK00049-已增强-降噪.jpg"),
    ]
    
    for name, img_path in other_images:
        if not os.path.exists(img_path):
            continue
        
        print(f"\n{name}图片:")
        image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)
        
        with torch.no_grad():
            features = model.encode_image(image)
            features_normalized = features / features.norm(dim=-1, keepdim=True)
        
        similarities = (features_normalized @ text_features_normalized.T).squeeze()
        
        print(f"  余弦相似度:")
        for i, text in enumerate(test_texts):
            score = similarities[i].item()
            print(f"    {text:15s}: {score:.6f}")
    
    print(f"\n{'='*60}")
    print("特征向量分布分析")
    print('='*60)
    
    print("\ncosplay图片特征分布（前20个维度）:")
    for i in range(20):
        val = cosplay_features_normalized[0][i].item()
        print(f"  dim[{i:3d}]: {val:8.5f}")
    
    print(f"\n{'='*60}")
    print("可能的原因分析")
    print('='*60)
    
    print("""
1. **cosplay图片特征过于"通用"**:
   - 可能包含人脸、人物、服装等多种元素
   - 这些元素在CLIP的语义空间中非常常见
   - 导致与各种查询都有一定的相似度

2. **CLIP模型的特性**:
   - CLIP在训练时使用了大量多样化的数据
   - 人物/角色类图片的特征可能在语义空间中处于"中心"位置
   - 与各种概念都有一定的关联

3. **特征归一化后的数值范围**:
   - 归一化后，所有向量的范数都是1
   - 余弦相似度的范围是[-1, 1]
   - 但CLIP的余弦相似度通常在[0, 0.4]之间
   - 这导致分数区分度不高

4. **可能的解决方案**:
   - 使用更大的温度系数（temperature）来放大差异
   - 尝试不同的相似度度量方式（如L2距离）
   - 使用更具体的查询词（如"一只猫"而不是"猫"）
   - 考虑使用其他模型（如OpenCLIP或更专业的图像检索模型）
    """)

if __name__ == "__main__":
    analyze_cosplay_image()
