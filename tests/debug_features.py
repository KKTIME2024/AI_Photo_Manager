import numpy as np
import torch
import clip
from PIL import Image
from config import Config


def debug_features():
    print("=" * 60)
    print("特征提取调试")
    print("=" * 60)

    device = Config.DEVICE
    model, preprocess = clip.load(Config.MODEL_NAME, device=device)

    print(f"\n模型: {Config.MODEL_NAME}")
    print(f"设备: {device}")
    print(f"向量维度: {Config.VECTOR_DIM}")

    # 使用跨平台路径
    test_dir = os.path.join(Config.PROJECT_ROOT, "photos", "test")
    test_images = [
        os.path.join(test_dir, "猫20250303-AKK01907-已增强-降噪.jpg"),
        os.path.join(test_dir, "牛排20250303-AKK01905-已增强-降噪.jpg"),
    ]

    for img_path in test_images:
        if not os.path.exists(img_path):
            print(f"\n跳过不存在的图片: {img_path}")
            continue

        print(f"\n{'='*60}")
        print(f"测试图片: {os.path.basename(img_path)}")
        print('=' * 60)

        image = preprocess(Image.open(img_path)).unsqueeze(0).to(device)

        with torch.no_grad():
            image_features = model.encode_image(image)

        print(f"\n特征形状: {image_features.shape}")
        print(f"特征范数 (L2): {torch.norm(image_features, dim=-1).item():.6f}")
        print(f"特征均值: {image_features.mean().item():.6f}")
        print(f"特征标准差: {image_features.std().item():.6f}")
        print(f"特征最小值: {image_features.min().item():.6f}")
        print(f"特征最大值: {image_features.max().item():.6f}")

        image_features_normalized = image_features / \
            image_features.norm(dim=-1, keepdim=True)
        print(
            f"\n归一化后范数: {torch.norm(image_features_normalized, dim=-1).item():.6f}")
        print(f"归一化后均值: {image_features_normalized.mean().item():.6f}")
        print(f"归一化后标准差: {image_features_normalized.std().item():.6f}")

        texts = [
            "a cat",
            "a steak",
            "an airplane",
            "a bird",
            "cosplay",
            "城市",
            "猫",
            "牛排"]
        text_inputs = clip.tokenize(texts).to(device)

        with torch.no_grad():
            text_features = model.encode_text(text_inputs)
            text_features_normalized = text_features / \
                text_features.norm(dim=-1, keepdim=True)

        print(f"\n文本特征形状: {text_features.shape}")
        print(f"文本特征范数 (L2): {torch.norm(text_features, dim=-1).tolist()}")

        print(f"\n{'='*60}")
        print("相似度测试 (使用归一化特征)")
        print('=' * 60)

        similarities = (100.0 * image_features_normalized @
                        text_features_normalized.T)
        softmax_similarities = similarities.softmax(dim=-1)

        print("\n原始相似度分数 (×100):")
        for i, text in enumerate(texts):
            score = similarities[0][i].item()
            print(f"  {text:15s}: {score:8.3f}")

        print("\nSoftmax相似度分数:")
        for i, text in enumerate(texts):
            score = softmax_similarities[0][i].item()
            print(f"  {text:15s}: {score:.6f}")

        print("\n余弦相似度 (不缩放):")
        cosine_sim = (image_features_normalized @ text_features_normalized.T)
        for i, text in enumerate(texts):
            score = cosine_sim[0][i].item()
            print(f"  {text:15s}: {score:.6f}")


if __name__ == "__main__":
    import os
    debug_features()
