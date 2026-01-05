import torch
import clip
from PIL import Image
import os

# 创建一个简单的测试图像
def create_test_image():
    from PIL import Image, ImageDraw
    img = Image.new('RGB', (224, 224), color='white')
    d = ImageDraw.Draw(img)
    d.text((10, 10), "Test Image", fill=(0, 0, 0))
    img.save('test_image.png')
    return 'test_image.png'

def test_clip():
    print("正在测试CLIP安装...")
    
    # 检查设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    # 加载CLIP模型
    print("加载CLIP模型...")
    model, preprocess = clip.load("ViT-B/32", device=device)
    print("模型加载成功")
    
    # 显示可用模型
    print(f"可用的CLIP模型: {clip.available_models()}")
    
    # 创建测试图像
    test_image_path = create_test_image()
    
    # 预处理图像
    image = preprocess(Image.open(test_image_path)).unsqueeze(0).to(device)
    
    # 测试文本
    text = clip.tokenize(["a diagram", "a dog", "a cat", "a test image"]).to(device)
    
    # 进行推理
    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features = model.encode_text(text)
        
        logits_per_image, logits_per_text = model(image, text)
        probs = logits_per_image.softmax(dim=-1).cpu().numpy()
    
    print("\n推理结果:")
    print(f"图像特征形状: {image_features.shape}")
    print(f"文本特征形状: {text_features.shape}")
    print(f"预测概率: {probs}")
    print(f"最可能的类别: {'a diagram', 'a dog', 'a cat', 'a test image'}[probs.argmax()]")
    
    # 测试仅图像输入的功能（用户关心的场景）
    print("\n测试仅图像输入功能...")
    with torch.no_grad():
        # 仅使用图像编码器
        image_only_features = model.encode_image(image)
        image_only_features /= image_only_features.norm(dim=-1, keepdim=True)
    print(f"仅图像特征形状: {image_only_features.shape}")
    print("仅图像输入功能测试成功")
    
    # 清理
    os.remove(test_image_path)
    print("\nCLIP测试完成！")

if __name__ == "__main__":
    test_clip()
