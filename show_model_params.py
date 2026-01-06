import clip
import torch
from config import Config


def get_model_parameters():
    """获取当前CLIP模型的详细参数信息

    这个函数会加载CLIP模型并显示所有相关的参数信息，包括：
    - 基本信息（模型名称、设备、CUDA状态）
    - 模型结构（视觉编码器、文本编码器）
    - 参数统计（总参数数、可训练参数数、模型大小）
    - 特征维度（图像和文本特征维度）
    - 图像预处理参数
    - 文本处理参数
    - 视觉编码器参数
    - 系统配置参数
    - 向量数据库配置
    - 性能相关信息
    - 输入输出规格

    Returns:
        None (打印所有参数信息到控制台)
    """
    try:
        print("=" * 60)
        print("AI 照片管理器 - 模型参数详细信息")
        print("=" * 60)

        # 加载模型
        print(f"\n正在加载模型: {Config.MODEL_NAME}")
        device = Config.DEVICE
        model, preprocess = clip.load(Config.MODEL_NAME, device=device)

        # 基本信息
        print(f"\n【基本信息】")
        print(f"模型名称: {Config.MODEL_NAME}")
        print(f"运行设备: {device}")
        print(f"PyTorch版本: {torch.__version__}")
        print(f"CUDA可用: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA版本: {torch.version.cuda}")
            print(f"GPU设备: {torch.cuda.get_device_name(0)}")

        # 模型结构
        print(f"\n【模型结构】")
        print(f"模型类型: {type(model).__name__}")
        print(f"视觉编码器: {type(model.visual).__name__}")
        print(f"文本编码器: {type(model.transformer).__name__}")

        # 参数统计
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel()
                               for p in model.parameters() if p.requires_grad)

        print(f"\n【参数统计】")
        print(f"总参数数量: {total_params:,}")
        print(f"可训练参数: {trainable_params:,}")
        print(f"模型大小 (约): {total_params * 4 / 1024 / 1024:.2f} MB (float32)")

        # 特征维度
        print(f"\n【特征维度】")
        print(f"图像特征维度: {model.visual.output_dim}")
        print(f"文本特征维度: {model.visual.output_dim}")
        print(f"配置中的特征维度: {Config.VECTOR_DIM}")

        # 图像预处理参数
        print(f"\n【图像预处理参数】")
        print(f"输入图像大小: {preprocess.transforms[0].size}")
        print(f"归一化均值: {preprocess.transforms[-1].mean}")
        print(f"归一化标准差: {preprocess.transforms[-1].std}")
        print(f"预处理步骤数: {len(preprocess.transforms)}")

        # 文本处理参数
        print(f"\n【文本处理参数】")
        print(f"上下文长度: {model.context_length}")
        print(f"词汇表大小: {model.vocab_size}")
        print(f"Transformer层数: {model.transformer.layers}")
        print(f"隐藏层维度: {model.transformer.width}")
        print(f"注意力头数: {model.transformer.resblocks[0].attn.num_heads}")

        # 视觉编码器参数
        print(f"\n【视觉编码器参数】")
        print(f"视觉编码器层数: {model.visual.transformer.layers}")
        print(f"视觉编码器隐藏层维度: {model.visual.transformer.width}")
        print(
            f"视觉编码器注意力头数: {model.visual.transformer.resblocks[0].attn.num_heads}")
        print(f"视觉编码器输出维度: {model.visual.output_dim}")
        print(f"补丁大小: {model.visual.conv1.kernel_size}")
        print(f"补丁嵌入维度: {model.visual.conv1.out_channels}")

        # 配置参数
        print(f"\n【系统配置参数】")
        print(f"批量处理大小: {Config.BATCH_SIZE}")
        print(f"搜索返回结果数: {Config.TOP_K}")
        print(f"照片目录: {Config.PHOTO_DIR}")
        print(f"索引目录: {Config.INDEX_DIR}")

        # 向量数据库配置
        print(f"\n【向量数据库配置】")
        print(f"索引类型: IndexFlatIP (内积相似度)")
        print(f"向量归一化: L2归一化")
        print(f"相似度计算: 余弦相似度")

        # 性能相关信息
        print(f"\n【性能相关信息】")
        if torch.cuda.is_available():
            print(
                f"GPU内存使用: {torch.cuda.memory_allocated(0) / 1024 / 1024:.2f} MB")
            print(
                f"GPU内存缓存: {torch.cuda.memory_reserved(0) / 1024 / 1024:.2f} MB")

        # 模型输入输出规格
        print(f"\n【输入输出规格】")
        print(f"图像输入: (batch_size, 3, 224, 224)")
        print(f"文本输入: (batch_size, context_length)")
        print(f"图像特征输出: (batch_size, {model.visual.output_dim})")
        print(f"文本特征输出: (batch_size, {model.visual.output_dim})")

        print(f"\n" + "=" * 60)
        print("模型参数信息获取完成")
        print("=" * 60)

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    get_model_parameters()
