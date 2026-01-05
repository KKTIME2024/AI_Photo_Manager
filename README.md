# AI 照片管理器 - 操作手册

## 系统概述

AI 照片管理器是一个基于 CLIP 模型和 Faiss 向量数据库的智能照片搜索系统，支持通过文本描述搜索相关图片。

## 环境设置

### 1. 虚拟环境激活

在 Windows PowerShell 中激活虚拟环境：

```powershell
.nvcriptsctivate.ps1
```

### 2. 依赖安装

系统已包含所有必要依赖，主要包括：
- PyTorch 1.13.1 (CUDA 11.8)
- CLIP 模型
- Faiss (CPU 或 GPU 版本)
- PIL、numpy 等辅助库

## 目录结构

```
AI_Photo_Manager/
├── batch_index.py       # 批量索引构建脚本
├── config.py            # 系统配置文件
├── feature_extractor.py # 特征提取模块
├── simple_search.py     # 简单搜索脚本
├── vector_db.py         # 向量数据库模块
├── env/                 # 虚拟环境
├── photos/              # 照片存储目录
├── indices/             # 索引存储目录
├── test/                # 测试文件目录
└── README.md            # 操作手册
```

## 核心功能使用

### 1. 批量索引构建

#### 功能说明
将 `photos` 目录下的所有图片提取特征并构建 Faiss 向量索引。

#### 使用方法

```powershell
python batch_index.py
```

#### 执行流程
1. 扫描 `photos` 目录下的所有图片文件
2. 使用 CLIP 模型批量提取图片特征
3. 构建 Faiss 向量索引
4. 保存索引文件到 `indices` 目录

#### 输出示例
```
扫描目录: D:\01_Development\AI_Photo_Manager\photos
找到 100 张图片
正在提取图片特征...
成功提取 98 张图片的特征
正在构建索引...
索引已保存到: D:\01_Development\AI_Photo_Manager\indices\photo_index

索引统计:
- 图片数量: 98
- 特征维度: 512
- 索引类型: IndexFlatIP
```

### 2. 图片搜索

#### 功能说明
通过文本描述搜索相似的图片。

#### 使用方法

```powershell
python simple_search.py
```

#### 交互流程
1. 系统启动后显示欢迎界面
2. 输入搜索文本（支持中文和英文）
3. 系统返回最相似的图片列表
4. 输入 `quit` 退出系统

#### 交互示例
```
📸 智能照片搜索系统
========================================

输入搜索内容（输入 'quit' 退出）:
> 一只可爱的小狗

搜索: '一只可爱的小狗'
------------------------------
1. dog1.jpg (相似度: 0.856)
   路径: D:\01_Development\AI_Photo_Manager\photos\dog1.jpg
2. dog2.jpg (相似度: 0.823)
   路径: D:\01_Development\AI_Photo_Manager\photos\dog2.jpg
...
```

## 配置说明

配置文件 `config.py` 包含系统的核心配置：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| DEVICE | 运行设备（cuda/cpu） | "cuda" (如果可用) |
| PROJECT_ROOT | 项目根目录 | 当前脚本所在目录 |
| MODEL_NAME | CLIP 模型名称 | "ViT-B/32" |
| BATCH_SIZE | 批量处理大小 | 16 |
| PHOTO_DIR | 照片存储目录 | ./photos |
| INDEX_DIR | 索引存储目录 | ./indices |
| VECTOR_DIM | 特征向量维度 | 512 |
| TOP_K | 搜索结果数量 | 10 |

## 注意事项

1. **图片格式支持**：系统支持 .jpg, .jpeg, .png, .bmp 格式的图片
2. **GPU 加速**：系统默认使用 GPU 加速特征提取，如无 GPU 会自动切换到 CPU
3. **首次运行**：首次运行会自动下载 CLIP 模型（约 300MB）
4. **索引更新**：当添加新图片后，需要重新运行 `batch_index.py` 更新索引
5. **搜索精度**：搜索结果的相似度分数范围为 [-1, 1]，分数越高表示相似度越高

## 测试功能

测试文件位于 `test/` 目录，包含：
- `verify_system.py`：系统功能完整性验证
- `test_search.py`：搜索功能测试
- `verify_faiss_gpu.py`：Faiss GPU 支持验证

运行测试示例：

```powershell
python test/verify_system.py
```

## 故障排除

### 1. 虚拟环境激活失败

**问题**：执行 `.nvcriptsctivate.ps1` 报错

**解决方案**：
```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### 2. 特征提取失败

**问题**：出现 "CUDA out of memory" 错误

**解决方案**：在 `config.py` 中减小 `BATCH_SIZE` 值

### 3. 搜索结果为空

**问题**：搜索时返回 "没有找到相关图片"

**解决方案**：
1. 确保 `photos` 目录下有图片
2. 确保已成功运行 `batch_index.py` 构建索引
3. 检查索引文件是否存在于 `indices` 目录

## 更新日志

### v1.0.0 (2026-01-05)
- 初始版本发布
- 支持批量图片索引构建
- 支持文本到图片的相似搜索
- 支持 GPU 加速特征提取
- 提供交互式搜索界面
