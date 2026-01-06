# 更新日志

## [feature/incremental-update] - 2026-01-06

### 新增功能
- **增量更新功能** ([incremental_update.py](file:///d:/01_Development/AI_Photo_Manager/incremental_update.py))
  - 支持只索引新增的图片，无需重建整个索引
  - 自动检测新文件并提取特征
  - 元数据管理（记录已索引文件列表）
  - 支持完全重建索引功能

### 技术实现
- 元数据文件存储在 `indices/metadata.json`
- 记录已索引文件的绝对路径
- 支持递归扫描照片目录
- 批量特征提取和索引更新

### 使用方法
```bash
# 增量更新（只索引新文件）
python incremental_update.py

# 完全重建索引
python incremental_update.py --rebuild

# 指定照片目录
python incremental_update.py --photo-dir /path/to/photos
```

### 测试结果
- ✅ 成功重建索引（13张图片）
- ✅ 成功增量更新（新增1张图片，索引总数14）
- ✅ 搜索功能正常，新图片可被检索

---

## [master] - 2026-01-06

### 核心优化
- **语言问题解决**：确认CLIP模型对英文支持远好于中文
- **搜索系统简化**：移除翻译模块，默认使用英文查询
- **工作区整理**：移动测试文件到 `tests/` 目录，删除冗余文件

### 文档更新
- 更新 [DEBUG_REPORT.md](file:///d:/01_Development/AI_Photo_Manager/DEBUG_REPORT.md)，明确语言是核心问题
- 更新 [README.md](file:///d:/01_Development/AI_Photo_Manager/README.md)，使用英文查询示例

### 技术改进
- Softmax 归一化（温度系数 500）提高分数区分度
- 简化搜索系统，只保留核心功能

---

## [master] - 2026-01-05

### 初始版本
- 基于CLIP模型和Faiss向量数据库的智能照片搜索系统
- 支持批量图片索引构建
- 支持文本到图片的相似搜索
- 支持GPU加速特征提取
- 提供交互式搜索界面
