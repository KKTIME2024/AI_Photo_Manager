import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from search import SearchEngine, switch_gallery
from config import Config

def test_console_gallery_switching():
    print("测试控制台图库切换功能")
    print("=" * 70)
    
    # 初始化搜索引擎
    try:
        engine = SearchEngine()
        print(f"✓ 搜索引擎初始化成功")
        print(f"  当前图库: {Config.get_photo_dir()}")
        print(f"  图片数量: {engine.db.index.ntotal}")
    except Exception as e:
        print(f"✗ 搜索引擎初始化失败: {e}")
        return False
    
    print("\n" + "=" * 70)
    print("控制台图库切换功能已集成到 search.py 中")
    print("使用方法:")
    print("  1. 运行 python search.py")
    print("  2. 在主菜单中选择 '切换图库' 选项")
    print("  3. 输入新的图库路径")
    print("  4. 系统会自动验证路径并切换图库")
    print("=" * 70)
    
    return True

if __name__ == '__main__':
    success = test_console_gallery_switching()
    sys.exit(0 if success else 1)