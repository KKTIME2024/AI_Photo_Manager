import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from search import SearchEngine
from config import Config

def test_gallery_switching():
    print("测试图库切换功能")
    print("=" * 70)
    
    # 测试1: 获取当前图库信息
    print("\n测试1: 获取当前图库信息")
    print("-" * 70)
    try:
        engine = SearchEngine()
        photo_dir = Config.get_photo_dir()
        print(f"当前图库路径: {photo_dir}")
        print(f"当前索引路径: {engine.index_path}")
        print(f"图片数量: {engine.db.index.ntotal}")
        print("✓ 测试1通过")
    except Exception as e:
        print(f"✗ 测试1失败: {e}")
        return False
    
    # 测试2: 切换到不存在的路径
    print("\n测试2: 切换到不存在的路径")
    print("-" * 70)
    try:
        engine.reload_gallery(r'D:\nonexistent\path')
        print("✗ 测试2失败: 应该抛出异常")
        return False
    except FileNotFoundError as e:
        print(f"✓ 正确抛出异常: {e}")
        print("✓ 测试2通过")
    except Exception as e:
        print(f"✗ 测试2失败: 意外的异常: {e}")
        return False
    
    # 测试3: 切换到没有索引的有效路径
    print("\n测试3: 切换到没有索引的有效路径")
    print("-" * 70)
    try:
        engine.reload_gallery(r'D:\01_Development\AI_Photo_Manager\photos')
        print("✗ 测试3失败: 应该抛出异常")
        return False
    except FileNotFoundError as e:
        print(f"✓ 正确抛出异常: {e}")
        print("✓ 测试3通过")
    except Exception as e:
        print(f"✗ 测试3失败: 意外的异常: {e}")
        return False
    
    # 测试4: 切换回有索引的路径
    print("\n测试4: 切换回有索引的路径")
    print("-" * 70)
    try:
        success = engine.reload_gallery(r'D:\01_Development\AI_Photo_Manager\photos\test')
        if success:
            print(f"✓ 图库切换成功")
            print(f"✓ 新索引路径: {engine.index_path}")
            print(f"✓ 图片数量: {engine.db.index.ntotal}")
            print("✓ 测试4通过")
        else:
            print("✗ 测试4失败: 切换返回False")
            return False
    except Exception as e:
        print(f"✗ 测试4失败: {e}")
        return False
    
    # 测试5: 验证配置文件已更新
    print("\n测试5: 验证配置文件已更新")
    print("-" * 70)
    try:
        current_photo_dir = Config.get_photo_dir()
        expected_dir = r'D:\01_Development\AI_Photo_Manager\photos\test'
        if current_photo_dir == expected_dir:
            print(f"✓ 配置文件已更新: {current_photo_dir}")
            print("✓ 测试5通过")
        else:
            print(f"✗ 测试5失败: 配置文件未正确更新")
            print(f"  期望: {expected_dir}")
            print(f"  实际: {current_photo_dir}")
            return False
    except Exception as e:
        print(f"✗ 测试5失败: {e}")
        return False
    
    # 测试6: 验证索引路径计算
    print("\n测试6: 验证索引路径计算")
    print("-" * 70)
    try:
        test_path = r'D:\01_Development\AI_Photo_Manager\photos\test'
        expected_index_path = Config.get_index_path(test_path)
        print(f"测试路径: {test_path}")
        print(f"期望索引路径: {expected_index_path}")
        print(f"实际索引路径: {engine.index_path}")
        if engine.index_path == expected_index_path:
            print("✓ 索引路径计算正确")
            print("✓ 测试6通过")
        else:
            print("✗ 测试6失败: 索引路径计算不正确")
            return False
    except Exception as e:
        print(f"✗ 测试6失败: {e}")
        return False
    
    print("\n" + "=" * 70)
    print("所有测试通过！")
    print("=" * 70)
    return True

if __name__ == '__main__':
    success = test_gallery_switching()
    sys.exit(0 if success else 1)