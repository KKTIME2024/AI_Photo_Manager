import requests
import json
import os
import time

BASE_URL = "http://127.0.0.1:5000"

def test_text_search():
    """测试文本搜索功能"""
    print("\n=== 测试文本搜索 ===")
    response = requests.post(f"{BASE_URL}/api/search", json={
        "query": "bird",
        "top_k": 3
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"✓ 文本搜索成功，找到 {len(data['results'])} 个结果")
        if data['results']:
            print(f"  第一个结果: {data['results'][0]['path']}")
            return data['results'][0]['full_path']
    else:
        print(f"✗ 文本搜索失败: {response.text}")
    return None

def test_image_search():
    """测试图片搜索功能"""
    print("\n=== 测试图片搜索 ===")
    
    # 首先上传一张测试图片
    test_image_path = "temp_uploads/test.jpg"
    if not os.path.exists(test_image_path):
        print(f"✗ 测试图片不存在: {test_image_path}")
        return None
    
    response = requests.post(f"{BASE_URL}/api/search/image", json={
        "image_path": test_image_path,
        "top_k": 3
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"✓ 图片搜索成功，找到 {len(data['results'])} 个结果")
        if data['results']:
            print(f"  第一个结果: {data['results'][0]['path']}")
            return data['results'][0]['full_path']
    else:
        print(f"✗ 图片搜索失败: {response.text}")
    return None

def test_hybrid_search():
    """测试混合检索功能"""
    print("\n=== 测试混合检索 ===")
    
    test_image_path = "temp_uploads/test.jpg"
    if not os.path.exists(test_image_path):
        print(f"✗ 测试图片不存在: {test_image_path}")
        return None
    
    # 测试不同的权重组合
    test_cases = [
        {"text_weight": 0.3, "image_weight": 0.7, "desc": "文本30%，图片70%"},
        {"text_weight": 0.7, "image_weight": 0.3, "desc": "文本70%，图片30%"},
        {"text_weight": 0.5, "image_weight": 0.5, "desc": "文本50%，图片50%"},
    ]
    
    for test_case in test_cases:
        response = requests.post(f"{BASE_URL}/api/search/hybrid", json={
            "query_text": "bird",
            "image_path": test_image_path,
            "top_k": 3,
            "text_weight": test_case["text_weight"],
            "image_weight": test_case["image_weight"]
        })
        
        if response.status_code == 200:
            data = response.json()
            print(f"✓ {test_case['desc']} 搜索成功，找到 {len(data['results'])} 个结果")
            if data['results']:
                return data['results'][0]['full_path']
        else:
            print(f"✗ {test_case['desc']} 搜索失败: {response.text}")
    
    return None

def test_view_original_image(image_path):
    """测试查看原图功能"""
    print("\n=== 测试查看原图功能 ===")
    
    if not image_path:
        print("✗ 没有可用的图片路径")
        return False
    
    response = requests.post(f"{BASE_URL}/api/image/view", json={
        "image_path": image_path
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"✓ 查看原图成功: {data.get('message', 'OK')}")
        print(f"  提示: 请检查本地图片查看器是否已打开图片")
        return True
    else:
        print(f"✗ 查看原图失败: {response.text}")
        return False

def test_show_in_explorer(image_path):
    """测试在资源管理器中显示功能"""
    print("\n=== 测试在资源管理器中显示功能 ===")
    
    if not image_path:
        print("✗ 没有可用的图片路径")
        return False
    
    response = requests.post(f"{BASE_URL}/api/image/explorer", json={
        "image_path": image_path
    })
    
    if response.status_code == 200:
        data = response.json()
        print(f"✓ 在资源管理器中显示成功: {data.get('message', 'OK')}")
        print(f"  提示: 请检查资源管理器是否已打开并选中文件")
        return True
    else:
        print(f"✗ 在资源管理器中显示失败: {response.text}")
        return False

def test_weight_sync():
    """测试权重同步功能（通过前端测试）"""
    print("\n=== 测试权重同步功能 ===")
    print("提示: 请在浏览器中打开 http://127.0.0.1:5000")
    print("      进入混合检索标签页，拖动文本权重滑块")
    print("      验证图片权重是否自动调整为 100 - 文本权重")
    print("      例如：文本权重设为 70%，图片权重应自动变为 30%")
    return True

def test_error_handling():
    """测试错误处理"""
    print("\n=== 测试错误处理 ===")
    
    # 测试不存在的图片路径
    response = requests.post(f"{BASE_URL}/api/image/view", json={
        "image_path": "nonexistent/image.jpg"
    })
    if response.status_code == 404:
        print("✓ 正确处理不存在的图片路径")
    else:
        print("✗ 错误处理失败")
    
    # 测试空路径
    response = requests.post(f"{BASE_URL}/api/image/explorer", json={
        "image_path": ""
    })
    if response.status_code == 400:
        print("✓ 正确处理空路径")
    else:
        print("✗ 错误处理失败")

def main():
    print("=" * 50)
    print("AI Photo Manager 功能测试脚本")
    print("=" * 50)
    
    # 等待服务器启动
    print("\n等待服务器启动...")
    time.sleep(2)
    
    # 测试服务器连接
    try:
        response = requests.get(BASE_URL)
        if response.status_code == 200:
            print("✓ 服务器连接成功")
        else:
            print("✗ 服务器连接失败")
            return
    except requests.exceptions.ConnectionError:
        print("✗ 无法连接到服务器，请确保服务器已启动")
        print("  运行命令: python web_app.py")
        return
    
    # 运行测试
    image_path = None
    
    # 测试文本搜索
    result = test_text_search()
    if result:
        image_path = result
    
    # 测试图片搜索
    result = test_image_search()
    if result:
        image_path = result
    
    # 测试混合检索
    result = test_hybrid_search()
    if result:
        image_path = result
    
    # 测试查看原图
    if image_path:
        print(f"\n使用图片路径进行测试: {image_path}")
        test_view_original_image(image_path)
        time.sleep(2)
        test_show_in_explorer(image_path)
    else:
        print("\n警告: 没有可用的图片路径，跳过查看原图和资源管理器测试")
    
    # 测试权重同步
    test_weight_sync()
    
    # 测试错误处理
    test_error_handling()
    
    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)
    print("\n注意事项:")
    print("1. 查看原图和资源管理器功能会在本地打开窗口")
    print("2. 权重同步功能需要手动在浏览器中验证")
    print("3. 确保服务器正在运行: python web_app.py")

if __name__ == "__main__":
    main()
