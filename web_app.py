from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import base64
from io import BytesIO
from PIL import Image
from search import SearchEngine
from config import Config
import uuid
from werkzeug.utils import secure_filename
import subprocess
import platform

app = Flask(__name__)
CORS(app)

engine = None
UPLOAD_FOLDER = 'temp_uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


def allowed_file(filename):
    return '.' in filename and filename.rsplit(
        '.', 1)[1].lower() in ALLOWED_EXTENSIONS


def get_engine():
    global engine
    if engine is None:
        engine = SearchEngine()
    return engine


@app.route('/')
def index():
    return send_file('templates/index.html')


@app.route('/api/search', methods=['POST'])
def search():
    data = request.json
    query_text = data.get('query', '')
    top_k = data.get('top_k', 8)

    if not query_text:
        return jsonify({'error': '请输入搜索词'}), 400

    search_engine = get_engine()
    results = search_engine.search(query_text, top_k=top_k, use_softmax=False)

    response_results = []
    for result in results:
        img_path = result['path']
        if os.path.exists(img_path):
            img = Image.open(img_path)
            img.thumbnail((300, 300))
            buffered = BytesIO()
            if img.mode == 'RGBA':
                img = img.convert('RGB')
            img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()

            response_results.append({
                'path': os.path.basename(img_path),
                'full_path': img_path,
                'score': f"{result['score']:.3f}",
                'image': f"data:image/jpeg;base64,{img_str}"
            })

    return jsonify({'results': response_results})


@app.route('/api/image', methods=['GET'])
def get_image():
    path = request.args.get('path')
    if path and os.path.exists(path):
        return send_file(path)
    return jsonify({'error': '图片不存在'}), 404


@app.route('/api/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return jsonify({'error': '没有上传文件'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '没有选择文件'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': '不支持的文件格式'}), 400

    # 生成唯一文件名
    file_ext = file.filename.rsplit('.', 1)[1].lower()
    unique_filename = f"{uuid.uuid4().hex}.{file_ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)

    # 保存文件
    file.save(filepath)

    # 返回文件路径
    return jsonify({
        'success': True,
        'filepath': filepath,
        'filename': unique_filename
    })


@app.route('/api/search/image', methods=['POST'])
def search_by_image():
    data = request.json
    image_path = data.get('image_path', '')
    top_k = data.get('top_k', 8)

    if not image_path:
        return jsonify({'error': '请提供图片路径'}), 400

    if not os.path.exists(image_path):
        return jsonify({'error': '图片文件不存在'}), 404

    search_engine = get_engine()
    results = search_engine.search_by_image(
        image_path, top_k=top_k, use_softmax=False)

    response_results = []
    for result in results:
        img_path = result['path']
        if os.path.exists(img_path):
            img = Image.open(img_path)
            img.thumbnail((300, 300))
            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()

            response_results.append({
                'path': os.path.basename(img_path),
                'full_path': img_path,
                'score': f"{result['score']:.3f}",
                'image': f"data:image/jpeg;base64,{img_str}"
            })

    return jsonify({'results': response_results})


@app.route('/api/search/hybrid', methods=['POST'])
def hybrid_search():
    data = request.json
    query_text = data.get('query_text', '')
    image_path = data.get('image_path', '')
    top_k = data.get('top_k', 8)
    text_weight = data.get('text_weight', 0.5)
    image_weight = data.get('image_weight', 0.5)

    if not query_text and not image_path:
        return jsonify({'error': '请提供文本或图片'}), 400

    if image_path and not os.path.exists(image_path):
        return jsonify({'error': '图片文件不存在'}), 404

    search_engine = get_engine()
    results = search_engine.hybrid_search(
        query_text=query_text,
        image_path=image_path,
        top_k=top_k,
        use_softmax=False,
        text_weight=text_weight,
        image_weight=image_weight
    )

    response_results = []
    for result in results:
        img_path = result['path']
        if os.path.exists(img_path):
            img = Image.open(img_path)
            img.thumbnail((300, 300))
            buffered = BytesIO()
            img.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()

            response_results.append({
                'path': os.path.basename(img_path),
                'full_path': img_path,
                'score': f"{result['score']:.3f}",
                'image': f"data:image/jpeg;base64,{img_str}"
            })

    return jsonify({'results': response_results})


@app.route('/api/image/view', methods=['POST'])
def view_image():
    data = request.json
    image_path = data.get('image_path', '')

    if not image_path:
        return jsonify({'error': '请提供图片路径'}), 400

    if not os.path.exists(image_path):
        return jsonify({'error': '图片文件不存在'}), 404

    try:
        if platform.system() == 'Windows':
            os.startfile(image_path)
        elif platform.system() == 'Darwin':  # macOS
            subprocess.run(['open', image_path])
        else:  # Linux
            subprocess.run(['xdg-open', image_path])

        return jsonify({'success': True, 'message': '图片已在本地软件中打开'})
    except Exception as e:
        return jsonify({'error': f'打开图片失败: {str(e)}'}), 500


@app.route('/api/image/explorer', methods=['POST'])
def show_in_explorer():
    data = request.json
    image_path = data.get('image_path', '')

    if not image_path:
        return jsonify({'error': '请提供图片路径'}), 400

    if not os.path.exists(image_path):
        return jsonify({'error': '图片文件不存在'}), 404

    try:
        if platform.system() == 'Windows':
            subprocess.run(
                ['explorer', '/select,', os.path.normpath(image_path)])
        elif platform.system() == 'Darwin':  # macOS
            subprocess.run(['open', '-R', image_path])
        else:  # Linux
            subprocess.run(['xdg-open', os.path.dirname(image_path)])

        return jsonify({'success': True, 'message': '已在资源管理器中显示'})
    except Exception as e:
        return jsonify({'error': f'打开资源管理器失败: {str(e)}'}), 500


@app.route('/api/gallery/info', methods=['GET'])
def get_gallery_info():
    """获取当前图库信息"""
    try:
        search_engine = get_engine()
        photo_dir = Config.get_photo_dir()

        return jsonify({
            'success': True,
            'photo_dir': photo_dir,
            'index_path': search_engine.index_path,
            'image_count': search_engine.db.index.ntotal if search_engine.db.index else 0,
            'vector_dim': Config.VECTOR_DIM
        })
    except Exception as e:
        return jsonify({'error': f'获取图库信息失败: {str(e)}'}), 500


@app.route('/api/gallery/switch', methods=['POST'])
def switch_gallery():
    """切换图库"""
    data = request.json
    new_photo_dir = data.get('photo_dir', '')

    if not new_photo_dir:
        return jsonify({'error': '请提供图库路径'}), 400

    if not os.path.isdir(new_photo_dir):
        return jsonify({'error': '图库路径不存在或不是目录'}), 400

    try:
        # 设置新的图库路径
        Config.set_photo_dir(new_photo_dir)

        # 重新加载搜索引擎
        global engine
        engine = SearchEngine()

        return jsonify({
            'success': True,
            'message': f'图库已切换到: {new_photo_dir}',
            'photo_dir': new_photo_dir,
            'image_count': engine.db.index.ntotal if engine.db.index else 0
        })
    except FileNotFoundError as e:
        return jsonify({
            'error': f'索引文件不存在，请先构建索引: {str(e)}',
            'need_index': True
        }), 404
    except Exception as e:
        return jsonify({'error': f'切换图库失败: {str(e)}'}), 500


@app.route('/api/gallery/set', methods=['POST'])
def set_gallery():
    """设置图库路径（不切换，只是设置配置）"""
    data = request.json
    photo_dir = data.get('photo_dir', '')

    if not photo_dir:
        return jsonify({'error': '请提供图库路径'}), 400

    if not os.path.isdir(photo_dir):
        return jsonify({'error': '图库路径不存在或不是目录'}), 400

    try:
        Config.set_photo_dir(photo_dir)
        return jsonify({
            'success': True,
            'message': f'图库路径已设置: {photo_dir}',
            'photo_dir': photo_dir
        })
    except Exception as e:
        return jsonify({'error': f'设置图库路径失败: {str(e)}'}), 500


@app.route('/api/gallery/check', methods=['POST'])
def check_gallery():
    """检查图库是否有索引"""
    data = request.json
    photo_dir = data.get('photo_dir', '')

    if not photo_dir:
        return jsonify({'error': '请提供图库路径'}), 400

    if not os.path.isdir(photo_dir):
        return jsonify({'error': '图库路径不存在或不是目录'}), 400

    try:
        index_path = Config.get_index_path(photo_dir)
        has_index = os.path.exists(f"{index_path}.faiss")

        return jsonify({
            'success': True,
            'has_index': has_index,
            'index_path': index_path
        })
    except Exception as e:
        return jsonify({'error': f'检查图库索引失败: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)
