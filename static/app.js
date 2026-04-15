const searchInput = document.getElementById('searchInput');
const searchBtn = document.getElementById('searchBtn');
const topK = document.getElementById('topK');
const topKValue = document.getElementById('topKValue');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
const tabBtns = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');
const imageInput = document.getElementById('imageInput');
const uploadArea = document.getElementById('uploadArea');
const uploadPlaceholder = document.querySelector('.upload-placeholder');
const imagePreview = document.getElementById('imagePreview');
const previewImg = document.getElementById('previewImg');
const removeBtn = document.getElementById('removeBtn');
const imageSearchBtn = document.getElementById('imageSearchBtn');

const hybridTextInput = document.getElementById('hybridTextInput');
const hybridImageInput = document.getElementById('hybridImageInput');
const hybridUploadArea = document.getElementById('hybridUploadArea');
const hybridUploadPlaceholder = document.querySelector('#hybridUploadArea .upload-placeholder');
const hybridImagePreview = document.getElementById('hybridImagePreview');
const hybridPreviewImg = document.getElementById('hybridPreviewImg');
const hybridRemoveBtn = document.getElementById('hybridRemoveBtn');
const hybridSearchBtn = document.getElementById('hybridSearchBtn');
const textWeight = document.getElementById('textWeight');
const textWeightValue = document.getElementById('textWeightValue');
const imageWeight = document.getElementById('imageWeight');
const imageWeightValue = document.getElementById('imageWeightValue');

const galleryPath = document.getElementById('galleryPath');
const switchGalleryBtn = document.getElementById('switchGalleryBtn');
const galleryModal = document.getElementById('galleryModal');
const closeModalBtn = document.getElementById('closeModalBtn');
const galleryPathInput = document.getElementById('galleryPathInput');
const checkGalleryBtn = document.getElementById('checkGalleryBtn');
const switchGalleryConfirmBtn = document.getElementById('switchGalleryConfirmBtn');
const recentPaths = document.getElementById('recentPaths');

let uploadedImagePath = '';
let hybridUploadedImagePath = '';
let recentGalleryPaths = JSON.parse(localStorage.getItem('recentGalleryPaths') || '[]');

topK.addEventListener('input', () => {
    topKValue.textContent = topK.value;
});

searchBtn.addEventListener('click', performSearch);
searchInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') {
        performSearch();
    }
});

tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
        const tab = btn.dataset.tab;
        tabBtns.forEach(b => b.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        btn.classList.add('active');
        document.getElementById(`${tab}-tab`).classList.add('active');
    });
});

uploadArea.addEventListener('click', () => {
    imageInput.click();
});

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadPlaceholder.style.borderColor = '#667eea';
    uploadPlaceholder.style.background = '#f8f9ff';
});

uploadArea.addEventListener('dragleave', (e) => {
    e.preventDefault();
    uploadPlaceholder.style.borderColor = '#ddd';
    uploadPlaceholder.style.background = '';
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadPlaceholder.style.borderColor = '#ddd';
    uploadPlaceholder.style.background = '';
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFileUpload(files[0]);
    }
});

imageInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFileUpload(e.target.files[0]);
    }
});

removeBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearImagePreview();
});

imageSearchBtn.addEventListener('click', performImageSearch);

textWeight.addEventListener('input', () => {
    const newValue = parseInt(textWeight.value);
    textWeightValue.textContent = newValue;
    imageWeight.value = 100 - newValue;
    imageWeightValue.textContent = 100 - newValue;
    updateHybridSearchButton();
});

imageWeight.addEventListener('input', () => {
    const newValue = parseInt(imageWeight.value);
    imageWeightValue.textContent = newValue;
    textWeight.value = 100 - newValue;
    textWeightValue.textContent = 100 - newValue;
    updateHybridSearchButton();
});

hybridUploadArea.addEventListener('click', () => {
    hybridImageInput.click();
});

hybridUploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    hybridUploadPlaceholder.style.borderColor = '#667eea';
    hybridUploadPlaceholder.style.background = '#f8f9ff';
});

hybridUploadArea.addEventListener('dragleave', (e) => {
    e.preventDefault();
    hybridUploadPlaceholder.style.borderColor = '#ddd';
    hybridUploadPlaceholder.style.background = '';
});

hybridUploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    hybridUploadPlaceholder.style.borderColor = '#ddd';
    hybridUploadPlaceholder.style.background = '';
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleHybridFileUpload(files[0]);
    }
});

hybridImageInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleHybridFileUpload(e.target.files[0]);
    }
});

hybridRemoveBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    clearHybridImagePreview();
});

hybridSearchBtn.addEventListener('click', performHybridSearch);

hybridTextInput.addEventListener('input', updateHybridSearchButton);

async function handleFileUpload(file) {
    if (!file.type.startsWith('image/')) {
        alert('请上传图片文件');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            uploadedImagePath = data.filepath;
            showImagePreview(URL.createObjectURL(file));
            imageSearchBtn.disabled = false;
        } else {
            alert('上传失败: ' + data.error);
        }
    } catch (error) {
        console.error('上传错误:', error);
        alert('上传失败，请稍后重试');
    }
}

function showImagePreview(url) {
    uploadPlaceholder.style.display = 'none';
    imagePreview.style.display = 'inline-block';
    previewImg.src = url;
}

function clearImagePreview() {
    uploadPlaceholder.style.display = 'block';
    imagePreview.style.display = 'none';
    previewImg.src = '';
    uploadedImagePath = '';
    imageInput.value = '';
    imageSearchBtn.disabled = true;
}

async function performSearch() {
    const query = searchInput.value.trim();
    if (!query) {
        alert('请输入搜索词');
        return;
    }

    loading.style.display = 'block';
    results.innerHTML = '';

    try {
        const response = await fetch('/api/search', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                query: query,
                top_k: parseInt(topK.value)
            })
        });

        const data = await response.json();

        if (data.error) {
            results.innerHTML = `<div class="no-results">${data.error}</div>`;
            return;
        }

        if (data.results.length === 0) {
            results.innerHTML = '<div class="no-results">没有找到相关图片</div>';
            return;
        }

        displayResults(data.results);
    } catch (error) {
        console.error('搜索错误:', error);
        results.innerHTML = '<div class="no-results">搜索失败，请稍后重试</div>';
    } finally {
        loading.style.display = 'none';
    }
}

async function loadGalleryInfo() {
    try {
        const response = await fetch('/api/gallery/info');
        const data = await response.json();
        
        if (data.success) {
            galleryPath.textContent = `图库路径: ${data.photo_dir}`;
            addToRecentPaths(data.photo_dir);
        }
    } catch (error) {
        console.error('加载图库信息失败:', error);
        galleryPath.textContent = '图库路径: 加载失败';
    }
}

function addToRecentPaths(path) {
    if (!recentGalleryPaths.includes(path)) {
        recentGalleryPaths.unshift(path);
        if (recentGalleryPaths.length > 5) {
            recentGalleryPaths.pop();
        }
        localStorage.setItem('recentGalleryPaths', JSON.stringify(recentGalleryPaths));
    }
}

function renderRecentPaths() {
    recentPaths.innerHTML = recentGalleryPaths.map(path => `
        <div class="recent-path" onclick="selectRecentPath('${path.replace(/\\/g, '\\\\')}')">
            ${path}
        </div>
    `).join('');
}

function selectRecentPath(path) {
    galleryPathInput.value = path;
}

switchGalleryBtn.addEventListener('click', () => {
    galleryModal.style.display = 'block';
    renderRecentPaths();
});

closeModalBtn.addEventListener('click', () => {
    galleryModal.style.display = 'none';
});

galleryModal.addEventListener('click', (e) => {
    if (e.target === galleryModal) {
        galleryModal.style.display = 'none';
    }
});

checkGalleryBtn.addEventListener('click', async () => {
    const path = galleryPathInput.value.trim();
    if (!path) {
        alert('请输入图库路径');
        return;
    }

    try {
        const response = await fetch('/api/gallery/check', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                photo_dir: path
            })
        });

        const data = await response.json();

        if (data.success) {
            if (data.has_index) {
                alert(`✓ 图库索引存在\n路径: ${data.index_path}`);
            } else {
                alert(`⚠ 图库索引不存在\n请先运行: python batch_index.py --photo-dir "${path}"`);
            }
        } else {
            alert('检查失败: ' + data.error);
        }
    } catch (error) {
        console.error('检查图库索引失败:', error);
        alert('检查失败，请稍后重试');
    }
});

switchGalleryConfirmBtn.addEventListener('click', async () => {
    const path = galleryPathInput.value.trim();
    if (!path) {
        alert('请输入图库路径');
        return;
    }

    if (!confirm(`确定要切换到图库:\n${path}\n\n注意：如果索引不存在，切换将失败。`)) {
        return;
    }

    try {
        const response = await fetch('/api/gallery/switch', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                photo_dir: path
            })
        });

        const data = await response.json();

        if (data.success) {
            alert(`✓ ${data.message}\n图片数量: ${data.image_count}`);
            galleryModal.style.display = 'none';
            loadGalleryInfo();
            results.innerHTML = '<div class="no-results">图库已切换，请重新搜索</div>';
        } else {
            alert('切换失败: ' + data.error);
        }
    } catch (error) {
        console.error('切换图库失败:', error);
        alert('切换失败，请稍后重试');
    }
});

loadGalleryInfo();

function displayResults(resultsData) {
    results.innerHTML = resultsData.map(result => {
        // 转义路径中的反斜杠，防止JavaScript字符串转义
        const escapedPath = result.full_path.replace(/\\/g, '\\\\');
        return `
        <div class="result-card">
            <img src="${result.image}" alt="${result.path}">
            <div class="result-info">
                <div class="filename">${result.path}</div>
                <div class="score">相似度: ${result.score}</div>
                <div class="action-buttons">
                    <button class="action-btn view-btn" onclick="viewOriginalImage('${escapedPath}')" title="查看原图">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path>
                            <circle cx="12" cy="12" r="3"></circle>
                        </svg>
                        查看原图
                    </button>
                    <button class="action-btn explorer-btn" onclick="showInExplorer('${escapedPath}')" title="在资源管理器中显示">
                        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path>
                        </svg>
                        资源管理器
                    </button>
                </div>
            </div>
        </div>
        `;
    }).join('');
}

async function viewOriginalImage(imagePath) {
    try {
        const response = await fetch('/api/image/view', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                image_path: imagePath
            })
        });

        const data = await response.json();

        if (data.error) {
            alert(data.error);
        }
    } catch (error) {
        console.error('查看原图错误:', error);
        alert('查看原图失败，请稍后重试');
    }
}

async function showInExplorer(imagePath) {
    try {
        const response = await fetch('/api/image/explorer', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                image_path: imagePath
            })
        });

        const data = await response.json();

        if (data.error) {
            alert(data.error);
        }
    } catch (error) {
        console.error('打开资源管理器错误:', error);
        alert('打开资源管理器失败，请稍后重试');
    }
}

async function performImageSearch() {
    if (!uploadedImagePath) {
        alert('请先上传图片');
        return;
    }

    loading.style.display = 'block';
    results.innerHTML = '';

    try {
        const response = await fetch('/api/search/image', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                image_path: uploadedImagePath,
                top_k: parseInt(topK.value)
            })
        });

        const data = await response.json();

        if (data.error) {
            results.innerHTML = `<div class="no-results">${data.error}</div>`;
            return;
        }

        if (data.results.length === 0) {
            results.innerHTML = '<div class="no-results">没有找到相似图片</div>';
            return;
        }

        displayResults(data.results);
    } catch (error) {
        console.error('搜索错误:', error);
        results.innerHTML = '<div class="no-results">搜索失败，请稍后重试</div>';
    } finally {
        loading.style.display = 'none';
    }
}

async function handleHybridFileUpload(file) {
    if (!file.type.startsWith('image/')) {
        alert('请上传图片文件');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/api/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            hybridUploadedImagePath = data.filepath;
            showHybridImagePreview(URL.createObjectURL(file));
            updateHybridSearchButton();
        } else {
            alert('上传失败: ' + data.error);
        }
    } catch (error) {
        console.error('上传错误:', error);
        alert('上传失败，请稍后重试');
    }
}

function showHybridImagePreview(url) {
    hybridUploadPlaceholder.style.display = 'none';
    hybridImagePreview.style.display = 'inline-block';
    hybridPreviewImg.src = url;
}

function clearHybridImagePreview() {
    hybridUploadPlaceholder.style.display = 'block';
    hybridImagePreview.style.display = 'none';
    hybridPreviewImg.src = '';
    hybridUploadedImagePath = '';
    hybridImageInput.value = '';
    updateHybridSearchButton();
}

function updateHybridSearchButton() {
    const hasText = hybridTextInput.value.trim() !== '';
    const hasImage = hybridUploadedImagePath !== '';
    hybridSearchBtn.disabled = !hasText && !hasImage;
}

async function performHybridSearch() {
    const queryText = hybridTextInput.value.trim();
    const hasImage = hybridUploadedImagePath !== '';

    if (!queryText && !hasImage) {
        alert('请输入文本或上传图片');
        return;
    }

    loading.style.display = 'block';
    results.innerHTML = '';

    try {
        const response = await fetch('/api/search/hybrid', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                query_text: queryText,
                image_path: hybridUploadedImagePath,
                top_k: parseInt(topK.value),
                text_weight: parseInt(textWeight.value) / 100,
                image_weight: parseInt(imageWeight.value) / 100
            })
        });

        const data = await response.json();

        if (data.error) {
            results.innerHTML = `<div class="no-results">${data.error}</div>`;
            return;
        }

        if (data.results.length === 0) {
            results.innerHTML = '<div class="no-results">没有找到相关图片</div>';
            return;
        }

        displayResults(data.results);
    } catch (error) {
        console.error('搜索错误:', error);
        results.innerHTML = '<div class="no-results">搜索失败，请稍后重试</div>';
    } finally {
        loading.style.display = 'none';
    }
}
