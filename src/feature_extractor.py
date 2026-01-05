import clip 
import torch 
from PIL import Image 
import os 
from config import Config 

class FeatureExtractor: 
    def __init__(self, model_name=Config.MODEL_NAME): 
        self.device = Config.DEVICE 
        self.model, self.preprocess = clip.load(model_name, device=self.device) 
        
    def extract_image_features(self, image_path): 
        """提取单张图片特征"""
        try: 
            image = self.preprocess(Image.open(image_path)).unsqueeze(0).to(self.device) 
            with torch.no_grad(): 
                features = self.model.encode_image(image) 
            return features.cpu().numpy() 
        except Exception as e: 
            print(f"处理图片失败 {image_path}: {e}") 
            return None 
    
    def extract_text_features(self, text): 
        """提取文本特征"""
        text_tokens = clip.tokenize([text]).to(self.device) 
        with torch.no_grad(): 
            features = self.model.encode_text(text_tokens) 
        return features.cpu().numpy() 
    
    def batch_extract(self, image_paths, batch_size=Config.BATCH_SIZE): 
        """批量提取特征"""
        all_features = [] 
        valid_paths = [] 
        
        for i in range(0, len(image_paths), batch_size): 
            batch_paths = image_paths[i:i+batch_size] 
            batch_images = [] 
            
            for img_path in batch_paths: 
                try: 
                    image = Image.open(img_path) 
                    batch_images.append(self.preprocess(image)) 
                except Exception as e: 
                    print(f"跳过 {img_path}: {e}") 
                    continue 
            
            if batch_images: 
                batch_tensor = torch.stack(batch_images).to(self.device) 
                with torch.no_grad(): 
                    features = self.model.encode_image(batch_tensor) 
                all_features.append(features.cpu().numpy()) 
                valid_paths.extend(batch_paths[:len(batch_images)]) 
        
        if all_features: 
            return torch.cat([torch.from_numpy(f) for f in all_features], dim=0).numpy(), valid_paths 
        return None, []
