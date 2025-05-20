import os
import requests
import gdown
import hashlib
from utils.logger import setup_logger

# مسار تخزين النموذج محلياً بعد تنزيله
MODEL_DIR = './model'
MODEL_NAME = 'fasterrcnn_fruit_model.pth'
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

# رابط ملف النموذج على Google Drive
# ملاحظة: استبدل DRIVE_FILE_ID برقم معرف الملف من رابط المشاركة
DRIVE_FILE_ID = '1Tizsvu1dyZmLRIfEiwGuCUr8ULOlomXz'  # مثال: '1a2b3c4d5e6f7g8h9i0j'

logger = setup_logger(__name__)

def verify_model_file(file_path, expected_size=None):
    """التحقق من سلامة ملف النموذج"""
    if not os.path.exists(file_path):
        return False
    
    if expected_size and os.path.getsize(file_path) != expected_size:
        return False
    return True

def download_model_from_drive():
    """تنزيل النموذج من Google Drive وتخزينه محلياً"""
    logger.info("Starting model download from Google Drive...")
    
    if not os.path.exists(MODEL_DIR):
        logger.debug(f"Creating model directory: {MODEL_DIR}")
        os.makedirs(MODEL_DIR, exist_ok=True)
    
    if os.path.exists(MODEL_PATH):
        logger.info(f"Model already exists at {MODEL_PATH}")
        return MODEL_PATH
    
    try:
        url = f'https://drive.google.com/uc?id={DRIVE_FILE_ID}'
        logger.debug(f"Downloading from URL: {url}")
        output = gdown.download(url, MODEL_PATH, quiet=False, resume=True)
        
        if output and verify_model_file(MODEL_PATH):
            size_mb = os.path.getsize(MODEL_PATH) / (1024*1024)
            logger.info(f"Model downloaded successfully. Size: {size_mb:.2f} MB")
            return MODEL_PATH
        else:
            logger.error("Model download failed or file is invalid")
            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)
            return None
    except Exception as e:
        logger.exception("Error during model download")
        return None

if __name__ == "__main__":
    download_model_from_drive()