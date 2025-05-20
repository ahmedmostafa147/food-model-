import os
import requests
import gdown
import hashlib

# مسار تخزين النموذج محلياً بعد تنزيله
MODEL_DIR = './model'
MODEL_NAME = 'fasterrcnn_fruit_model.pth'
MODEL_PATH = os.path.join(MODEL_DIR, MODEL_NAME)

# رابط ملف النموذج على Google Drive
# ملاحظة: استبدل DRIVE_FILE_ID برقم معرف الملف من رابط المشاركة
DRIVE_FILE_ID = '15cko_-mSJQTi0SxMSRuYyPVqvaLOlhB0'  # مثال: '1a2b3c4d5e6f7g8h9i0j'

def verify_model_file(file_path, expected_size=None):
    """التحقق من سلامة ملف النموذج"""
    if not os.path.exists(file_path):
        return False
    
    if expected_size and os.path.getsize(file_path) != expected_size:
        return False
    return True

def download_model_from_drive():
    """تنزيل النموذج من Google Drive وتخزينه محلياً"""
    print("جاري تحميل النموذج من Google Drive...")
    
    # إنشاء مجلد للنموذج إذا لم يكن موجوداً
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR, exist_ok=True)
    
    # التحقق مما إذا كان النموذج موجوداً بالفعل
    if os.path.exists(MODEL_PATH):
        print(f"النموذج موجود بالفعل في {MODEL_PATH}")
        return MODEL_PATH
    
    try:
        # تنزيل الملف مع دعم استئناف التحميل
        url = f'https://drive.google.com/uc?id={DRIVE_FILE_ID}'
        output = gdown.download(url, MODEL_PATH, quiet=False, resume=True)
        
        # التحقق من نجاح التنزيل
        if output and verify_model_file(MODEL_PATH):
            print(f"تم تنزيل النموذج بنجاح إلى {MODEL_PATH}")
            print(f"حجم الملف: {os.path.getsize(MODEL_PATH) / (1024*1024):.2f} MB")
            return MODEL_PATH
        else:
            print("فشل تنزيل النموذج أو الملف غير صالح.")
            if os.path.exists(MODEL_PATH):
                os.remove(MODEL_PATH)
            return None
    except Exception as e:
        print(f"حدث خطأ أثناء تنزيل النموذج: {e}")
        return None

if __name__ == "__main__":
    download_model_from_drive()