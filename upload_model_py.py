import os
import shutil

# المتغيرات البيئية لمسار النموذج (معرفة في render.yaml)
model_path = os.environ.get('MODEL_PATH', '/models/fasterrcnn_fruit_model.pth')
model_dir = os.path.dirname(model_path)
local_model_path = 'fasterrcnn_fruit_model.pth'

def setup_model():
    """نقل النموذج من المجلد المحلي إلى Persistent Disk"""
    print(f"مسار النموذج المستهدف: {model_path}")
    
    # التأكد من وجود المجلد المستهدف
    if not os.path.exists(model_dir):
        print(f"إنشاء المجلد {model_dir}")
        os.makedirs(model_dir, exist_ok=True)
    
    # نقل ملف النموذج إلى Persistent Disk إذا لم يكن موجودًا بالفعل
    if os.path.exists(local_model_path):
        if not os.path.exists(model_path):
            print(f"نقل النموذج من {local_model_path} إلى {model_path}")
            shutil.copy2(local_model_path, model_path)
            print("تم نقل النموذج بنجاح!")
        else:
            print(f"النموذج موجود بالفعل في {model_path}")
    else:
        print(f"تحذير: النموذج المحلي غير موجود في {local_model_path}")
        # إذا كنت تريد تنزيل النموذج من رابط خارجي، يمكن إضافة الكود هنا

if __name__ == "__main__":
    setup_model()