import os
import shutil

# المتغيرات البيئية لمسار النموذج
model_path = os.environ.get('MODEL_PATH', '/models/fasterrcnn_fruit_model.pth')
model_dir = os.path.dirname(model_path)
local_model_path = 'fasterrcnn_fruit_model.pth'

def setup_model():
    """نقل النموذج من المجلد المحلي إلى Persistent Disk"""
    print(f"مسار النموذج المستهدف: {model_path}")

    # التأكد من أن model_dir ليس فارغًا
    if not model_dir:
        print("خطأ: مسار المجلد فارغ، تحقق من MODEL_PATH")
        return

    # التحقق من وجود المجلد
    if not os.path.exists(model_dir):
        print(f"خطأ: المجلد {model_dir} غير موجود ولا يمكن إنشاؤه (ربما بسبب صلاحيات)")
        return

    # نقل ملف النموذج إلى Persistent Disk إذا لم يكن موجودًا بالفعل
    if os.path.exists(local_model_path):
        if not os.path.exists(model_path):
            try:
                print(f"نقل النموذج من {local_model_path} إلى {model_path}")
                shutil.copy2(local_model_path, model_path)
                print("تم نقل النموذج بنجاح!")
            except PermissionError as e:
                print(f"خطأ في الصلاحيات عند نقل النموذج: {e}")
                return
        else:
            print(f"النموذج موجود بالفعل في {model_path}")
    else:
        print(f"تحذير: النموذج المحلي غير موجود في {local_model_path}")

if __name__ == "__main__":
    setup_model()