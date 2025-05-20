from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from model.model_utils import load_model, analyze_image_from_bytes
import logging
import os
import uvicorn
from PIL import Image
from io import BytesIO

# إعداد Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Fruit Analyzer API",
             description="API for analyzing fruits in images",
             version="1.0.0")

# إضافة CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None  # سيتم تحميل النموذج عند الطلب الأول

# الحصول على مسار النموذج من المتغيرات البيئية
MODEL_PATH = os.environ.get('MODEL_PATH', './model/fasterrcnn_fruit_model.pth')

@app.on_event("startup")
async def startup_event():
    print("بدء تشغيل خادم API...")
    print(f"المجلد الحالي: {os.getcwd()}")
    print(f"مسار النموذج: {MODEL_PATH}")
    
    if os.path.exists(MODEL_PATH):
        print("ملف النموذج موجود!")
        print(f"حجم ملف النموذج: {os.path.getsize(MODEL_PATH) / (1024*1024):.2f} ميجابايت")
    else:
        print(f"تحذير: ملف النموذج غير موجود في {MODEL_PATH}!")
        print("محتويات مجلد model:")
        try:
            print(os.listdir('./model'))
        except:
            print("مجلد model غير موجود!")

def get_model():
    global model
    if model is None:
        print("تحميل النموذج للمرة الأولى...")
        try:
            model = load_model(MODEL_PATH)
            print("تم تحميل النموذج بنجاح!")
        except Exception as e:
            print(f"خطأ عند تحميل النموذج: {e}")
            raise
    return model

async def validate_image(file: UploadFile):
    # التحقق من نوع الملف
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # التحقق من حجم الملف (max 5MB)
    MAX_SIZE = 5 * 1024 * 1024  # 5MB
    contents = await file.read()
    if len(contents) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="File size too large")
    
    # التحقق من أبعاد الصورة
    try:
        img = Image.open(BytesIO(contents))
        if img.size[0] > 4096 or img.size[1] > 4096:
            raise HTTPException(status_code=400, detail="Image dimensions too large")
        return contents
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid image file")

@app.get("/")
async def root():
    return {"message": "Fruit Analyzer API is running. Use /analyze/ endpoint to analyze images."}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None}

@app.post("/analyze/")
async def analyze(file: UploadFile = File(...)):
    try:
        # التحقق من صحة الصورة
        image_bytes = await validate_image(file)
        
        # تحميل النموذج عند الحاجة
        current_model = get_model()
        
        logger.info(f"Analyzing image: {file.filename}")
        result = analyze_image_from_bytes(current_model, image_bytes)
        logger.info(f"Analysis complete: {result}")
        
        return JSONResponse(content=result)
    except HTTPException as he:
        raise he
    except Exception as e:
        error_message = str(e)
        logger.error(f"Error in analysis: {error_message}")
        return JSONResponse(
            content={"status": "error", "message": error_message},
            status_code=500
        )

if __name__ == "__main__":
    # Get the port from environment variable (Render sets this)
    port = int(os.environ.get("PORT", 8000))
    
    # Start the server
    uvicorn.run("main:app", host="0.0.0.0", port=port, log_level="info")