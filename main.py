from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from model.model_utils import load_model, analyze_image_from_bytes
import os

app = FastAPI()
model = None  # سيتم تحميل النموذج عند الطلب الأول

# الحصول على مسار النموذج من المتغيرات البيئية أو استخدام المسار الافتراضي
MODEL_PATH = os.environ.get('MODEL_PATH', '/models/fasterrcnn_fruit_model.pth')
@app.on_event("startup")
async def startup_event():
    print("Starting up API server...")
    print(f"Current directory: {os.getcwd()}")
    print(f"Model path: {MODEL_PATH}")
    if os.path.exists(MODEL_PATH):
        print("Model file exists!")
    else:
        print(f"WARNING: Model file not found at {MODEL_PATH}!")

def get_model():
    global model
    if model is None:
        print("Loading model for the first time...")
        try:
            model = load_model(MODEL_PATH)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    return model

@app.get("/")
async def root():
    return {"message": "Fruit Analyzer API is running. Use /analyze/ endpoint to analyze images."}

@app.post("/analyze/")
async def analyze(file: UploadFile = File(...)):
    try:
        # تحميل النموذج عند الحاجة
        current_model = get_model()
        
        image_bytes = await file.read()
        result = analyze_image_from_bytes(current_model, image_bytes)
        return JSONResponse(content=result)
    except Exception as e:
        error_message = str(e)
        print(f"Error in analysis: {error_message}")
        return JSONResponse(content={"status": "error", "message": error_message}, status_code=500)