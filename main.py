from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from starlette.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from model.model_utils import load_model, analyze_image_from_bytes
from utils.logger import setup_logger
import os
import uvicorn
from PIL import Image
from io import BytesIO
import asyncio
from functools import lru_cache
import torch
from contextlib import asynccontextmanager

logger = setup_logger(__name__)

model = None
MODEL_PATH = os.environ.get('MODEL_PATH', './model/fasterrcnn_fruit_model.pth')

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting API server...")
    logger.debug(f"Current working directory: {os.getcwd()}")
    logger.debug(f"Model path: {MODEL_PATH}")
    
    global model
    if os.path.exists(MODEL_PATH):
        model_size = os.path.getsize(MODEL_PATH) / (1024*1024)
        logger.info(f"Model file exists! Size: {model_size:.2f} MB")
        try:
            model = load_model(MODEL_PATH)
            logger.info("Model preloaded successfully")
        except Exception as e:
            logger.error(f"Failed to preload model: {e}")
            raise
    else:
        logger.error(f"Model file not found at {MODEL_PATH}!")
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
    yield
    logger.info("Shutting down API server...")

app = FastAPI(title="Fruit Analyzer API", description="API for analyzing fruits in images", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_model():
    global model
    if model is None:
        logger.info("Loading model for the first time...")
        try:
            model = load_model(MODEL_PATH)
            logger.info("Model loaded successfully!")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    return model

async def validate_image(file: UploadFile):
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    MAX_SIZE = 5 * 1024 * 1024
    contents = await file.read()
    if len(contents) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="File size too large")
    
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
async def analyze(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    request_id = os.urandom(8).hex()
    try:
        logger.info(f"[{request_id}] Received file: {file.filename}")
        logger.debug(f"[{request_id}] File content type: {file.content_type}")
        
        image_bytes = await validate_image(file)
        logger.debug(f"[{request_id}] Image validation passed")
        
        try:
            current_model = get_model()
            logger.debug(f"[{request_id}] Using model")
        except Exception as e:
            logger.error(f"[{request_id}] Model loading error: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error loading model: {str(e)}")
        
        try:
            result = analyze_image_from_bytes(current_model, image_bytes)
            logger.info(f"[{request_id}] Analysis completed: {result}")
        except Exception as e:
            logger.error(f"[{request_id}] Analysis error: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Error analyzing image: {str(e)}")
        
        background_tasks.add_task(lambda: logger.debug(f"[{request_id}] Cleaning GPU memory"))
        background_tasks.add_task(lambda: torch.cuda.empty_cache() if torch.cuda.is_available() else None)
        
        return JSONResponse(content=result)
    
    except HTTPException as he:
        logger.error(f"[{request_id}] HTTP Exception: {he.detail}")
        raise he
    except Exception as e:
        logger.error(f"[{request_id}] Unexpected error", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Global error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": f"Internal server error: {str(exc)}"}
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Starting Uvicorn on port {port}")
    uvicorn.run("main:app", host="0.0.0.0", port=port, log_level="info")