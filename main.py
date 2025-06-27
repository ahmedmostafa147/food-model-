from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Request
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
import gc
import psutil
import time
from collections import defaultdict
from contextlib import asynccontextmanager

# Rate limiting
try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    RATE_LIMITING_AVAILABLE = True
except ImportError:
    RATE_LIMITING_AVAILABLE = False

logger = setup_logger(__name__)

model = None
MODEL_PATH = os.environ.get('MODEL_PATH', './model/fasterrcnn_fruit_model.pth')

# متغيرات المتابعة
request_count = defaultdict(int)
response_times = []
app_start_time = time.time()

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
    
    # بدء تنظيف الذاكرة الدوري
    asyncio.create_task(periodic_cleanup())
    
    yield
    logger.info("Shutting down API server...")

app = FastAPI(
    title="Fruit Analyzer API", 
    description="API for analyzing fruits in images", 
    version="1.0.0", 
    lifespan=lifespan
)

# إعداد Rate Limiting إذا كان متاحاً
if RATE_LIMITING_AVAILABLE:
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS محسن للإنتاج
allowed_origins = os.environ.get('ALLOWED_ORIGINS', '*').split(',')
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Middleware لتتبع الأداء
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response_times.append(process_time)
    request_count[request.url.path] += 1
    
    # الاحتفاظ بآخر 1000 قياس فقط
    if len(response_times) > 1000:
        response_times.pop(0)
    
    response.headers["X-Process-Time"] = str(process_time)
    return response

async def periodic_cleanup():
    """تنظيف دوري للذاكرة"""
    while True:
        await asyncio.sleep(300)  # كل 5 دقائق
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            logger.debug("Periodic memory cleanup completed")
        except Exception as e:
            logger.error(f"Error during periodic cleanup: {e}")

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
    """فحص محسن للصور"""
    # فحص الامتداد أولاً
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    file_extension = os.path.splitext(file.filename.lower())[1]
    
    if file_extension not in allowed_extensions:
        raise HTTPException(status_code=400, detail="Unsupported file format")
    
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # قراءة المحتوى
    MAX_SIZE = 5 * 1024 * 1024  # 5MB
    contents = await file.read()
    
    if len(contents) > MAX_SIZE:
        raise HTTPException(status_code=400, detail="File size too large (max 5MB)")
    
    if len(contents) < 1024:  # 1KB minimum
        raise HTTPException(status_code=400, detail="File too small")
    
    try:
        img = Image.open(BytesIO(contents))
        img.verify()  # التحقق من سلامة الصورة
        
        # إعادة فتح الصورة للتحقق من الأبعاد
        img = Image.open(BytesIO(contents))
        if img.size[0] > 4096 or img.size[1] > 4096:
            raise HTTPException(status_code=400, detail="Image dimensions too large")
        
        if img.size[0] < 50 or img.size[1] < 50:
            raise HTTPException(status_code=400, detail="Image too small")
        
        return contents
    
    except Exception as e:
        if isinstance(e, HTTPException):
            raise
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file")

async def perform_analysis(model, image_bytes, request_id):
    """تشغيل التحليل مع معالجة الأخطاء"""
    try:
        logger.debug(f"[{request_id}] Starting analysis")
        result = analyze_image_from_bytes(model, image_bytes)
        logger.info(f"[{request_id}] Analysis completed successfully")
        return result
    except Exception as e:
        logger.error(f"[{request_id}] Analysis failed: {str(e)}", exc_info=True)
        raise

@app.get("/")
async def root():
    return {
        "message": "Fruit Analyzer API is running",
        "version": "1.0.0",
        "endpoints": {
            "analyze": "/analyze/ (POST)",
            "health": "/health (GET)",
            "metrics": "/metrics (GET)"
        }
    }

@app.get("/health")
async def health_check():
    """فحص صحة متقدم للنظام"""
    try:
        health_status = {
            "status": "healthy",
            "timestamp": time.time(),
            "model_loaded": model is not None,
            "gpu_available": torch.cuda.is_available(),
            "system": {
                "cpu_percent": psutil.cpu_percent(interval=1),
                "memory_percent": psutil.virtual_memory().percent,
                "disk_percent": psutil.disk_usage('/').percent
            }
        }
        
        if torch.cuda.is_available():
            health_status["gpu"] = {
                "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 2),
                "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 2),
                "device_name": torch.cuda.get_device_name(0)
            }
        
        # تحديد الحالة حسب استخدام الموارد
        if health_status["system"]["memory_percent"] > 90:
            health_status["status"] = "warning"
        
        return health_status
    
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "error", "message": "Health check failed"}

@app.get("/metrics")
async def get_metrics():
    """إحصائيات الأداء"""
    try:
        uptime = time.time() - app_start_time
        avg_response_time = sum(response_times[-100:]) / len(response_times[-100:]) if response_times else 0
        
        return {
            "uptime_seconds": round(uptime, 2),
            "total_requests": sum(request_count.values()),
            "avg_response_time_ms": round(avg_response_time * 1000, 2),
            "requests_by_endpoint": dict(request_count),
            "model_status": {
                "loaded": model is not None,
                "gpu_available": torch.cuda.is_available()
            },
            "recent_performance": {
                "last_100_avg_ms": round(avg_response_time * 1000, 2),
                "min_response_ms": round(min(response_times[-100:]) * 1000, 2) if response_times else 0,
                "max_response_ms": round(max(response_times[-100:]) * 1000, 2) if response_times else 0
            }
        }
    except Exception as e:
        logger.error(f"Metrics collection failed: {e}")
        return {"error": "Failed to collect metrics"}

# تطبيق Rate Limiting حسب التوفر
if RATE_LIMITING_AVAILABLE:
    @app.post("/analyze/")
    @limiter.limit("10/minute")
    async def analyze_with_limit(request: Request, background_tasks: BackgroundTasks, file: UploadFile = File(...)):
        return await analyze_image(background_tasks, file)
else:
    @app.post("/analyze/")
    async def analyze_without_limit(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
        return await analyze_image(background_tasks, file)

async def analyze_image(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    """تحليل الصورة مع تحسينات الأداء والأمان"""
    request_id = os.urandom(8).hex()
    
    try:
        logger.info(f"[{request_id}] Received analysis request: {file.filename}")
        
        # فحص الصورة
        image_bytes = await validate_image(file)
        logger.debug(f"[{request_id}] Image validation passed")
        
        # تحميل النموذج
        try:
            current_model = get_model()
            logger.debug(f"[{request_id}] Model ready")
        except Exception as e:
            logger.error(f"[{request_id}] Model loading error: {str(e)}")
            raise HTTPException(status_code=503, detail="Model not available")
        
        # تشغيل التحليل مع timeout
        try:
            result = await asyncio.wait_for(
                perform_analysis(current_model, image_bytes, request_id),
                timeout=30.0
            )
            logger.info(f"[{request_id}] Analysis completed: {result.get('fruit', 'unknown')}")
            
        except asyncio.TimeoutError:
            logger.error(f"[{request_id}] Analysis timeout")
            raise HTTPException(status_code=408, detail="Analysis timeout")
        
        except Exception as e:
            logger.error(f"[{request_id}] Analysis error: {str(e)}")
            raise HTTPException(status_code=500, detail="Analysis failed")
        
        # تنظيف الذاكرة في الخلفية
        background_tasks.add_task(cleanup_memory)
        
        return JSONResponse(content=result)
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{request_id}] Unexpected error: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")

def cleanup_memory():
    """تنظيف الذاكرة"""
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        logger.debug("Memory cleanup completed")
    except Exception as e:
        logger.error(f"Memory cleanup failed: {e}")

# معالجات الأخطاء المحسنة
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    logger.error(f"HTTP error {exc.status_code}: {exc.detail} - Path: {request.url.path}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "status": "error", 
            "message": exc.detail, 
            "code": exc.status_code,
            "path": str(request.url.path)
        }
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global error: {str(exc)} - Path: {request.url.path}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "status": "error", 
            "message": "Internal server error",
            "code": 500
        }
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    log_level = os.environ.get("LOG_LEVEL", "info").lower()
    
    logger.info(f"Starting Uvicorn on port {port}")
    logger.info(f"Rate limiting: {'enabled' if RATE_LIMITING_AVAILABLE else 'disabled'}")
    logger.info(f"CORS origins: {allowed_origins}")
    
    uvicorn.run(
        "main:app", 
        host="0.0.0.0", 
        port=port, 
        log_level=log_level,
        access_log=True
    )