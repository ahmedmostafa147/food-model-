import torch
import numpy as np
from PIL import Image
from io import BytesIO
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import gc
from utils.logger import setup_logger
import psutil

FRUIT_PROPERTIES = {
    "apple": {"density": 0.85, "calories": 52, "volume_range": (150, 230)},
    "banana": {"density": 0.94, "calories": 89, "volume_range": (100, 140)},
    "orange": {"density": 0.90, "calories": 47, "volume_range": (150, 210)},
    "raspberry": {"density": 1.03, "calories": 52, "volume_range": (2, 4)},
    "strawberry": {"density": 1.03, "calories": 32, "volume_range": (12, 18)},
    "mango": {"density": 0.85, "calories": 60, "volume_range": (150, 300)},
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger = setup_logger(__name__)

def log_memory_usage():
    process = psutil.Process()
    mem_info = process.memory_info()
    logger.info(f"Memory usage: RSS={mem_info.rss / 1024**2:.2f} MB, VMS={mem_info.vms / 1024**2:.2f} MB")

def load_model(model_path):
    try:
        logger.info(f"Loading model from {model_path}")
        logger.debug(f"Using device: {device}")
        log_memory_usage()
        
        num_classes = len(FRUIT_PROPERTIES) + 1
        logger.debug(f"Model configured for {num_classes} classes")
        
        try:
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            model = fasterrcnn_resnet50_fpn(weights=None)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        except (ImportError, AttributeError):
            from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
            model = fasterrcnn_resnet50_fpn(pretrained=False)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        model.to(device)
        model.eval()

        logger.info("Model loaded successfully")
        log_memory_usage()
        if device.type == 'cuda':
            logger.debug("Converting model to FP16 for better GPU performance")
            model = model.half()
        
        return model
    except Exception as e:
        logger.exception("Error loading model")
        raise

def estimate_volume(image):
    width, height = image.size
    # معامل معايرة: 1 بكسل = 0.04 سم (اضبط بناءً على صورك)
    pixel_to_cm = 0.04
    width_cm = width * pixel_to_cm
    height_cm = height * pixel_to_cm
    avg_diameter_cm = (width_cm + height_cm) / 2
    # حساب الحجم ككرة (spherical volume) بس عشان نكون أدق
    volume_cm3 = (4/3) * np.pi * (avg_diameter_cm/2)**3
    return volume_cm3

def analyze_image_from_bytes(model, image_bytes):
    try:
        logger.debug("Starting image analysis")
        
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        
        max_size = 256  # قللنا الحجم عشان الذاكرة على Render
        if max(image.size) > max_size:
            ratio = max_size / max(image.size)
            new_size = tuple(int(dim * ratio) for dim in image.size)
            image = image.resize(new_size, Image.Resampling.LANCZOS)
            
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        image_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            prediction = model(image_tensor)[0]
        
        if len(prediction['labels']) == 0:
            logger.warning("No fruit detected in image")
            return {"status": "error", "message": "No fruit detected"}
            
        best_idx = torch.argmax(prediction['scores']).item()
        label_idx = prediction['labels'][best_idx].item()
        confidence = prediction['scores'][best_idx].item()
        
        fruit = list(FRUIT_PROPERTIES.keys())[label_idx - 1]
        props = FRUIT_PROPERTIES[fruit]
        pixel_vol = estimate_volume(image)
        avg_volume = np.mean(props["volume_range"])
        size_ratio = pixel_vol / avg_volume
        est_vol = avg_volume * size_ratio
        est_weight = est_vol * props["density"]
        est_calories = (est_weight / 100) * props["calories"]

        result = {
            "status": "success",
            "fruit": fruit,
            "confidence": round(confidence, 3),
            "volume_cm3": round(est_vol, 2),
            "weight_g": round(est_weight, 2),
            "calories_kcal": round(est_calories, 2)
        }
        logger.info(f"Analysis completed: Detected {fruit} with {confidence:.2f} confidence")
        return result
    except Exception as e:
        logger.exception("Error during image analysis")
        raise
    finally:
        if torch.cuda.is_available():
            logger.debug("Cleaning GPU memory")
            torch.cuda.empty_cache()
        gc.collect()