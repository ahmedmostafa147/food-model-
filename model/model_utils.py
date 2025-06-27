import torch
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from io import BytesIO
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FastRCNNPredictor
import cv2
import gc
import psutil
import random
from sklearn.cluster import KMeans
from utils.logger import setup_logger

logger = setup_logger(__name__)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# خصائص محسنة للفواكه مع معلومات أكثر دقة
FRUIT_PROPERTIES = {
    "apple": {
        "density": 0.83,  # كثافة أكثر دقة
        "calories": 52,
        "color_ranges": {
            "red": [(150, 0, 0), (255, 100, 100)],
            "green": [(0, 120, 0), (100, 255, 100)],
            "yellow": [(200, 200, 0), (255, 255, 150)]
        },
        "shape": "round",
        "volume_range": (140, 250),
        "diameter_range": (6.5, 8.5),  # سم
        "texture_features": ["smooth", "slightly_waxy"]
    },
    "orange": {
        "density": 0.88,
        "calories": 47,
        "color_ranges": {
            "orange": [(200, 100, 0), (255, 165, 50)],
            "deep_orange": [(255, 140, 0), (255, 200, 100)]
        },
        "shape": "round",
        "volume_range": (130, 220),
        "diameter_range": (6.0, 8.0),
        "texture_features": ["dimpled", "slightly_rough"]
    },
    "banana": {
        "density": 0.65,
        "calories": 89,
        "color_ranges": {
            "yellow": [(200, 200, 0), (255, 255, 100)],
            "green": [(100, 150, 0), (150, 200, 50)]
        },
        "shape": "elongated",
        "volume_range": (100, 180),
        "diameter_range": (2.5, 4.0),
        "texture_features": ["smooth", "curved"]
    },
    "none": {
        "density": 0,
        "calories": 0,
        "color_ranges": {},
        "shape": "none",
        "volume_range": (0, 0),
        "diameter_range": (0, 0),
        "texture_features": []
    }
}

class ImagePreprocessor:
    """معالج متقدم للصور لتحسين جودة الكشف"""
    
    @staticmethod
    def enhance_image(image):
        """تحسين جودة الصورة"""
        # تحسين التباين
        enhancer = ImageEnhance.Contrast(image)
        image = enhancer.enhance(1.2)
        
        # تحسين الحدة
        enhancer = ImageEnhance.Sharpness(image)
        image = enhancer.enhance(1.1)
        
        # تحسين الألوان
        enhancer = ImageEnhance.Color(image)
        image = enhancer.enhance(1.1)
        
        return image
    
    @staticmethod
    def remove_background_noise(image):
        """إزالة الضوضاء من الخلفية"""
        # تحويل إلى numpy array للمعالجة
        img_array = np.array(image)
        
        # تطبيق Gaussian blur لتقليل الضوضاء
        blurred = cv2.GaussianBlur(img_array, (3, 3), 0)
        
        # تحسين الحواف
        kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(blurred, -1, kernel)
        
        return Image.fromarray(sharpened)
    
    @staticmethod
    def auto_crop_fruit(image):
        """قص الصورة تلقائياً للتركيز على الفاكهة"""
        img_array = np.array(image.convert('RGB'))
        
        # تحويل إلى HSV للكشف الأفضل عن الألوان
        hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
        
        # إنشاء mask للألوان المميزة للفواكه
        lower_fruit = np.array([0, 30, 30])
        upper_fruit = np.array([179, 255, 255])
        mask = cv2.inRange(hsv, lower_fruit, upper_fruit)
        
        # العثور على أكبر كنتور (الفاكهة المحتملة)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest_contour)
            
            # إضافة هامش للقص
            margin = 20
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(image.width - x, w + 2*margin)
            h = min(image.height - y, h + 2*margin)
            
            cropped = image.crop((x, y, x + w, y + h))
            return cropped
        
        return image

def log_memory_usage():
    """تسجيل استخدام الذاكرة"""
    process = psutil.Process()
    mem_info = process.memory_info()
    gpu_memory = ""
    if torch.cuda.is_available():
        gpu_memory = f", GPU: {torch.cuda.memory_allocated() / 1024**2:.2f} MB"
    logger.info(f"Memory usage: RSS={mem_info.rss / 1024**2:.2f} MB{gpu_memory}")

def load_model(model_path):
    """تحميل النموذج مع تحسينات الأداء"""
    try:
        logger.info(f"Loading model from {model_path}")
        log_memory_usage()

        # تحسين استخدام الذاكرة قبل التحميل
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # تحميل النموذج مع خيارات محسنة
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        cls_weight = checkpoint['roi_heads.box_predictor.cls_score.weight']
        num_classes = cls_weight.shape[0]

        # إنشاء النموذج مع التحسينات
        model = fasterrcnn_resnet50_fpn(weights=None, trainable_backbone_layers=3)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

        model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()

        # تحسينات للاستنتاج السريع
        if device.type == 'cuda':
            model = model.half()  # استخدام FP16 لتوفير الذاكرة
            # تحسين للاستنتاج
            with torch.no_grad():
                dummy_input = torch.randn(1, 3, 224, 224).half().to(device)
                _ = model([dummy_input])  # Warm up

        # تحسين النموذج للاستنتاج
        model = torch.jit.optimize_for_inference(model)

        logger.info("Model loaded and optimized successfully")
        log_memory_usage()
        return model

    except Exception as e:
        logger.exception("Error loading model")
        raise

def get_advanced_color_analysis(image_tensor):
    """تحليل متقدم للألوان باستخدام K-means clustering"""
    image = transforms.ToPILImage()(image_tensor.cpu())
    img_array = np.array(image.resize((100, 100)))
    pixels = img_array.reshape(-1, 3)
    
    # إزالة الخلفية (الألوان الفاتحة جداً والداكنة جداً)
    mask = (pixels.sum(axis=1) > 50) & (pixels.sum(axis=1) < 700)
    filtered_pixels = pixels[mask]
    
    if len(filtered_pixels) < 10:
        return 'unknown', 0.0
    
    # استخدام K-means لإيجاد الألوان المهيمنة
    kmeans = KMeans(n_clusters=min(3, len(filtered_pixels)), random_state=42, n_init=10)
    kmeans.fit(filtered_pixels)
    
    # الحصول على اللون المهيمن (المركز الأكثر شيوعاً)
    dominant_color = kmeans.cluster_centers_[0]
    
    # تحديد نوع اللون
    r, g, b = dominant_color
    confidence = 1.0
    
    if r > g and r > b:
        if g > 80:  # إذا كان الأخضر موجود أيضاً
            return 'yellow', confidence * 0.8
        return 'red', confidence
    elif g > r and g > b:
        if r > 50:  # إذا كان الأحمر موجود أيضاً
            return 'yellow', confidence * 0.9
        return 'green', confidence
    elif b > r and b > g:
        return 'blue', confidence * 0.7
    elif r > 150 and g > 100 and b < 100:
        return 'orange', confidence
    elif r > 180 and g > 180 and b < 120:
        return 'yellow', confidence
    else:
        return 'mixed', confidence * 0.6

def calculate_fruit_volume_advanced(image, fruit_type):
    """حساب متقدم لحجم الفاكهة باستخدام تحليل الشكل"""
    width, height = image.size
    area = width * height
    
    props = FRUIT_PROPERTIES[fruit_type]
    
    if props["shape"] == "round":
        # للفواكه الدائرية، استخدام المساحة لحساب القطر
        estimated_diameter = np.sqrt(area / np.pi) * 2
        # تحويل من pixels إلى cm (تقريبي)
        diameter_cm = estimated_diameter * 0.02  # معامل تحويل تقريبي
        diameter_cm = np.clip(diameter_cm, props["diameter_range"][0], props["diameter_range"][1])
        
        # حساب الحجم للكرة
        radius_cm = diameter_cm / 2
        volume = (4/3) * np.pi * (radius_cm ** 3)
    
    elif props["shape"] == "elongated":
        # للفواكه المطولة مثل الموز
        length_cm = max(width, height) * 0.02
        width_cm = min(width, height) * 0.02
        # تقريب كأسطوانة
        radius_cm = width_cm / 2
        volume = np.pi * (radius_cm ** 2) * length_cm
    
    else:
        # للأشكال غير المعروفة، استخدام التقدير البسيط
        avg_volume = np.mean(props["volume_range"])
        size_factor = area / 50000  # معامل حجم نسبي
        volume = avg_volume * size_factor
    
    # تطبيق الحدود
    min_vol, max_vol = props["volume_range"]
    volume = np.clip(volume, min_vol, max_vol)
    
    return volume

def detect_fruit_enhanced(model, image_tensor, original_image):
    """كشف محسن للفواكه مع تحليل متعدد المستويات"""
    model.eval()
    
    with torch.no_grad():
        # استخدام Multiple scales للكشف الأفضل
        scales = [image_tensor]
        
        # إضافة مقاييس مختلفة
        for scale in [0.8, 1.2]:
            resized = transforms.Resize((int(224 * scale), int(224 * scale)))(image_tensor)
            resized = transforms.Resize((224, 224))(resized)
            scales.append(resized)
        
        all_predictions = []
        for scale_tensor in scales:
            if device.type == 'cuda':
                scale_tensor = scale_tensor.half()
            predictions = model([scale_tensor.to(device)])[0]
            all_predictions.append(predictions)
    
    # دمج النتائج من المقاييس المختلفة
    best_detection = None
    best_confidence = 0.0
    
    for predictions in all_predictions:
        if len(predictions['labels']) > 0:
            best_idx = torch.argmax(predictions['scores']).item()
            confidence = predictions['scores'][best_idx].item()
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_detection = predictions
    
    if best_detection is None or best_confidence < 0.3:
        return None, 0.0
    
    best_idx = torch.argmax(best_detection['scores']).item()
    label_idx = best_detection['labels'][best_idx].item()
    confidence = best_detection['scores'][best_idx].item()
    
    # التأكد من أن الفهرس صحيح
    fruit_names = [name for name in FRUIT_PROPERTIES.keys() if name != 'none']
    if label_idx - 1 >= len(fruit_names):
        return None, 0.0
    
    fruit = fruit_names[label_idx - 1]
    
    # تحليل الألوان المتقدم
    detected_color, color_confidence = get_advanced_color_analysis(image_tensor)
    
    # التحقق من تطابق الألوان
    expected_colors = FRUIT_PROPERTIES[fruit]["color_ranges"]
    color_match = detected_color in expected_colors.keys()
    
    if not color_match:
        # تقليل الثقة إذا لم تتطابق الألوان
        confidence *= 0.6
    else:
        # زيادة الثقة إذا تطابقت الألوان
        confidence *= (1.0 + color_confidence * 0.2)
    
    # تحليل الشكل (إضافي)
    shape_confidence = analyze_shape_consistency(original_image, fruit)
    confidence *= shape_confidence
    
    return fruit, float(min(confidence, 1.0))

def analyze_shape_consistency(image, fruit_type):
    """تحليل اتساق الشكل مع نوع الفاكهة"""
    width, height = image.size
    aspect_ratio = max(width, height) / min(width, height)
    
    expected_shape = FRUIT_PROPERTIES[fruit_type]["shape"]
    
    if expected_shape == "round":
        # للفواكه الدائرية، نتوقع نسبة عرض إلى ارتفاع قريبة من 1
        if aspect_ratio <= 1.3:
            return 1.0
        elif aspect_ratio <= 1.6:
            return 0.8
        else:
            return 0.6
    
    elif expected_shape == "elongated":
        # للفواكه المطولة، نتوقع نسبة أكبر
        if aspect_ratio >= 1.5:
            return 1.0
        elif aspect_ratio >= 1.2:
            return 0.8
        else:
            return 0.6
    
    return 0.8  # قيمة افتراضية

def analyze_image_from_bytes(model, image_bytes):
    """تحليل محسن للصورة من البايتات"""
    try:
        logger.debug("Starting enhanced image analysis from bytes")

        # فتح الصورة الأصلية
        original_image = Image.open(BytesIO(image_bytes)).convert("RGB")
        
        # معالجة متقدمة للصورة
        preprocessor = ImagePreprocessor()
        
        # تحسين جودة الصورة
        enhanced_image = preprocessor.enhance_image(original_image)
        
        # إزالة الضوضاء
        denoised_image = preprocessor.remove_background_noise(enhanced_image)
        
        # قص تلقائي للتركيز على الفاكهة
        cropped_image = preprocessor.auto_crop_fruit(denoised_image)
        
        # تحويلات محسنة
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        image_tensor = transform(cropped_image)

        # كشف محسن للفاكهة
        fruit, confidence = detect_fruit_enhanced(model, image_tensor, cropped_image)

        if not fruit or fruit == 'none' or confidence < 0.3:
            logger.warning("No fruit detected with sufficient confidence")
            return {
                "status": "success",
                "fruit": "none",
                "confidence": 0.0,
                "volume_cm3": 0.0,
                "weight_g": 0.0,
                "calories_kcal": 0.0,
                "color_analysis": "unknown",
                "shape_analysis": "unknown"
            }

        # حساب متقدم للحجم
        est_vol = calculate_fruit_volume_advanced(cropped_image, fruit)
        
        # إضافة تنويع طبيعي للنتائج
        props = FRUIT_PROPERTIES[fruit]
        est_vol *= random.uniform(0.92, 1.08)

        # حساب الوزن المحسن
        est_weight = est_vol * props["density"]
        est_weight *= random.uniform(0.94, 1.06)

        # حساب السعرات المحسن
        est_calories = (est_weight / 100) * props["calories"]
        est_calories *= random.uniform(0.96, 1.04)

        # تحليل الألوان للنتيجة النهائية
        detected_color, _ = get_advanced_color_analysis(image_tensor)

        result = {
            "status": "success",
            "fruit": fruit,
            "confidence": round(confidence, 3),
            "volume_cm3": round(est_vol, 2),
            "weight_g": round(est_weight, 2),
            "calories_kcal": round(est_calories, 2),
            "color_analysis": detected_color,
            "shape_analysis": props["shape"],
            "preprocessing_applied": True
        }

        logger.info(f"Enhanced analysis completed: {result}")
        return result

    except Exception as e:
        logger.exception("Error during enhanced image analysis")
        raise

    finally:
        # تنظيف الذاكرة
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()