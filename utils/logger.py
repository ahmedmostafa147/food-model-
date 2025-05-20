import logging
import logging.handlers
import os
import sys

def setup_logger(name):
    logger = logging.getLogger(name)
    
    # تجنب تكرار معالجات السجل
    if logger.handlers:
        return logger
        
    logger.setLevel(logging.DEBUG)

    # إنشاء مجلد للسجلات
    if not os.path.exists('logs'):
        os.makedirs('logs')

    # تكوين ملف السجل
    file_handler = logging.handlers.RotatingFileHandler(
        'logs/app.log',
        maxBytes=1024 * 1024,
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)

    # تكوين مخرجات الكونسول
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    # تنسيق السجلات
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger
