# 🥗 Food Detection API

> The model behind Food Calorie Analyzer: detects foods in a photo and estimates calories.

## Features
- Faster R-CNN (ResNet-50 FPN) food detection
- Image clean-up before inference
- Memory-aware serving, logging and Render config

## Tech
Python · FastAPI · PyTorch / torchvision · OpenCV

## Run it
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

---
Built by [Ahmed Mostafa](https://github.com/ahmedmostafa147)
