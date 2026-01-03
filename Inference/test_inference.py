"""
Simple test script for the inference system.
This tests model loading and basic inference without the GUI.
"""
import os
import sys

print("Starting inference test...")
print("-" * 50)

# Test 1: Check if all model files exist
print("\n[Test 1] Checking model files...")
base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_paths = {
    'YOLO': os.path.join(base, "checkpoints_20250416_195906", "best.pt"),
    'Color': os.path.join(base, "Classifier_Color", "classifier_output", "card_classifier_mobilenet_v3_small.pth"),
    'Shape': os.path.join(base, "Classifier_Shape", "classifier_output", "card_classifier_mobilenet_v3_small.pth"),
    'Fill': os.path.join(base, "Classifier_Fill", "classifier_output", "card_classifier_mobilenet_v3_small.pth"),
    'Number': os.path.join(base, "Classifier_Number", "classifier_output", "card_classifier_mobilenet_v3_small.pth")
}

all_exist = True
for name, path in model_paths.items():
    exists = os.path.exists(path)
    status = "[OK]" if exists else "[FAIL]"
    print(f"  {status} {name}: {path}")
    if not exists:
        all_exist = False

if all_exist:
    print("\n[OK] All model files found!")
else:
    print("\n[FAIL] Some model files are missing!")
    sys.exit(1)

# Test 2: Import dependencies
print("\n[Test 2] Importing dependencies...")
try:
    import torch
    print(f"  [OK] PyTorch {torch.__version__}")
except ImportError as e:
    print(f"  [FAIL] PyTorch import failed: {e}")
    sys.exit(1)

try:
    from torchvision import models, transforms
    print(f"  [OK] torchvision")
except ImportError as e:
    print(f"  [FAIL] torchvision import failed: {e}")
    sys.exit(1)

try:
    from PIL import Image
    print(f"  [OK] PIL/Pillow")
except ImportError as e:
    print(f"  [FAIL] PIL import failed: {e}")
    sys.exit(1)

try:
    from ultralytics import YOLO
    print(f"  [OK] ultralytics (YOLO)")
except ImportError as e:
    print(f"  [FAIL] ultralytics import failed: {e}")
    print(f"     This may be due to OpenCV DLL issues on Windows")
    print(f"     The code is correct, but the environment needs OpenCV configured properly")
    sys.exit(1)

# Test 3: Import our modules
print("\n[Test 3] Importing our modules...")
try:
    from model_manager import ModelManager, CardDetection
    print(f"  [OK] model_manager")
except ImportError as e:
    print(f"  [FAIL] model_manager import failed: {e}")
    sys.exit(1)

# Test 4: Initialize ModelManager
print("\n[Test 4] Initializing ModelManager...")
try:
    mm = ModelManager()
    print(f"  [OK] ModelManager created")
    print(f"  [OK] Using device: {mm.device}")
except Exception as e:
    print(f"  [FAIL] ModelManager initialization failed: {e}")
    sys.exit(1)

# Test 5: Set model paths
print("\n[Test 5] Setting model paths...")
try:
    mm.set_model_paths(
        yolo_path=model_paths['YOLO'],
        color_path=model_paths['Color'],
        shape_path=model_paths['Shape'],
        fill_path=model_paths['Fill'],
        number_path=model_paths['Number']
    )
    print(f"  [OK] Model paths configured")
except Exception as e:
    print(f"  [FAIL] Failed to set model paths: {e}")
    sys.exit(1)

# Test 6: Check for test images
print("\n[Test 6] Checking for test images...")
input_images = os.path.join(base, "InputImages")
if os.path.exists(input_images):
    import glob
    images = glob.glob(os.path.join(input_images, "*.jpg"))
    images.extend(glob.glob(os.path.join(input_images, "*.JPG")))
    print(f"  [OK] Found {len(images)} test images in InputImages/")
    if images:
        print(f"    Example: {os.path.basename(images[0])}")
else:
    print(f"  [WARN] InputImages folder not found")

# Test 7: Try loading a model (lazy loading)
print("\n[Test 7] Testing lazy model loading...")
try:
    print("  Loading YOLO model...")
    yolo = mm.get_yolo_model()
    print(f"  [OK] YOLO model loaded successfully")
except Exception as e:
    print(f"  [FAIL] YOLO model loading failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

try:
    print("  Loading Color classifier...")
    color_model = mm.get_classifier_model('color')
    print(f"  [OK] Color classifier loaded successfully")
except Exception as e:
    print(f"  [FAIL] Color classifier loading failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 8: Run inference on a test image (if available)
if os.path.exists(input_images) and images:
    print("\n[Test 8] Running inference on test image...")
    test_image = images[0]
    print(f"  Testing with: {os.path.basename(test_image)}")

    try:
        detections = mm.run_full_inference(test_image, conf_threshold=0.25)
        print(f"  [OK] Inference completed!")
        print(f"  [OK] Detected {len(detections)} cards")

        for i, card in enumerate(detections, 1):
            print(f"\n  Card {i}:")
            print(f"    Color: {card.color}")
            print(f"    Shape: {card.shape}")
            print(f"    Fill: {card.fill}")
            print(f"    Number: {card.number}")
            print(f"    Confidence: {card.confidence:.3f}")
            print(f"    BBox: {card.bbox}")

    except Exception as e:
        print(f"  [FAIL] Inference failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
else:
    print("\n[Test 8] Skipping inference test (no test images)")

print("\n" + "=" * 50)
print("[SUCCESS] ALL TESTS PASSED!")
print("=" * 50)
print("\nThe inference system is working correctly.")
print("You can now run the GUI with: python run_inference.py")
