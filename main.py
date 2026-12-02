
import cv2
import time
from pathlib import Path
from functools import lru_cache
from ultralytics import YOLO

from analytics import generate_analytics, display_analytics
from report_generator import generate_report


# ============================================================
# 1. COCO CLASS NAMES
# ============================================================

COCO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    4: "airplane",
    5: "bus",
    6: "train",
    7: "truck",
    8: "boat",
    9: "traffic light",
    10: "fire hydrant",
    11: "stop sign",
    12: "parking meter",
    13: "bench",
    14: "bird",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
    24: "backpack",
    25: "umbrella",
    26: "handbag",
    27: "tie",
    28: "suitcase",
    29: "frisbee",
    30: "skis",
    31: "snowboard",
    32: "sports ball",
    33: "kite",
    34: "baseball bat",
    35: "baseball glove",
    36: "skateboard",
    37: "surfboard",
    38: "tennis racket",
    39: "bottle",
    40: "wine glass",
    41: "cup",
    42: "fork",
    43: "knife",
    44: "spoon",
    45: "bowl",
    46: "banana",
    47: "apple",
    48: "sandwich",
    49: "orange",
    50: "broccoli",
    51: "carrot",
    52: "hot dog",
    53: "pizza",
    54: "donut",
    55: "cake",
    56: "chair",
    57: "couch",
    58: "potted plant",
    59: "bed",
    60: "dining table",
    61: "toilet",
    62: "tv",
    63: "laptop",
    64: "mouse",
    65: "remote",
    66: "keyboard",
    67: "cell phone",
    68: "microwave",
    69: "oven",
    70: "toaster",
    71: "sink",
    72: "refrigerator",
    73: "book",
    74: "clock",
    75: "vase",
    76: "scissors",
    77: "teddy bear",
    78: "hair drier",
    79: "toothbrush"
}


# ============================================================
# 2. SUPPORTED MODELS
# ============================================================

SUPPORTED_MODELS = [
    "yolo26s.pt",
    "yolo26m.pt"
]


# ============================================================
# 3. MODEL LOADING WITH CACHING
# ============================================================

from functools import lru_cache

@lru_cache(maxsize=2)
def load_model(model_name):

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_name}")

    print(f"Loading model: {model_name}")

    model = YOLO(model_name)

    print(f"Successfully loaded: {model_name}")

    return model


# ============================================================
# 4. OBJECT DETECTION FUNCTION
# ============================================================

def detect_objects(
    image_path,
    confidence=0.25,
    selected_classes=None,
    model_name="yolo26s.pt"
):

    total_start = time.perf_counter()

    # --------------------------------------------------------
    # MODEL LOADING
    # --------------------------------------------------------

    if model_name not in SUPPORTED_MODELS:
        raise ValueError(
            f"Please select a supported model: {SUPPORTED_MODELS}"
        )

    cache_hits_before = load_model.cache_info().hits

    model_start = time.perf_counter()

    model = load_model(model_name)

    model_access_time = (
        time.perf_counter() - model_start
    ) * 1000

    cache_hit = (
        load_model.cache_info().hits > cache_hits_before
    )

    # Report actual loading time on first load.
    # On subsequent calls, report zero because the model is cached.
    model_load_time = (
        0.0 if cache_hit else model_access_time
    )

    print(f"\nSelected model: {model_name}")
    print(f"Model cache hit: {cache_hit}")

    # --------------------------------------------------------
    # READ INPUT IMAGE
    # --------------------------------------------------------

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Image not found or could not be read: {image_path}"
        )

    # --------------------------------------------------------
    # SELECT OBJECT CLASSES
    # --------------------------------------------------------

    if selected_classes is None:

        class_ids = None

    else:

        if not selected_classes:
            raise ValueError(
                "Please select at least one object class."
            )

        class_ids = [
            class_id
            for class_id, class_name in COCO_CLASSES.items()
            if class_name in selected_classes
        ]

        if not class_ids:
            raise ValueError(
                "No valid object classes were selected."
            )

    # --------------------------------------------------------
    # YOLO INFERENCE
    # --------------------------------------------------------

    inference_start = time.perf_counter()

    results = model.predict(
        source=image,
        conf=confidence,
        iou=0.50,
        imgsz=640,
        classes=class_ids,
        verbose=False
    )

    inference_time = (
        time.perf_counter() - inference_start
    ) * 1000

    result = results[0]

    detections = []

    # --------------------------------------------------------
    # PROCESS DETECTION RESULTS
    # --------------------------------------------------------

    if result.boxes is not None:

        for box in result.boxes:

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            class_id = int(box.cls[0].item())

            score = float(
                box.conf[0].item()
            )

            class_name = model.names[class_id]

            label = f"{class_name} {score:.4f}"

            detections.append({

                "class_name": class_name,

                "confidence": score,

                "bounding_box": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                }

            })

            # Draw bounding box

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Calculate label dimensions

            (tw, th), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )

            label_y = max(y1, th + 10)

            # Draw label background

            cv2.rectangle(
                image,
                (x1, label_y - th - 10),
                (x1 + tw + 6, label_y + baseline - 5),
                (0, 255, 0),
                -1
            )

            # Draw label text

            cv2.putText(
                image,
                label,
                (x1 + 3, label_y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

    # --------------------------------------------------------
    # GENERATE ANALYTICS
    # --------------------------------------------------------

    analytics = generate_analytics(detections)

    display_analytics(analytics)

    # --------------------------------------------------------
    # SAVE DETECTED IMAGE
    # --------------------------------------------------------

    output_dir = Path("output")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "detected_image.jpg"

    cv2.imwrite(
        str(output_path),
        image
    )

    # --------------------------------------------------------
    # PERFORMANCE METRICS
    # --------------------------------------------------------

    total_processing_time = (
        time.perf_counter() - total_start
    ) * 1000

    performance = {

        "model_load_time_ms": round(
            model_load_time, 2
        ),

        "inference_time_ms": round(
            inference_time, 2
        ),

        "total_processing_time_ms": round(
            total_processing_time, 2
        )

    }

    print("\n========== PERFORMANCE ==========")

    print(f"Selected model: {model_name}")
    print(f"Model cache hit: {cache_hit}")

    for metric, value in performance.items():

        print(f"{metric}: {value} ms")

    print("=================================")

    # --------------------------------------------------------
    # GENERATE JSON REPORT
    # --------------------------------------------------------

    generate_report(
        detections,
        analytics,
        image_path,
        confidence,
        performance
    )

    print("\nDetection completed!")

    print("Output saved at:", output_path)

    # --------------------------------------------------------
    # RETURN RESULTS TO STREAMLIT
    # --------------------------------------------------------

    return (
        image,
        analytics,
        performance,
        detections
    )


# ============================================================
# 5. STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    detect_objects(
        "input/test.jpg",
        confidence=0.20,
        selected_classes=None,
        model_name="yolo26s.pt"
    )
