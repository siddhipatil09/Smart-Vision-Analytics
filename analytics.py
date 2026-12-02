
from collections import Counter


def generate_analytics(detections):

    # Count objects belonging to each class
    class_counts = Counter(
        detection["class_name"]
        for detection in detections
    )

    total_objects = len(detections)

    # Calculate average confidence
    if total_objects > 0:
        average_confidence = (
            sum(d["confidence"] for d in detections)
            / total_objects
        )
    else:
        average_confidence = 0

    # Number of unique object classes
    unique_classes = len(class_counts)

    analytics = {
        "total_objects": total_objects,
        "unique_classes": unique_classes,
        "class_counts": dict(class_counts),
        "average_confidence": round(average_confidence, 4)
    }

    return analytics


def display_analytics(analytics):

    print("\n========== SCENE ANALYTICS ==========")

    print("Total Objects:", analytics["total_objects"])

    print("Unique Classes:", analytics["unique_classes"])

    print("\nClass-wise Count:")

    for class_name, count in analytics["class_counts"].items():
        print(f"{class_name}: {count}")

    print(
        "\nAverage Confidence:",
        f"{analytics['average_confidence'] * 100:.2f}%"
    )

    print("=====================================")

