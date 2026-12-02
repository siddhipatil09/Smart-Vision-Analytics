
import json
from pathlib import Path
from datetime import datetime


def generate_report(
    detections,
    analytics,
    image_path,
    confidence,
    performance
):

    report = {
        "project": "Smart Vision - Object Detection and Scene Analytics",

        "timestamp": datetime.now().isoformat(),

        "image": Path(image_path).name,

        "confidence_threshold": confidence,

        "total_objects": analytics["total_objects"],

        "unique_classes": analytics["unique_classes"],

        "class_counts": analytics["class_counts"],

        "average_confidence": analytics["average_confidence"],

        "performance": performance,

        "detections": detections
    }

    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    report_path = output_dir / "detection_report.json"

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\nJSON report generated successfully!")
    print("Report location:", report_path)
