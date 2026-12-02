# 👁️ Smart Vision Analytics

### AI-Powered Object Detection & Visual Analytics using YOLO26

Smart Vision Analytics is a computer vision application that detects objects in images using YOLO26 and presents the results through an interactive Streamlit dashboard.

The application allows users to upload images, perform object detection, visualize detected objects, explore analytical insights, and generate detection reports.

## 🚀 Features

- **Object Detection:** Detect multiple objects in images using YOLO26.
- **Model Selection:** Choose between supported YOLO26 model variants.
- **Confidence Filtering:** Control the confidence threshold for detections.
- **Visual Results:** Display detected objects with bounding boxes and class labels.
- **Analytics Dashboard:** View object counts and detection statistics.
- **Report Generation:** Generate reports containing detection results.
- **Interactive Interface:** Explore results through a Streamlit-based interface.

## 🛠️ Technologies Used

- Python
- YOLO26
- Ultralytics
- OpenCV
- Streamlit
- Pandas
- NumPy

## 📂 Project Structure

```text
Smart-Vision-Analytics/
│
├── app.py
├── main.py
├── analytics.py
├── report_generator.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── input/
│   └── Test.png
│
└── output/
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/siddhipatil09/Smart-Vision-Analytics.git
```

### 2. Navigate to the project directory

```bash
cd Smart-Vision-Analytics
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add YOLO model weights

Download the required YOLO26 model weights and place them in the project root directory.

For example:

```text
Smart-Vision-Analytics/
├── yolo26s.pt
└── yolo26m.pt
```

Model weights are excluded from this repository through `.gitignore`.

### 7. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📸 Application Workflow

1. Launch the Streamlit application.
2. Select the YOLO26 model.
3. Upload an image.
4. Configure the detection confidence threshold.
5. Run object detection.
6. View detected objects and bounding boxes.
7. Explore analytics and generate a detection report.

## 🎯 Project Objective

The objective of this project is to develop an interactive computer vision platform that combines object detection with visual analytics, making detection results easier to understand and analyze.

## 👩‍💻 Author

**Siddhi Gondepatil**

Computer Vision | Artificial Intelligence | Machine Learning

[GitHub Profile](https://github.com/siddhipatil09)

---

⭐ If you find this project interesting, feel free to explore the repository!
## 📸 Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Analytics
![Analytics](screenshots/analytics.png)

### Detection Report
![Detection Report](screenshots/detection_report.png)
