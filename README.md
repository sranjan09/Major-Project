# Abnormal Movement Detection Using Smart Surveillance

### Major Project – R-CNN Implementation

## Project Overview

This project focuses on detecting abnormal movements and suspicious activities in surveillance videos using deep learning and computer vision techniques.

The system uses the **Region-based Convolutional Neural Network (R-CNN)** architecture to analyze visual information and identify potentially abnormal activities in surveillance footage.

The objective is to explore the application of deep learning-based object detection in smart surveillance systems and evaluate model performance through different evaluation techniques .

## Objectives

- Develop an R-CNN-based surveillance detection system.
- Detect objects and identify potentially abnormal movement patterns.
- Process surveillance video and image data.
- Evaluate model performance using different evaluation metrics.
- Explore the role of computer vision in intelligent surveillance systems.

## Technologies Used

- Python
- OpenCV
- TensorFlow / Deep Learning
- R-CNN Architecture
- NumPy
- Pandas
- Matplotlib
- VS Code

## Project Structure

```text
Major-Project/
│
├── rcnnproj/
│   ├── src/
│   │   ├── train.py
│   │   ├── detection.py
│   │   ├── model.py
│   │   ├── evaluate.py
│   │   ├── confidence_eval.py
│   │   ├── speed_eval.py
│   │   └── stats_eval.py
│   │
│   └── [other project files]
│
├── README.md
└── .gitignore
```

_Note: The structure above is illustrative. Adjust filenames and folders to match your actual implementation._

## Features

- Deep learning-based object detection.
- Surveillance video analysis.
- Model training and evaluation.
- Confidence-based evaluation.
- Detection speed analysis.
- Statistical performance evaluation.

## Model Evaluation

The implementation includes evaluation scripts for:

- Detection confidence
- Model performance statistics
- Processing speed
- Detection evaluation

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/sranjan09/Major-Project.git
cd Major-Project
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

Run the appropriate training or detection script from the `rcnnproj/src/` directory.

```bash
python rcnnproj/src/detection.py
```

_Make sure the required dependencies, trained model files, and dataset paths are configured before execution._

## Dataset

The project uses surveillance-related video/image data for model development and evaluation.

Dataset files are maintained separately and are not included in this GitHub repository because of their size.

## Applications

- Smart surveillance systems
- Suspicious activity monitoring
- Public-space monitoring
- Automated video analysis
- Intelligent security systems

## Future Scope

- Real-time surveillance processing.
- Improved detection accuracy.
- Integration with additional deep learning architectures.
- Automated alerts for suspicious activities.
- Deployment in smart security environments.

## Author

**Saurabh Ranjan**

B.Tech – Computer Science and Engineering

Amity University, Noida

---

**Project Type:** Major Project  
**Domain:** Artificial Intelligence, Deep Learning and Computer Vision  
**Model:** R-CNN
