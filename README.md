<<<<<<< HEAD

# Steel Surface Defect Detection

## Project Overview
This project focuses on detecting defects on steel surfaces
using Deep Learning and U-Net image segmentation.

The application provides a Streamlit web interface where
users can upload steel surface images and visualize
predicted defect segmentation.

## Technologies Used
- Python
- TensorFlow and Keras
- U-Net
- OpenCV
- NumPy
- Pandas
- Streamlit

## Features
- Upload steel surface images
- Image preprocessing
- U-Net based defect segmentation
- Original image visualization
- Predicted defect mask visualization
- Defect classification analysis
- Download processed results

## Project Structure

```text
steel_defect_vs_code/
├── app.py
├── steel_defect_detection.py
├── requirements.txt
├── README.md
├── .gitignore
└── data/
    ├── train.csv
    └── train_images/
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Train the Model

```bash
python steel_defect_detection.py
```

## Dataset
The training dataset is not included in this repository.
Download and configure the dataset separately before training.

## Model
The trained U-Net model is required for defect predictions.

## Author
Vinay V
=======
# Steel-Defect-Detection
AI-Based Steel Surface Defect Detection using Deep Learning and U-Net with Streamlit. 
>>>>>>> 542da213890499f2a85e0a7d6d8c351ef982d8db
