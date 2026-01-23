## TurboScan: Predictive Maintenance System

# NASA C-MAPSS Dataset Based Intelligent Maintenance Platform

## Overview

TurboScan is an end-to-end **Predictive Maintenance (PdM)** web application built using **machine learning and deep learning techniques on the NASA C-MAPSS dataset**. The system enables users to analyze **machine health, predict failures, estimate Remaining Useful Life (RUL), detect anomalies, and receive maintenance recommendations** — all through an interactive web interface.

The application supports both preloaded datasets and custom dataset uploads, automatically extracting machine IDs and allowing users to analyze each machine individually.



## Key Capabilities
	•	Automatic detection of all machine/unit IDs from uploaded datasets
	•	Machine-wise health monitoring and analysis
	•	Remaining Useful Life (RUL) prediction
	•	Failure probability estimation
	•	Anomaly detection
	•	Maintenance recommendation generation
	•	Interactive Flask-based web interface



## Tech Stack
	•	Backend: Python, Flask
	•	Machine Learning: XGBoost, DBSCAN
	•	Deep Learning: LSTM
	•	Data Processing: NumPy, Pandas, Scikit-learn
	•	Frontend: HTML, CSS, JavaScript
	•	Dataset: NASA C-MAPSS (FD001)



## Models Used
	•	RUL Prediction: LSTM Neural Network
	•	Failure Prediction: XGBoost Classifier
	•	Anomaly Detection: Statistical Analysis with DBSCAN
	•	Health Scoring: Composite score (0–100) derived from:
	•	Remaining Useful Life
	•	Failure probability
	•	Detected anomalies



## Project Structure

project/
├── app.py
├── models/
│   ├── rul_lstm_model.pkl
│   ├── failsoon_xgb.pkl
│   ├── anomaly_pipeline.pkl
│   ├── training_scaler.pkl
│   └── threshold.pkl
├── Dataset/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
├── templates/
│   └── index.html
├── static/
│   ├── css/
│   └── js/
└── requirements.txt

Note: Trained model files may be excluded from the public repository and can be generated using the provided notebooks.



## Setup Instructions

1. **Create a Virtual Environment**
    python -m venv venv
2. **Activate the Virtual Environment**

**Windows** 
venv\Scripts\activate

**macOS/Linux**
source venv/bin/activate

3. **Install Dependencies**
pip install -r requirements.txt

**Running the Application**

4. **Start the Flask Server**

python app.py

5. **Access the Application**
	•	Open a web browser
	•	Navigate to:

    http://127.0.0.1:5001

## Application Usage

1. **Preloaded Dataset**
	•	The application loads with a default NASA C-MAPSS dataset
	•	Automatically extracts all machine/unit IDs
	•	Use the machine selector dropdown to switch between machines
	•	View:
	•	Health score
	•	Remaining Useful Life (RUL)
	•	Failure probability
	•	Anomaly status
	•	Maintenance recommendations



2. **Upload Custom Dataset**
	•	Navigate to the Upload Dataset section
	•	Upload dataset files in NASA C-MAPSS format
	•	Supported format:
	•	unit_number
	•	time_in_cycles
	•	op_setting_1 to op_setting_3
	•	sensor_1 to sensor_21
	•	Once uploaded:
	•	All machine IDs are automatically detected
	•	Users can analyze each machine individually


**Features Summary**
	•	Real-time machine health monitoring
	•	Remaining Useful Life (RUL) prediction
	•	Failure probability estimation
	•	Anomaly detection
	•	Machine-specific maintenance recommendations
	•	User-friendly web interface



**Stopping the Application**
	•	Press Ctrl + C in the terminal
	•	Deactivate the virtual environment:

deactivate

**Dataset Reference**

This project uses the NASA C-MAPSS Turbofan Engine Degradation Dataset, widely used for predictive maintenance research and benchmarking.
