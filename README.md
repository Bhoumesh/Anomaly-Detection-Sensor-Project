# Industrial Anomaly Detection System using Machine Learning

## 📌 Overview

This project implements an **Industrial Anomaly Detection System** using Machine Learning to identify abnormal patterns in sensor data.
It is designed to help industries detect early signs of machine malfunction, reduce downtime, and improve maintenance efficiency.

The system uses an **unsupervised learning approach** and provides an **interactive web application** built with Streamlit for real-time anomaly detection.

---

## 🎯 Problem Statement

Industrial machines generate continuous streams of sensor data such as temperature, pressure, vibration, and humidity.
Manually monitoring this data is inefficient and error-prone.

The challenge is to:

* Detect abnormal machine behavior automatically
* Identify potential failures early
* Reduce maintenance cost and unexpected breakdowns

---

## 🧠 Solution Approach

* Use **Isolation Forest**, an unsupervised machine learning algorithm, to detect anomalies
* Train the model on normal sensor behavior
* Detect data points that significantly deviate from normal patterns
* Deploy the trained model using a **Streamlit web application**

---

## 📂 Dataset

* Type: Industrial sensor data (CSV format)
* Nature: Numerical features only
* Examples of features:

  * Temperature
  * Pressure
  * Vibration
  * Humidity

> Note: Since anomaly detection is unsupervised, no target label is required.

---

## ⚙️ Tech Stack

* **Programming Language:** Python
* **Libraries:**

  * Pandas
  * NumPy
  * Scikit-learn
  * Matplotlib
  * Joblib
* **Web Framework:** Streamlit
* **Version Control:** Git & GitHub

---

## 🏗️ Project Architecture

```
Anomaly Detection Sensor/
│
├── app.py                  # Streamlit web application
├── requirements.txt        # Project dependencies
├── model/
│   ├── anomaly_model.pkl   # Trained Isolation Forest model
│   └── scaler.pkl          # StandardScaler used for preprocessing
```

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Bhoumesh/Anomaly-Detection-Sensor-Project.git
cd Anomaly-Detection-Sensor-Project
```

### 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 3️⃣ Run the Streamlit App

```bash
streamlit run app.py
```

### 4️⃣ Open in Browser

```
http://localhost:8501
```

---

## 📊 Features

* Upload sensor data CSV file
* Automatic anomaly detection
* Clear classification of **Normal** vs **Anomalous** data points
* Interactive data visualization
* User-friendly web interface

---

## 📈 Output

* A new column indicating anomaly status
* Count of normal and anomalous points
* Visual plot highlighting anomalies in red

---

## 🔮 Future Enhancements

* Real-time sensor data streaming
* Advanced anomaly detection using deep learning
* Cloud deployment with CI/CD pipeline
* Alert system for critical anomalies

---

## 👨‍💻 Author

**Bhoumesh Kr Dutta**
BSc Data Science Student
Interested in Machine Learning, Data Science, and AI-driven solutions

---

## ⭐ Acknowledgements

* Scikit-learn documentation
* Streamlit community
* Open-source datasets and tools
