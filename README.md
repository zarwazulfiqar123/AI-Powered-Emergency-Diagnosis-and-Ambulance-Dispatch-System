# 🚑 AI-Powered Emergency Diagnosis and Ambulance Dispatch System

An intelligent emergency response system that uses Artificial Intelligence to predict diseases from patient symptoms, assess emergency severity, recommend appropriate hospitals, find the shortest route using the A* Search Algorithm, and optimally dispatch ambulances using a Genetic Algorithm.

---

## 📖 Project Overview

Traditional emergency response systems often rely on manual diagnosis and ambulance allocation, which can delay treatment during critical situations.

This project automates the emergency response process by integrating multiple Artificial Intelligence techniques into a single system. The application predicts diseases based on patient symptoms, determines the severity of the condition, recommends suitable hospitals, calculates the shortest path, and assigns the most appropriate ambulance for emergency response.

---

## ✨ Features

- 🩺 Disease Prediction using Naive Bayes
- 🔍 Secondary Prediction using K-Nearest Neighbors (KNN)
- 🚨 Emergency Severity Assessment
- 🏥 Intelligent Hospital Recommendation
- 🗺️ Shortest Route Calculation using A* Search Algorithm
- 🚑 Ambulance Dispatch Optimization using Genetic Algorithm
- 📋 Patient History Management
- 📊 Interactive Streamlit Dashboard
- 👨‍⚕️ Multi-patient Emergency Handling

---

## 🧠 AI Algorithms Used

### 1. Naive Bayes Classifier
- Predicts diseases based on patient symptoms.
- Provides probability and confidence scores.
- Used as the primary diagnosis model.

### 2. K-Nearest Neighbors (KNN)
- Performs diagnosis based on similarity with previous cases.
- Used as a secondary prediction model for comparison.

### 3. A* Search Algorithm
- Computes the shortest path from patient location to the selected hospital.
- Improves emergency response time.

### 4. Genetic Algorithm
- Optimizes ambulance assignment.
- Handles multiple emergency requests simultaneously.
- Minimizes overall travel distance and response time.

---

## 🏗️ System Workflow

1. Patient enters symptoms.
2. Disease is predicted using Naive Bayes.
3. KNN generates a secondary prediction.
4. Emergency severity is calculated.
5. Suitable hospital is recommended.
6. A* Search finds the optimal route.
7. Genetic Algorithm assigns the best ambulance.
8. Patient history is stored.

---

## 🛠️ Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- NetworkX
- Git
- GitHub

---

## 🚀 Installation

### Clone the repository

```bash
git clone https://github.com/USERNAME/AI-Powered-Emergency-Diagnosis-and-Ambulance-Dispatch-System.git
```

### Navigate to the project

```bash
cd AI-Powered-Emergency-Diagnosis-and-Ambulance-Dispatch-System
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

---

## 📊 Dataset

The project uses a Disease-Symptom dataset obtained from Kaggle.

The dataset was preprocessed by:

- Removing duplicate records
- Converting symptoms into binary feature vectors
- Splitting data into training and testing sets

---

## 📈 Evaluation

The machine learning models were evaluated using:

- Train/Test Split
- Accuracy Score
- K-Fold Cross Validation

The routing and dispatch modules were evaluated based on:

- Shortest route generation
- Ambulance allocation efficiency
- Multiple patient handling

---

## 🔮 Future Improvements

- Live GPS integration
- Google Maps API
- Real-time ambulance tracking
- Hospital database integration
- Patient authentication
- Electronic Medical Record (EMR) integration
- Deep Learning-based diagnosis
- Mobile Application
- Cloud Deployment

---

## 📚 References

- Artificial Intelligence: A Modern Approach – Russell & Norvig
- The Elements of Statistical Learning
- Kaggle Disease Symptom Dataset
- Python Documentation
- Streamlit Documentation

---

## 👥 Team Members

- **Zarwa Zulfiqar**

Department of Computer Science

University of Engineering and Technology (UET), Lahore New Campus

---

## 📄 License

This project is developed for academic purposes.

---

## ⭐ Support

If you found this project helpful, consider giving it a ⭐ on GitHub!
