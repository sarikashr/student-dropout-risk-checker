# 🎓 Student Dropout Risk Checker

An early-warning machine learning application designed to estimate student dropout risk and support timely academic intervention.

## 📌 Project Overview

Student dropout is an important challenge in higher education. Identifying students who may be at risk can help educational institutions provide timely academic guidance and additional support.

The **Student Dropout Risk Checker** is a machine learning application that estimates the probability of student dropout based on demographic, application, financial, and first-semester academic information.

The application provides an estimated risk result through an interactive Streamlit interface. It is designed to support human decision-making, not replace it.

## 🎯 Project Objectives

- Identify students who may be at risk of dropping out.
- Apply machine learning techniques to student academic data.
- Engineer meaningful features from first-semester academic performance.
- Compare classification models and select a suitable model.
- Develop an interactive application for generating risk predictions.
- Package the application using Docker.

## 📊 Dataset

The project uses a student academic dataset containing:

- **4,424 student records**
- **36 original input fields**
- Demographic, application, financial, and academic information.

The original target contains three outcomes:

- Dropout
- Graduate
- Enrolled

For this binary classification project, the target was converted as follows:

- Dropout = 1
- Graduate and Enrolled = 0 (Not Dropout)

## ⚙️ Data Preparation and Feature Engineering

The project includes the following preparation steps:

- Cleaned column names and separated the target variable.
- Created a first-semester approval-rate feature to represent academic progress.
- Created a feature to identify students who passed no first-semester units.
- Excluded second-semester academic information to avoid future-data leakage in the early-warning setting.
- Split the dataset into training and testing sets using stratification.

## 🤖 Machine Learning

Two classification algorithms were compared:

- Logistic Regression
- Random Forest

The models were evaluated using stratified 5-fold cross-validation, with average precision used as the model-selection metric.

The selected model was trained and saved for use in the application.

MLflow was used to track experiment information and evaluation metrics.

## 📈 Model Evaluation

The following results are from the reported test evaluation. They should be kept in sync with the final trained model's `models/test_metrics.json`.

| Metric | Score |
|---|---:|
| Accuracy | 84.97% |
| Precision | 76.12% |
| Recall | 77.46% |
| F1-score | 76.79% |
| Average Precision | 87.71% |
| ROC-AUC | 91.63% |

## 🖥️ Application Features

- Interactive Streamlit user interface.
- Student personal and application information form.
- Financial and personal circumstances inputs.
- First-semester academic performance inputs.
- Estimated dropout-risk probability.
- Visual risk assessment result.
- Suggested next steps to support student follow-up.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- MLflow
- Joblib
- Docker
- Git and GitHub

## 📁 Project Structure

```text
student-dropout-risk-checker/
│
├── data/
│   ├── raw/
│   │   └── data.csv
│   └── processed/
│
├── models/
│   ├── dropout_model.joblib
│   └── test_metrics.json
│
├── src/
│   ├── features.py
│   └── train.py
│
├── app.py
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## 🚀 Run the Application with Docker

Make sure Docker Desktop is running.

Build the Docker image:

```bash
docker build -t student-dropout-checker .
```

Run the container:

```bash
docker run -d --name dropout-app -p 8501:8501 student-dropout-checker
```

Open the application in your browser:

```text
http://localhost:8501
```

To stop the container:

```bash
docker stop dropout-app
```

## ⚠️ Limitations

- Predictions are estimates and may not be correct for every student.
- Dataset-coded categories can be difficult to interpret.
- The model may reflect limitations or biases in the historical dataset.
- Some information is fixed in the current application rather than entered by the user.
- Predictions should support human review and should never be the sole basis for decisions about students.

## 🔮 Future Improvements

- Improve the user interface and input descriptions.
- Evaluate the model using additional student datasets.
- Improve the interpretability of predictions.
- Monitor model performance over time.
- Explore additional approaches to support early student intervention.

## 👩‍💻 Author

Developed as an Applied Machine Learning final project.

---

**Note:** This project is an educational prototype intended to demonstrate data preparation, feature engineering, model development, evaluation, experiment tracking, and application deployment.
