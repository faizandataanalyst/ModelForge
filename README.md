# ModelForge
### An Interactive Machine Learning Platform

**Build. Preprocess. Train. Evaluate. Predict.**

ModelForge is an interactive, end-to-end machine learning platform designed to simplify the process of building and experimenting with machine learning models. It provides an accessible environment where users can upload datasets, explore their data, perform preprocessing, train multiple machine learning algorithms, compare model performance, and generate predictions through an intuitive interface.

Built with Python and Streamlit, ModelForge brings essential machine learning operations together in one platform, reducing the need for repetitive coding and making machine learning experimentation more accessible.

---

## Overview

Traditional machine learning workflows often require users to write separate scripts for data exploration, cleaning, preprocessing, model training, evaluation, and prediction.

ModelForge brings these stages together into a unified workflow.

Whether you are a data science student, machine learning practitioner, researcher, or developer, ModelForge provides an interactive environment to experiment with datasets and develop machine learning models.

### Key Capabilities

- Upload and explore datasets.
- Inspect dataset structure, dimensions, columns, and statistical summaries.
- Visualize data through charts and plots.
- Remove irrelevant or unnecessary columns.
- Select target variables for prediction.
- Perform automated and manual data preprocessing.
- Handle missing values using multiple imputation strategies.
- Apply feature scaling and normalization.
- Train classification and regression models.
- Compare machine learning algorithms.
- Evaluate model performance using relevant metrics.
- Generate predictions using trained models.
- Export trained models and prediction results.

---

## Features

### 1. Dataset Upload and Exploration

Import your own datasets and begin exploring them through an interactive interface.

**Supported formats:**
- CSV
- Excel
- TSV
- JSON

Explore your dataset through:

- Dataset preview.
- Dataset shape and dimensions.
- Statistical descriptions.
- Column names and data types.
- Dataset information.
- Data visualization.
- Column removal.

ModelForge also supports working with example datasets, allowing users to experiment without uploading their own data.

### 2. Data Preprocessing

Prepare datasets for machine learning through configurable preprocessing options.

**Missing Value Handling**

Choose from multiple strategies:

- Mean Imputation
- Median Imputation
- Most Frequent Imputation
- K-Nearest Neighbors (KNN) Imputation
- Iterative Imputation
- Fill with zero
- Drop missing values

**Feature Scaling**

Apply different scaling techniques depending on the dataset and algorithm:

- StandardScaler
- MinMaxScaler
- RobustScaler

**Additional Configuration**

- Remove unnecessary columns.
- Select target variables.
- Configure train-test splitting.
- Choose the appropriate machine learning task.
- Review preprocessing results.

### 3. Machine Learning Model Training

ModelForge supports supervised machine learning experiments through classification and regression workflows.

**Classification Algorithms**

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)

**Regression Algorithms**

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Support Vector Regressor (SVR)
- K-Nearest Neighbors Regressor

Users can select an algorithm and train models using their prepared datasets.

### 4. Model Evaluation and Comparison

Evaluate trained models to understand their performance and suitability for a particular prediction task.

Depending on the selected task and available metrics, evaluation can include:

**Classification**
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

**Regression**
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

ModelForge helps users examine model performance and compare different algorithms.

### 5. Prediction

Use trained models to generate predictions on new data.

The prediction workflow allows users to work with their trained models and obtain outputs without manually writing separate prediction scripts.

### 6. Export and Download

Export relevant outputs from your machine learning workflow, including:

- Trained machine learning models.
- Prediction results.
- Processed data, where supported.

---

## Technology Stack

ModelForge is developed using the following technologies:

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Scikit-learn | Machine learning and preprocessing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| OpenPyXL | Excel file processing |
| Docker | Containerization |
| GitHub Actions | CI/CD automation |
| Docker Hub | Container image registry |

---

## Machine Learning Workflow

ModelForge follows a structured machine learning pipeline:

1. **Data Input:** Upload a dataset or select an example dataset.
2. **Data Exploration:** Inspect the dataset, columns, data types, statistics, and visualizations.
3. **Data Preparation:** Remove unnecessary columns and select the target variable.
4. **Preprocessing:** Handle missing values and apply feature scaling.
5. **Data Splitting:** Divide the dataset into training and testing sets.
6. **Model Selection:** Choose classification or regression algorithms.
7. **Model Training:** Train the selected machine learning model.
8. **Evaluation:** Analyze model performance using appropriate evaluation metrics.
9. **Prediction:** Generate predictions using the trained model.
10. **Export:** Download supported models and results.

---

## Installation and Setup

### Prerequisites

Make sure you have installed:

- Python 3.11
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/faizandataanalyst/ModelForge.git
```

```bash
cd ModelForge
```

### 2. Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
```

```bash
pip install -r requirements.txt
```

### 4. Run ModelForge

```bash
streamlit run mml_app.py
```

Open the local application:

```text
http://localhost:8501
```

---

## Docker Deployment

ModelForge is containerized using Docker, making it possible to run the application in an isolated environment without manually configuring its Python dependencies.

### Pull the Docker Image

The published image is available on Docker Hub:

```bash
docker pull faaizantarkan/modelforge:latest
```

**Note:** The Docker Hub repository is currently private. Authenticate with an account that has access before pulling the image.

```bash
docker login -u faaizantarkan
```

Use your Docker Hub Personal Access Token when prompted.

### Run the Container

```bash
docker run -d -p 8501:8501 --name modelforge-app faaizantarkan/modelforge:latest
```

Access ModelForge:

```text
http://localhost:8501
```

### Stop the Container

```bash
docker stop modelforge-app
```

### Remove the Container

```bash
docker rm modelforge-app
```

---

## CI/CD Pipeline

ModelForge uses GitHub Actions to automate application checks and Docker image publishing.

The workflow is configured to run when code is pushed to the `main` branch.

### Automated Pipeline

1. GitHub Actions checks out the repository.
2. Python 3.11 is configured.
3. Dependencies are installed.
4. Python syntax is validated.
5. Docker Buildx is configured.
6. GitHub Actions authenticates with Docker Hub.
7. The Docker image is built.
8. The image is pushed to Docker Hub.

### Published Docker Image

**Docker Hub Repository:**

https://hub.docker.com/r/faaizantarkan/modelforge

**Image tags:**

- `latest`
- `sha-<commit-hash>`

GitHub repository secrets are used to authenticate securely:

- `DOCKERHUB_USERNAME`
- `DOCKERHUB_TOKEN`

Sensitive credentials are not stored directly in the workflow file.

---

## Project Structure

```text
ModelForge/
│
├── .github/
│   └── workflows/
│       └── python-app.yml
│
├── data/
│   └── uploaded/
│
├── .dockerignore
├── .gitignore
├── Dockerfile
├── ml_icon.png
├── mml_app.py
├── prompt_mml.md
├── README.md
└── requirements.txt
```

---

## Intended Audience

ModelForge is designed for:

- Students learning machine learning.
- Data science beginners and practitioners.
- Machine learning developers.
- Researchers experimenting with datasets.
- Developers looking for an interactive environment for supervised ML experimentation.

---

## Future Development

Potential areas for future improvements include:

- Expanded machine learning algorithm support.
- Automated hyperparameter optimization.
- Advanced feature engineering.
- Cross-validation and model selection.
- Explainable AI and feature importance.
- Support for additional machine learning tasks.
- NLP and text-based machine learning workflows.
- Experiment tracking and model versioning.
- Enhanced model deployment and monitoring.
- More advanced MLOps capabilities.

---

## Project Information

**Project:** ModelForge  
**Category:** Machine Learning / Data Science / MLOps  
**Framework:** Streamlit  
**Language:** Python  
**Containerization:** Docker  
**CI/CD:** GitHub Actions  
**Container Registry:** Docker Hub

**GitHub:**  
https://github.com/faizandataanalyst/ModelForge

**Docker Hub:**  
https://hub.docker.com/r/faaizantarkan/modelforge

---

## Author

Developed by **Muhammad Faizan Faisal**.

ModelForge is a project focused on simplifying machine learning experimentation and bringing essential ML workflows into one interactive platform.

---

**ModelForge — Turn Data Into Models.**
