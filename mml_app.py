# ============================================================
# MACHINE LEARNING APPLICATION
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import pickle
import io
import os
from datetime import datetime
import base64

import matplotlib.pyplot as plt
import plotly.express as px

# ============================================================
# SKLEARN
# ============================================================

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer, KNNImputer

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    LabelEncoder
)

from sklearn.model_selection import train_test_split

# Regression
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

# Classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Metrics
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Machine Learning Application",
    page_icon="ml_icon.png",
    layout="wide"
)


# ============================================================
# DATA STORAGE
# ============================================================

# Uploaded datasets will be stored here
DATA_FOLDER = os.path.join(
    "data",
    "uploaded"
)

# Automatically create the folder if it doesn't exist
os.makedirs(
    DATA_FOLDER,
    exist_ok=True
)


# ============================================================
# HELPER FUNCTION
# ============================================================

def save_uploaded_file(uploaded_file):

    """
    Save the user's uploaded dataset to the computer
    running the Streamlit application.

    A timestamp is added to the filename to prevent
    overwriting an existing file.
    """

    original_filename = uploaded_file.name

    # Separate filename and extension
    filename, extension = os.path.splitext(
        original_filename
    )

    # Create timestamp
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    # Create unique filename
    saved_filename = (
        f"{filename}_{timestamp}{extension}"
    )

    # Full path
    file_path = os.path.join(
        DATA_FOLDER,
        saved_filename
    )

    # Save uploaded file
    with open(
        file_path,
        "wb"
    ) as file:

        file.write(
            uploaded_file.getbuffer()
        )

    return file_path


# ============================================================
# LOAD UPLOADED DATA
# ============================================================

def load_uploaded_data(uploaded_file):

    file_name = uploaded_file.name.lower()

    if file_name.endswith(".csv"):

        return pd.read_csv(
            uploaded_file
        )

    elif file_name.endswith(".tsv"):

        return pd.read_csv(
            uploaded_file,
            sep="\t"
        )

    elif file_name.endswith(".xlsx"):

        return pd.read_excel(
            uploaded_file
        )

    elif file_name.endswith(".xls"):

        return pd.read_excel(
            uploaded_file
        )

    elif file_name.endswith(".json"):

        return pd.read_json(
            uploaded_file
        )

    else:

        raise ValueError(
            "Unsupported file format."
        )


# ============================================================
# EXAMPLE DATASETS
# ============================================================

def load_example_dataset(dataset_name):

    if dataset_name == "Titanic":

        return sns.load_dataset(
            "titanic"
        )

    elif dataset_name == "Tips":

        return sns.load_dataset(
            "tips"
        )

    elif dataset_name == "Iris":

        return sns.load_dataset(
            "iris"
        )

    return None


# ============================================================
# IDENTIFY ID-LIKE COLUMNS
# ============================================================

def identify_id_columns(df):

    id_columns = []

    id_keywords = [
        "id",
        "identifier",
        "code",
        "uuid",
        "country_code",
        "customer_id",
        "user_id",
        "record_id"
    ]

    for column in df.columns:

        column_lower = (
            str(column)
            .lower()
            .strip()
        )

        # Explicit ID-like names
        if any(
            keyword == column_lower
            or column_lower.endswith(
                "_" + keyword
            )
            or column_lower.endswith(
                keyword
            )
            for keyword in id_keywords
        ):

            id_columns.append(
                column
            )

            continue

        # Name / location identifiers
        if column_lower in [
            "name",
            "country",
            "country_name",
            "city",
            "state",
            "customer_name"
        ]:

            id_columns.append(
                column
            )

            continue

        # Highly unique columns
        if len(df) > 20:

            unique_ratio = (
                df[column]
                .nunique(
                    dropna=True
                )
                / len(df)
            )

            if unique_ratio >= 0.98:

                id_columns.append(
                    column
                )

    return list(
        dict.fromkeys(
            id_columns
        )
    )


# ============================================================
# RECOMMEND TARGET
# ============================================================

def recommend_target(df):

    id_columns = identify_id_columns(
        df
    )

    candidates = [
        column
        for column in df.columns
        if column not in id_columns
    ]

    if not candidates:

        candidates = list(
            df.columns
        )

    # Prefer 2022
    for column in candidates:

        if (
            str(column)
            .lower()
            .strip()
            == "2022"
        ):

            return column

    # Prefer numeric column
    numeric_columns = [
        column
        for column in candidates
        if pd.api.types.is_numeric_dtype(
            df[column]
        )
    ]

    if numeric_columns:

        return numeric_columns[0]

    return candidates[0]


# ============================================================
# IDENTIFY PROBLEM TYPE
# ============================================================

def identify_problem(y):

    y = y.dropna()

    if len(y) == 0:

        return "Classification"

    # Non-numeric = Classification
    if not pd.api.types.is_numeric_dtype(
        y
    ):

        return "Classification"

    unique_values = y.nunique()

    # Integer with few classes
    if (
        pd.api.types.is_integer_dtype(y)
        and unique_values <= 10
    ):

        return "Classification"

    # Small number of unique values
    if unique_values <= 5:

        return "Classification"

    return "Regression"


# ============================================================
# PREPROCESSING
# ============================================================

def fit_preprocessor(
    X_train,
    X_test,
    y_train,
    y_test,
    problem_type,
    missing_value_strategy,
    imputation_method,
    scaling_method
):

    X_train = X_train.copy()
    X_test = X_test.copy()

    y_train = y_train.copy()
    y_test = y_test.copy()

    feature_encoders = {}

    # ========================================================
    # CATEGORICAL COLUMNS
    # ========================================================

    categorical_columns = (
        X_train
        .select_dtypes(
            include=[
                "object",
                "category",
                "bool"
            ]
        )
        .columns
        .tolist()
    )

    # ========================================================
    # ENCODE CATEGORICAL FEATURES
    # ========================================================

    for column in categorical_columns:

        X_train[column] = (
            X_train[column]
            .fillna("Missing")
            .astype(str)
        )

        X_test[column] = (
            X_test[column]
            .fillna("Missing")
            .astype(str)
        )

        encoder = LabelEncoder()

        combined_values = pd.concat(
            [
                X_train[column],
                pd.Series(
                    ["__UNKNOWN__"]
                )
            ],
            ignore_index=True
        )

        encoder.fit(
            combined_values
        )

        known_classes = set(
            encoder.classes_
        )

        X_train[column] = (
            X_train[column]
            .apply(
                lambda x:
                x
                if x in known_classes
                else "__UNKNOWN__"
            )
        )

        X_test[column] = (
            X_test[column]
            .apply(
                lambda x:
                x
                if x in known_classes
                else "__UNKNOWN__"
            )
        )

        X_train[column] = (
            encoder.transform(
                X_train[column]
            )
        )

        X_test[column] = (
            encoder.transform(
                X_test[column]
            )
        )

        feature_encoders[
            column
        ] = encoder

    # ========================================================
    # NUMERICAL COLUMNS
    # ========================================================

    numerical_columns = (
        X_train
        .select_dtypes(
            include=[np.number]
        )
        .columns
        .tolist()
    )

    # ========================================================
    # MISSING VALUE HANDLING / IMPUTATION
    # ========================================================

    imputer = None

    if len(numerical_columns) > 0:

        if missing_value_strategy == "Drop Rows":

            train_valid = ~X_train[numerical_columns].isna().any(axis=1)
            test_valid = ~X_test[numerical_columns].isna().any(axis=1)

            X_train = X_train.loc[train_valid]
            y_train = y_train.loc[train_valid]

            X_test = X_test.loc[test_valid]
            y_test = y_test.loc[test_valid]

        elif missing_value_strategy == "Fill with 0":

            X_train[numerical_columns] = X_train[numerical_columns].fillna(0)
            X_test[numerical_columns] = X_test[numerical_columns].fillna(0)

        elif missing_value_strategy == "Impute Missing Values":

            if imputation_method == "Mean Imputer":
                imputer = SimpleImputer(strategy="mean")

            elif imputation_method == "Median Imputer":
                imputer = SimpleImputer(strategy="median")

            elif imputation_method == "Most Frequent Imputer":
                imputer = SimpleImputer(strategy="most_frequent")

            elif imputation_method == "KNN Imputer":
                imputer = KNNImputer(n_neighbors=5)

            else:
                imputer = IterativeImputer(
                    max_iter=10,
                    random_state=42
                )

            X_train[numerical_columns] = imputer.fit_transform(
                X_train[numerical_columns]
            )

            X_test[numerical_columns] = imputer.transform(
                X_test[numerical_columns]
            )

    target_encoder = None

    # Remove missing targets
    valid_train = ~y_train.isna()
    valid_test = ~y_test.isna()

    X_train = X_train.loc[
        valid_train
    ]

    y_train = y_train.loc[
        valid_train
    ]

    X_test = X_test.loc[
        valid_test
    ]

    y_test = y_test.loc[
        valid_test
    ]

    # ========================================================
    # CLASSIFICATION TARGET ENCODING
    # ========================================================

    if problem_type == "Classification":

        if (
            y_train.dtype == "object"
            or str(
                y_train.dtype
            ) == "category"
            or y_train.dtype == "bool"
        ):

            y_train = (
                y_train
                .astype(str)
            )

            y_test = (
                y_test
                .astype(str)
            )

            target_encoder = LabelEncoder()

            target_encoder.fit(
                y_train
            )

            known_classes = set(
                target_encoder.classes_
            )

            y_test = y_test.apply(
                lambda x:
                x
                if x in known_classes
                else target_encoder.classes_[0]
            )

            y_train = (
                target_encoder
                .transform(
                    y_train
                )
            )

            y_test = (
                target_encoder
                .transform(
                    y_test
                )
            )

    # ========================================================
    # FEATURE SCALING
    # ========================================================

    if scaling_method == "Min-Max Scaler":
        scaler = MinMaxScaler()

    elif scaling_method == "Robust Scaler":
        scaler = RobustScaler()

    else:
        scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        imputer,
        scaler,
        feature_encoders,
        target_encoder,
        numerical_columns
    )


# ============================================================
# GET MODELS
# ============================================================

def get_models(problem_type):

    if problem_type == "Regression":

        return {

            "Linear Regression":
                LinearRegression(),

            "Decision Tree":
                DecisionTreeRegressor(
                    random_state=42
                ),

            "Random Forest":
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42
                ),

            "Support Vector Machine":
                SVR(),

            "K-Nearest Neighbors":
                KNeighborsRegressor()
        }

    return {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=100,
                random_state=42
            ),

        "Support Vector Machine":
            SVC(
                probability=True,
                random_state=42
            ),

        "K-Nearest Neighbors":
            KNeighborsClassifier()
    }


# ============================================================
# TRAIN AND EVALUATE
# ============================================================

def train_and_evaluate(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    problem_type
):

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(
        X_test
    )

    # ========================================================
    # REGRESSION
    # ========================================================

    if problem_type == "Regression":

        mse = mean_squared_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mse
        )

        mae = mean_absolute_error(
            y_test,
            predictions
        )

        r2 = r2_score(
            y_test,
            predictions
        )

        metrics = {

            "MSE": mse,

            "RMSE": rmse,

            "MAE": mae,

            "R2 Score": r2
        }

        score = r2

    # ========================================================
    # CLASSIFICATION
    # ========================================================

    else:

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            average="weighted",
            zero_division=0
        )

        metrics = {

            "Accuracy": accuracy,

            "Precision": precision,

            "Recall": recall,

            "F1 Score": f1
        }

        # AUROC
        try:

            if hasattr(
                model,
                "predict_proba"
            ):

                probabilities = (
                    model.predict_proba(
                        X_test
                    )
                )

                if len(
                    np.unique(
                        y_test
                    )
                ) == 2:

                    auc = roc_auc_score(
                        y_test,
                        probabilities[:, 1]
                    )

                    metrics[
                        "AUROC"
                    ] = auc

        except Exception:

            pass

        score = f1

    return (
        model,
        predictions,
        metrics,
        score
    )


# ============================================================
# CREATE MODEL PACKAGE
# ============================================================

def create_model_package():

    return {

        "model":
            st.session_state[
                "best_model"
            ],

        "algorithm":
            st.session_state[
                "best_algorithm"
            ],

        "features":
            st.session_state[
                "feature_columns"
            ],

        "feature_encoders":
            st.session_state[
                "feature_encoders"
            ],

        "target_encoder":
            st.session_state[
                "target_encoder"
            ],

        "scaler":
            st.session_state[
                "scaler"
            ],

        "imputer":
            st.session_state[
                "imputer"
            ],

        "missing_value_strategy":
            st.session_state.get(
                "missing_value_strategy"
            ),

        "imputation_method":
            st.session_state.get(
                "imputation_method"
            ),

        "scaling_method":
            st.session_state.get(
                "scaling_method"
            ),

        "problem_type":
            st.session_state[
                "problem_type"
            ],

        "numerical_columns":
            st.session_state[
                "numerical_columns"
            ],

        "target":
            st.session_state[
                "target_column"
            ]
    }


# ============================================================
# SESSION STATE
# ============================================================

defaults = {

    "best_model": None,

    "best_algorithm": None,

    "feature_columns": None,

    "feature_encoders": {},

    "target_encoder": None,

    "scaler": None,

    "imputer": None,

    "missing_value_strategy": "Impute Missing Values",

    "imputation_method": "Mean Imputer",

    "scaling_method": "Standard Scaler",

    "problem_type": None,

    "numerical_columns": [],

    "target_column": None,

    "original_X": None,

    "model_trained": False,

    "dataset_signature": None,

    "saved_file_path": None
}

for key, value in defaults.items():

    if key not in st.session_state:

        st.session_state[
            key
        ] = value

# ============================================================
# MAIN PAGE HEADER
# ============================================================

col1, col2 = st.columns([8, 8], gap="large")

with col1:
    st.image("ml_icon.png", width=400)

#with col2:
    #st.markdown("# ModelForge")
    # st.caption("Tarkan Portfolio Project")

# st.divider()

# ============================================================
# WELCOME AND GUIDE
# ============================================================

st.success(
    "Welcome! Upload a dataset or select an example "
    "dataset to build a Machine Learning model."
)


# ============================================================
# ABOUT & BIO
# ============================================================

#with st.sidebar.expander("Bio", expanded=False):

#    st.markdown("""
#    ### Muhammad Faizan Faisal

#    **AI / Machine Learning Developer**

#    I am a Computer Science and AI-focused learner. I work on **Machine Learning, Data Science,
#    NLP, RAG systems, and MLOps**.
#    My focus is on building practical AI applications that connect
#    data, machine learning models, and real-world deployment.
#
#    **Core Interests:**
#    - Machine Learning & AI
#    - Data Science
#    - NLP & RAG
#    - MLOps & Deployment
#    - Python
#    - AI Applications

#    **Links**:
#    - LinkedIn: https://www.linkedin.com/in/muhammad-faizan-faisal-30b73325b/
#    - GitHub: https://github.com/faizandataanalyst
#    """)

# ============================================================
# ABOUT
# ============================================================

with st.sidebar.expander("About", expanded=False):

    st.markdown("""
    ### About ModelForge — Machine Learning Platform

ModelForge is an interactive machine learning platform designed to simplify the process of building, training, evaluating, and deploying predictive models. It provides a structured, user-friendly workflow that allows users to work with relational/tabular data and NLP-oriented text datasets without needing to build every machine learning pipeline from scratch.

The platform helps users prepare datasets, select features and target variables, preprocess data, train multiple algorithms, compare model performance, and generate predictions using the best-performing model.

Key Features:

1. Dataset Upload: Import CSV, Excel, TSV, and JSON files.
2. Example Datasets: Explore the application using supported sample datasets.
3. Data Exploration: Inspect dataset dimensions, columns, data types, missing values, and basic statistics.
4. Data Cleaning: Remove irrelevant columns and handle missing values using supported imputation methods.
5. Feature and Target Selection: Select input features and the target variable for prediction.
6. Problem Type Selection: Identify or select classification and regression tasks.
7. Data Splitting: Divide datasets into training and testing sets to evaluate model performance on unseen data.
8. Data Preprocessing: Apply encoding, imputation, and feature scaling where appropriate.
9. Model Training: Train multiple machine learning algorithms and compare their performance.
10. Model Evaluation: Evaluate models using suitable classification or regression metrics.
11. Best Model Selection: Identify the best-performing model according to the selected evaluation metric.
12. Model Export: Download the trained model for supported external workflows.
13. Processed Data Export: Download preprocessed datasets for further analysis.
14. Prediction on New Data: Generate predictions using a trained model and compatible input features.

Supported Data Types and Use Cases

1. Relational and Tabular Data

ModelForge is suitable for structured datasets organized into rows and columns, including data exported from relational databases, spreadsheets, and analytical systems.

Important: The current workflow operates on uploaded tabular files. It does not necessarily connect directly to SQL databases or automatically join multiple relational tables.

Supported Machine Learning Algorithms

Regression:
1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. Support Vector Regressor (SVR)
5. K-Nearest Neighbor Regressor

Classification:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Support Vector Classifier (SVC)
5. K-Nearest Neighbor Classifier

The available algorithms depend on the selected problem type and the application's implementation.

How to Use ModelForge

Step 1: Upload a Dataset

Upload a supported CSV, Excel, TSV, or JSON file, or select an available example dataset.
Ensure the dataset is organized into rows and columns, with each row representing an observation and each column representing a feature or target.

Step 2: Explore and Clean the Data
Inspect the dataset, identify missing values, and remove unnecessary columns, such as irrelevant identifiers or redundant variables.
Choose appropriate missing-value handling methods according to the dataset and the application's available options.

Step 3: Select Features and Target
Choose the columns that will be used as model inputs and select the target column you want to predict.
For example, in a diabetes prediction dataset, patient measurements may serve as input features while the diabetes outcome is the target.
For NLP tasks, select numerical text features or representations supported by the application.

Step 4: Choose the Problem Type
Select the appropriate task:
Classification: Predict categories or classes, such as diabetic versus non-diabetic.
Regression: Predict continuous numerical values, such as sales or prices.
Use the application's automatic problem-type detection if available, and verify that the selected task matches your target variable.

Step 5: Configure Data Preprocessing
Configure the training and testing split, missing-value imputation, categorical encoding, and feature scaling as appropriate.
Preprocessing should be fitted on training data and then applied to testing data to help prevent data leakage.
Not every preprocessing operation is appropriate for every dataset or algorithm.

Step 6: Train and Compare Models
Train the supported algorithms for your selected problem type. Compare their evaluation results using appropriate metrics.
For classification, useful metrics may include accuracy, precision, recall, F1-score, and ROC-AUC when supported.
For regression, useful metrics may include R², mean absolute error (MAE), and root mean squared error (RMSE), depending on the application's implementation.

Step 7: Select and Download the Best Model
Review the comparison results and select the model with the strongest performance according to an appropriate evaluation metric.
Download the trained model if you want to reuse it in another Python application or supported deployment workflow.

Step 8: Download Processed Data
Export the preprocessed dataset for further analysis, reporting, or experimentation.

Step 9: Make Predictions
Provide new data with the same required input features and compatible data types as those used during training. Use the trained model to generate predictions.
For reliable results, ensure that new data receives the same preprocessing transformations used during training.

Intended Audience

ModelForge is designed for students, data analysts, aspiring machine learning engineers, researchers, and developers who want to experiment with machine learning workflows through an accessible interface.

Disclaimer
ModelForge is an analytical tool. Model predictions are estimates based on the training data and should not be treated as guaranteed outcomes. Predictions involving health, finance, or other high-impact decisions require appropriate validation and expert review.
    """)

# ============================================================
# DATASET SETTINGS
# ============================================================

st.header("Dataset Settings")

data_source = st.radio(
    "Choose your data source:",
    [
        "Upload My Dataset",
        "Use Example Dataset"
    ],
    horizontal=True,
    key="data_source_radio"
)

# ============================================================
# LOAD DATA
# ============================================================

df = None

# ============================================================
# USER UPLOAD
# ============================================================

if data_source == "Upload My Dataset":

    MAX_FILE_SIZE = 200 * 1024 * 1024  # 200 MB

    uploaded_file = st.file_uploader(
        "Upload your dataset (Maximum 200 MB)",
        type=[
            "csv",
            "xlsx",
            "xls",
            "tsv",
            "json"
        ],
        key="dataset_uploader"
    )

    if uploaded_file is not None:

        if uploaded_file.size > MAX_FILE_SIZE:

            st.error(
                "File is too large. Maximum allowed size is 200 MB."
            )

            st.stop()

        try:

            # =================================================
            # SAVE ORIGINAL FILE TO COMPUTER
            # =================================================

            # Avoid saving the exact same uploaded file
            # repeatedly during Streamlit reruns.

            current_file_signature = (
                uploaded_file.name,
                uploaded_file.size
            )

            if (
                st.session_state.get(
                    "uploaded_file_signature"
                )
                != current_file_signature
            ):

                saved_file_path = save_uploaded_file(
                    uploaded_file
                )

                st.session_state[
                    "saved_file_path"
                ] = saved_file_path

                st.session_state[
                    "uploaded_file_signature"
                ] = current_file_signature

            # =================================================
            # LOAD DATA
            # =================================================

            df = load_uploaded_data(
                uploaded_file
            )

            st.success(
                "Dataset uploaded successfully!"
            )

        except Exception as error:

            st.error(
                f"Error: {error}"
            )


# ============================================================
# EXAMPLE DATASET
# ============================================================

else:

    dataset_name = st.selectbox(
        "Select Example Dataset:",
        [
            "Titanic",
            "Tips",
            "Iris"
        ],
        key="example_dataset_select"
    )

    try:

        df = load_example_dataset(
            dataset_name
        )

        st.success(
            f"{dataset_name} loaded!"
        )

    except Exception as error:

        st.error(
            f"Error: {error}"
        )

# ============================================================
# CONTINUE IF DATA EXISTS
# ============================================================

if df is not None:

    # ========================================================
    # DATASET SIGNATURE
    # ========================================================

    dataset_signature = (
        tuple(df.columns),
        df.shape
    )

    if (
        st.session_state.get(
            "dataset_signature"
        )
        != dataset_signature
    ):

        st.session_state[
            "best_model"
        ] = None

        st.session_state[
            "best_algorithm"
        ] = None

        st.session_state[
            "model_trained"
        ] = False

        st.session_state[
            "dataset_signature"
        ] = dataset_signature


    # ========================================================
# STOP IF NO DATA IS LOADED
# ========================================================

if df is None:

    st.info(
        "Please upload a dataset or select an example dataset to continue."
    )

    st.stop()


# ========================================================
# STEP 1
# ========================================================

st.header("Basic Data Information")


# --------------------------------------------------------
# IDENTIFY NUMERIC COLUMNS
# --------------------------------------------------------

numeric_columns = df.select_dtypes(
    include=np.number
).columns.tolist()


# --------------------------------------------------------
# TABS
# --------------------------------------------------------

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Data Head",
        "Shape",
        "Description",
        "Information",
        "Column Names",
        "Plots and Charts"
    ]
)


# ========================================================
# TAB 1 - DATA HEAD
# ========================================================

with tab1:

    st.dataframe(
        df.head(),
        use_container_width=True
    )


# ========================================================
# TAB 2 - SHAPE
# ========================================================

with tab2:

    col1, col2 = st.columns(2)

    col1.metric(
        "Rows",
        df.shape[0]
    )

    col2.metric(
        "Columns",
        df.shape[1]
    )


# ========================================================
# TAB 3 - DESCRIPTION
# ========================================================

with tab3:

    try:

        st.dataframe(
            df.describe(
                include="all"
            ).T,
            use_container_width=True
        )

    except Exception as error:

        st.warning(
            f"Unable to generate description: {error}"
        )


# ========================================================
# TAB 4 - INFORMATION
# ========================================================

with tab4:

    buffer = io.StringIO()

    df.info(
        buf=buffer
    )

    st.text(
        buffer.getvalue()
    )


# ========================================================
# TAB 5 - COLUMN NAMES
# ========================================================

with tab5:

    st.write(
        list(df.columns)
    )


# ========================================================
# TAB 6 - PLOTS AND CHARTS
# ========================================================

with tab6:

    st.subheader("Data Visualization")

    # ----------------------------------------------------
    # SELECT PLOT TYPE
    # ----------------------------------------------------

    plot_type = st.selectbox(
        "Select Plot Type",
        [
            "Line",
            "Scatter",
            "Bar",
            "Histogram",
            "Box",
            "KDE",
            "Pairplot",
            "Heatmap"
        ],
        key="plot_type"
    )


    # ====================================================
    # LINE / SCATTER / BAR
    # ====================================================

    if plot_type in [
        "Line",
        "Scatter",
        "Bar"
    ]:

        if len(numeric_columns) == 0:

            st.warning(
                "No numeric columns are available for this chart."
            )

        else:

            # ------------------------------------------------
            # X-AXIS
            # ------------------------------------------------

            x_axis = st.selectbox(
                "Select X-axis",
                df.columns.tolist(),
                key="plot_x_axis"
            )


            # ------------------------------------------------
            # Y-AXIS
            # ------------------------------------------------

            y_axis = st.selectbox(
                "Select Y-axis",
                numeric_columns,
                key="plot_y_axis"
            )


            # =================================================
            # LINE CHART
            # =================================================

            if plot_type == "Line":

                fig = px.line(
                    df,
                    x=x_axis,
                    y=y_axis,
                    title=f"{y_axis} by {x_axis}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


            # =================================================
            # SCATTER CHART
            # =================================================

            elif plot_type == "Scatter":

                fig = px.scatter(
                    df,
                    x=x_axis,
                    y=y_axis,
                    title=f"{y_axis} vs {x_axis}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


            # =================================================
            # BAR CHART
            # =================================================

            elif plot_type == "Bar":

                fig = px.bar(
                    df,
                    x=x_axis,
                    y=y_axis,
                    title=f"{y_axis} by {x_axis}"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


    # ====================================================
    # HISTOGRAM
    # ====================================================

    elif plot_type == "Histogram":

        if len(numeric_columns) == 0:

            st.warning(
                "No numeric columns are available for a histogram."
            )

        else:

            numeric_column = st.selectbox(
                "Select Numeric Column",
                numeric_columns,
                key="histogram_column"
            )

            fig = px.histogram(
                df,
                x=numeric_column,
                title=f"Histogram of {numeric_column}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


    # ====================================================
    # BOX PLOT
    # ====================================================

    elif plot_type == "Box":

        if len(numeric_columns) == 0:

            st.warning(
                "No numeric columns are available for a box plot."
            )

        else:

            numeric_column = st.selectbox(
                "Select Numeric Column",
                numeric_columns,
                key="box_column"
            )

            fig = px.box(
                df,
                y=numeric_column,
                title=f"Box Plot of {numeric_column}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


    # ====================================================
    # KDE PLOT
    # ====================================================

    elif plot_type == "KDE":

        if len(numeric_columns) == 0:

            st.warning(
                "No numeric columns are available for a KDE plot."
            )

        else:

            numeric_column = st.selectbox(
                "Select Numeric Column",
                numeric_columns,
                key="kde_column"
            )

            fig = px.histogram(
                df,
                x=numeric_column,
                marginal="rug",
                histnorm="probability density",
                title=f"KDE Distribution of {numeric_column}"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


    # ====================================================
    # PAIRPLOT
    # ====================================================

    elif plot_type == "Pairplot":

        if len(numeric_columns) < 2:

            st.warning(
                "Pairplot requires at least two numeric columns."
            )

        else:

            selected_columns = st.multiselect(
                "Select columns for Pairplot",
                numeric_columns,
                default=numeric_columns[
                    :min(4, len(numeric_columns))
                ],
                key="pairplot_columns"
            )

            if len(selected_columns) < 2:

                st.warning(
                    "Please select at least two numeric columns."
                )

            else:

                pairplot_data = df[
                    selected_columns
                ].dropna()

                if pairplot_data.empty:

                    st.warning(
                        "There is no valid data available "
                        "for the selected columns."
                    )

                else:

                    fig = px.scatter_matrix(
                        pairplot_data,
                        dimensions=selected_columns,
                        title="Pairplot"
                    )

                    fig.update_traces(
                        diagonal_visible=True
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )


    # ====================================================
    # HEATMAP
    # ====================================================

    elif plot_type == "Heatmap":

        if len(numeric_columns) < 2:

            st.warning(
                "Heatmap requires at least two numeric columns."
            )

        else:

            # ------------------------------------------------
            # CALCULATE CORRELATION
            # ------------------------------------------------

            correlation = df[
                numeric_columns
            ].corr()


            # ------------------------------------------------
            # CREATE HEATMAP
            # ------------------------------------------------

            fig = px.imshow(
                correlation,
                text_auto=True,
                aspect="auto",
                title="Correlation Heatmap"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


# ========================================================
# STEP 2
# ========================================================

st.header("Column Removal")


# --------------------------------------------------------
# REMOVE COLUMNS?
# --------------------------------------------------------

remove_columns = st.radio(
    "Do you want to remove any columns?",
    [
        "No",
        "Yes"
    ],
    horizontal=True,
    key="remove_columns_radio"
)


columns_to_remove = []


# ========================================================
# COLUMN SELECTION
# ========================================================


# ========================================================
# COLUMN SELECTION
# ========================================================

if remove_columns == "Yes":

    columns_to_remove = st.multiselect(
        "Which columns do you want to remove?",
        options=df.columns.tolist(),
        key="columns_to_remove"
    )

    if columns_to_remove:
        df = df.drop(columns=columns_to_remove)

        st.success(
            f"Removed {len(columns_to_remove)} column(s)."
        )

        st.write("Removed:", columns_to_remove)
        st.write("Remaining columns:", list(df.columns))

    else:
        st.info("No columns selected for removal.")

if len(df.columns) < 2:
    st.error("At least two columns are required.")
    st.stop()



    # ----------------------------------------------------
    # REMOVE SELECTED COLUMNS
    # ----------------------------------------------------

    if columns_to_remove:

        df = df.drop(
            columns=columns_to_remove
        )

        st.success(
            f"Removed {len(columns_to_remove)} column(s)."
        )

        st.write(
            "Removed:",
            columns_to_remove
        )

        st.write(
            "Remaining columns:",
            list(df.columns)
        )

    else:

        st.info(
            "No columns selected for removal."
        )


    # ========================================================
    # CHECK COLUMNS
    # ========================================================

    if len(df.columns) < 2:

        st.error(
            "At least two columns are required."
        )

        st.stop()


    # ========================================================
    # STEP 3
    # ========================================================

    st.header(
        "Select Features and Target"
    )

    recommended_target = recommend_target(
        df
    )

    target_column = st.selectbox(
        "Select Target Column:",
        df.columns.tolist(),
        index=df.columns.tolist().index(
            recommended_target
        )
        if recommended_target in df.columns
        else 0
    )

    # ========================================================
    # FEATURES
    # ========================================================

    id_columns = identify_id_columns(
        df
    )

    available_features = [
        column
        for column in df.columns
        if column != target_column
    ]

    recommended_features = [
        column
        for column in available_features
        if column not in id_columns
    ]

    feature_columns = st.multiselect(
        "Select Feature Columns:",
        available_features,
        default=recommended_features
    )

    if not feature_columns:

        st.warning(
            "Please select at least one feature."
        )

        st.stop()


    # ========================================================
    # X AND Y
    # ========================================================

    X = df[
        feature_columns
    ].copy()

    y = df[
        target_column
    ].copy()


    # ========================================================
    # STEP 4
    # ========================================================

    st.header(
        "Problem Identification"
    )

    problem_type = identify_problem(
        y
    )

    if problem_type == "Regression":

        st.info(
            "Regression problem detected."
        )

    else:

        st.success(
            "Classification problem detected."
        )


    # ========================================================
    # STEP 5
    # ========================================================

    st.header(
        "Train-Test Split"
    )

    test_percentage = st.slider(
    "Test Data Percentage:",
    min_value=10,
    max_value=40,
    value=20,
    step=5,
    key="test_percentage_slider"
    )

    test_size = (
        test_percentage / 100
    )

    st.write(
        f"Training: **{100 - test_percentage}%**"
    )

    st.write(
        f"Testing: **{test_percentage}%**"
    )


    # ========================================================
    # REMOVE MISSING TARGETS
    # ========================================================

    valid_target = ~y.isna()

    X = X.loc[
        valid_target
    ].copy()

    y = y.loc[
        valid_target
    ].copy()


    # ========================================================
    # STRATIFICATION
    # ========================================================

    stratify_data = None

    if problem_type == "Classification":

        class_counts = y.value_counts()

        if (
            len(class_counts) > 1
            and class_counts.min() >= 2
        ):

            stratify_data = y


    # ========================================================
    # SPLIT
    # ========================================================

    try:

        (
            X_train_raw,
            X_test_raw,
            y_train_raw,
            y_test_raw
        ) = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=stratify_data
        )

    except ValueError:

        (
            X_train_raw,
            X_test_raw,
            y_train_raw,
            y_test_raw
        ) = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42
        )


# ========================================================
# STEP 5: TARGET COLUMN SELECTION
# ========================================================

recommended_target = recommend_target(df)

target_column = st.selectbox(
    "Select Target Column:",
    df.columns.tolist(),
    index=df.columns.tolist().index(recommended_target),
    key="target_column_main"
)

# ========================================================
# SELECT MACHINE LEARNING PROBLEM TYPE
# ========================================================

st.subheader("Select Problem Type")

problem_type = st.selectbox(
    "Choose your machine learning task:",
    [
        "Classification",
        "Regression"
    ],
    key="problem_type"
)

# ========================================================
# STEP 6: DATA PREPROCESSING
# ========================================================

st.header("Data Preprocessing")

try:

    # ====================================================
    # 1. MISSING VALUE HANDLING
    # ====================================================

    st.subheader("1. Missing Value Handling")

    missing_value_method = st.selectbox(
        "Select how to handle missing values:",
        [
            "Impute Missing Values",
            "Drop Rows with Missing Values",
            "Fill Missing Values with 0"
        ],
        key="missing_value_method"
    )

    # ====================================================
    # 2. IMPUTATION METHOD
    # ====================================================

    selected_imputer = None

    if missing_value_method == "Impute Missing Values":

        st.subheader("2. Imputation Method")

        selected_imputer = st.selectbox(
            "Select Imputation Method:",
            [
                "Mean Imputer",
                "Median Imputer",
                "Most Frequent Imputer",
                "KNN Imputer",
                "Iterative Imputer"
            ],
            key="selected_imputer"
        )

    else:
        selected_imputer = "Not Used"

    # ====================================================
    # 3. TRAIN-TEST SPLIT
    # ====================================================

    st.subheader("3. Train-Test Split")

    test_size_percentage = st.slider(
        "Select Training / Testing Split:",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        format="%d%%",
        key="train_test_split_slider"
    )

    train_percentage = 100 - test_size_percentage

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Training Data", f"{train_percentage}%")

    with col2:
        st.metric("Testing Data", f"{test_size_percentage}%")

    # Create raw train-test split
    # Assumes df and target_column are defined earlier.

    # Ensure a valid target column is selected
    if target_column is None or target_column not in df.columns:
        target_column = recommend_target(df)

    # Separate features and target
    X = df.drop(columns=[target_column]).copy()
    y = df[target_column].copy()

    # Remove rows with missing target values
    valid_target = y.notna()
    X = X.loc[valid_target]
    y = y.loc[valid_target]

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = (
        train_test_split(
            X,
            y,
            test_size=test_size_percentage / 100,
            random_state=42
        )
    )

    # ====================================================
    # 4. FEATURE SCALING
    # ====================================================

    st.subheader("4. Feature Scaling")

    selected_scaler = st.selectbox(
        "Select Feature Scaling Method:",
        [
            "Standard Scaler",
            "Min-Max Scaler",
            "Robust Scaler"
        ],
        key="selected_scaler"
    )

    # ====================================================
    # 5. APPLY PREPROCESSING
    # ====================================================

    (
        X_train,
        X_test,
        y_train,
        y_test,
        imputer,
        scaler,
        feature_encoders,
        target_encoder,
        numerical_columns
    ) = fit_preprocessor(
        X_train_raw,
        X_test_raw,
        y_train_raw,
        y_test_raw,
        problem_type,
        missing_value_method,
        selected_imputer,
        selected_scaler
    )

    # ====================================================
    # 6. PREPROCESSING SUMMARY
    # ====================================================

    st.success("Preprocessing completed successfully.")

    st.write(
        "Categorical features:",
        list(feature_encoders.keys())
    )

    st.write("Numerical features:", numerical_columns)

    st.write(
        "Missing value handling:",
        f"**{missing_value_method}**"
    )

    st.write(
        "Imputation method:",
        f"**{selected_imputer}**"
    )

    st.write(
        "Feature scaling:",
        f"**{selected_scaler}**"
    )

    # ====================================================
    # 7. DOWNLOAD PREPROCESSED DATA
    # ====================================================

    st.subheader("Download Pre-Processed Data")

    st.write(
        "Choose whether you want to download encoded "
        "machine-learning data or decoded data."
    )

    download_format = st.radio(
        "Select Data Format:",
        [
            "Encoded Data",
            "Decoded Data"
        ],
        key="download_format"
    )

    # ====================================================
    # 8. ENCODED DATA
    # ====================================================

    if download_format == "Encoded Data":

        st.info(
            "Encoded data contains transformed features "
            "used by machine-learning models."
        )

        download_train = X_train.copy()
        download_test = X_test.copy()

        download_train["Target"] = np.asarray(y_train)
        download_test["Target"] = np.asarray(y_test)

        preprocessed_buffer = io.BytesIO()

        with pd.ExcelWriter(
            preprocessed_buffer,
            engine="openpyxl"
        ) as writer:

            download_train.to_excel(
                writer,
                sheet_name="Encoded_Train",
                index=False
            )

            download_test.to_excel(
                writer,
                sheet_name="Encoded_Test",
                index=False
            )

        st.download_button(
            label="Download Encoded Data",
            data=preprocessed_buffer.getvalue(),
            file_name="encoded_data.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            key="download_encoded_data"
        )

    # ====================================================
    # 9. DECODED DATA
    # ====================================================

    else:

        st.info(
            "Decoded data attempts to restore categorical "
            "labels and reverse numerical scaling."
        )

        decoded_train = X_train.copy()
        decoded_test = X_test.copy()

        # Reverse scaling only when the scaler was fitted
        # to exactly these columns.
        if scaler is not None and numerical_columns:

            scaled_columns = [
                col for col in numerical_columns
                if col in decoded_train.columns
                and col in decoded_test.columns
            ]

            try:
                if scaled_columns:
                    decoded_train.loc[:, scaled_columns] = (
                        scaler.inverse_transform(
                            decoded_train[scaled_columns]
                        )
                    )

                    decoded_test.loc[:, scaled_columns] = (
                        scaler.inverse_transform(
                            decoded_test[scaled_columns]
                        )
                    )

            except Exception as error:
                st.warning(
                    f"Could not reverse scaling: {error}"
                )

        # Reverse categorical encoding
        for column, encoder in feature_encoders.items():

            if column in decoded_train.columns:
                try:
                    decoded_train[column] = encoder.inverse_transform(
                        decoded_train[column].round().astype(int)
                    )
                except Exception:
                    st.warning(
                        f"Could not decode training column: {column}"
                    )

            if column in decoded_test.columns:
                try:
                    decoded_test[column] = encoder.inverse_transform(
                        decoded_test[column].round().astype(int)
                    )
                except Exception:
                    st.warning(
                        f"Could not decode testing column: {column}"
                    )

        # Decode target
        if target_encoder is not None:
            try:
                decoded_train["Target"] = (
                    target_encoder.inverse_transform(
                        np.asarray(y_train).astype(int)
                    )
                )

                decoded_test["Target"] = (
                    target_encoder.inverse_transform(
                        np.asarray(y_test).astype(int)
                    )
                )

            except Exception:
                decoded_train["Target"] = np.asarray(y_train)
                decoded_test["Target"] = np.asarray(y_test)

        else:
            decoded_train["Target"] = np.asarray(y_train)
            decoded_test["Target"] = np.asarray(y_test)

        # Create Excel download
        decoded_buffer = io.BytesIO()

        with pd.ExcelWriter(
            decoded_buffer,
            engine="openpyxl"
        ) as writer:

            decoded_train.to_excel(
                writer,
                sheet_name="Decoded_Train",
                index=False
            )

            decoded_test.to_excel(
                writer,
                sheet_name="Decoded_Test",
                index=False
            )

        st.download_button(
            label="Download Decoded Data",
            data=decoded_buffer.getvalue(),
            file_name="decoded_data.xlsx",
            mime=(
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            key="download_decoded_data"
        )

except Exception as error:

    st.error(f"Preprocessing Error: {error}")



# ========================================================
# STEP 7
# ========================================================

st.header(
    "Select Algorithm"
)

models = get_models(
    problem_type
)

selected_algorithm = st.selectbox(
    "Select Algorithm:",
    list(models.keys())
)

st.info(
    f"Selected algorithm: "
    f"**{selected_algorithm}**"
)

st.write(
    "All available algorithms will be trained "
    "and compared."
)


# ========================================================
# STEP 8
# ========================================================

train_button = st.button(
    "Train Models",
    type="primary"
)

if train_button:

    st.header(
        "Model Training"
    )

    all_results = {}

    trained_models = {}

    progress_bar = st.progress(
        0
    )

    models_list = list(
        models.items()
    )

    for index, (
        algorithm,
        model
    ) in enumerate(
        models_list
    ):

        try:

            (
                trained_model,
                predictions,
                metrics,
                score
            ) = train_and_evaluate(
                model,
                X_train,
                X_test,
                y_train,
                y_test,
                problem_type
            )

            trained_models[
                algorithm
            ] = trained_model

            all_results[
                algorithm
            ] = {

                "metrics":
                    metrics,

                "score":
                    score,

                "predictions":
                    predictions
            }

            st.write(
                f"{algorithm} trained."
            )

        except Exception as error:

            st.warning(
                f"{algorithm} failed: "
                f"{error}"
            )

        progress_bar.progress(
            (index + 1)
            / len(models_list)
        )


    # ====================================================
    # STEP 9
    # ====================================================

    if all_results:

        st.header(
            "Model Evaluation"
        )

        results_list = []

        for (
            algorithm,
            result
        ) in all_results.items():

            row = {
                "Model": algorithm
            }

            row.update(
                result["metrics"]
            )

            results_list.append(
                row
            )

        results_df = pd.DataFrame(
            results_list
        )

        st.dataframe(
            results_df,
            use_container_width=True
        )


        # =================================================
        # STEP 10
        # =================================================

        best_algorithm = max(
            all_results,
            key=lambda x:
            all_results[x]["score"]
        )

        best_model = trained_models[
            best_algorithm
        ]

        best_metrics = all_results[
            best_algorithm
        ]["metrics"]

        st.header(
            "Best Model"
        )

        st.success(
            f"Best Model: "
            f"**{best_algorithm}**"
        )

        st.dataframe(
            pd.DataFrame(
                best_metrics.items(),
                columns=[
                    "Metric",
                    "Score"
                ]
            ),
            use_container_width=True
        )


        # =================================================
        # CONFUSION MATRIX
        # =================================================

        if problem_type == "Classification":

            st.subheader(
                "Confusion Matrix"
            )

            predictions = all_results[
                best_algorithm
            ]["predictions"]

            cm = confusion_matrix(
                y_test,
                predictions
            )

            figure, axis = plt.subplots()

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm
            )

            display.plot(
                ax=axis
            )

            st.pyplot(
                figure
            )

            plt.close(
                figure
            )


        # =================================================
        # SAVE MODEL
        # =================================================

        st.session_state[
            "best_model"
        ] = best_model

        st.session_state[
            "best_algorithm"
        ] = best_algorithm

        st.session_state[
        "feature_columns"
        ] = X_train.columns.tolist()

        st.session_state[
            "feature_encoders"
        ] = feature_encoders

        st.session_state[
            "target_encoder"
        ] = target_encoder

        st.session_state[
            "scaler"
        ] = scaler

        st.session_state[
            "imputer"
        ] = imputer

        # Do not assign to st.session_state["problem_type"] here.
        # The widget with key="problem_type" already manages this value.

        st.session_state[
            "numerical_columns"
        ] = numerical_columns

        st.session_state[
            "missing_value_strategy"
        ] = missing_value_method

        st.session_state[
            "imputation_method"
        ] = selected_imputer

        st.session_state[
            "scaling_method"
        ] = selected_scaler

        st.session_state["target_column"]

        st.session_state[
            "original_X"
        ] = X.copy()

        st.session_state[
            "model_trained"
        ] = True

        st.success(
            "Model and preprocessing objects saved."
        )


# ============================================================
# STEP 11: DOWNLOAD MODEL
# ============================================================

if (
    st.session_state.get(
        "best_model"
    ) is not None
):

    st.header(
        "Download Best Model"
    )

    download_model = st.radio(
        "Do you want to download the best model?",
        [
            "No",
            "Yes"
        ],
        horizontal=True,
        key="download_model"
    )

    if download_model == "Yes":

        model_package = (
            create_model_package()
        )

        pickle_model = pickle.dumps(
            model_package
        )

        st.success(
            f"Best model: "
            f"{st.session_state['best_algorithm']}"
        )

        st.download_button(
            label="Download Best Model (.pkl)",
            data=pickle_model,
            file_name=(
                "best_machine_learning_model.pkl"
            ),
            mime="application/octet-stream"
        )


# ============================================================
# STEP 12: PREDICTIONS
# ============================================================

if (
    st.session_state.get(
        "best_model"
    ) is not None
):

    st.header(
        "Make Predictions"
    )

    make_prediction = st.radio(
        "Do you want to make predictions?",
        [
            "No",
            "Yes"
        ],
        horizontal=True,
        key="make_prediction"
    )

    if make_prediction == "Yes":

        best_model = (
            st.session_state[
                "best_model"
            ]
        )

        feature_columns = (
            st.session_state[
                "feature_columns"
            ]
        )

        feature_encoders = (
            st.session_state[
                "feature_encoders"
            ]
        )

        target_encoder = (
            st.session_state[
                "target_encoder"
            ]
        )

        scaler = (
            st.session_state[
                "scaler"
            ]
        )

        imputer = (
            st.session_state[
                "imputer"
            ]
        )

        numerical_columns = (
            st.session_state[
                "numerical_columns"
            ]
        )

        problem_type = (
            st.session_state[
                "problem_type"
            ]
        )

        original_X = (
            st.session_state[
                "original_X"
            ]
        )


        # ====================================================
        # PREDICTION METHOD
        # ====================================================

        prediction_method = st.radio(
            "Choose Prediction Input Method:",
            [
                "Manual Input",
                "Upload Prediction File"
            ],
            horizontal=True
        )


        # ====================================================
        # MANUAL INPUT
        # ====================================================

        if prediction_method == "Manual Input":

            st.subheader(
                "Enter Input Values"
            )

            input_data = {}

            for column in feature_columns:

                original_series = (
                    original_X[column]
                )

                if pd.api.types.is_numeric_dtype(
                    original_series
                ):

                    min_value = float(
                        original_series.min()
                    )

                    max_value = float(
                        original_series.max()
                    )

                    default_value = float(
                        original_series.median()
                    )

                    if min_value == max_value:

                        max_value = (
                            min_value + 1
                        )

                    input_data[
                        column
                    ] = st.number_input(
                        f"Enter {column}:",
                        min_value=min_value,
                        max_value=max_value,
                        value=default_value,
                        key=f"manual_{column}"
                    )

                else:

                    categories = (
                        original_series
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    input_data[
                        column
                    ] = st.selectbox(
                        f"Select {column}:",
                        categories,
                        key=f"manual_{column}"
                    )


            predict_button = st.button(
                "Predict",
                type="primary"
            )


            if predict_button:

                try:

                    prediction_df = pd.DataFrame(
                        [input_data]
                    )


                    # =========================================
                    # ENCODE CATEGORICAL FEATURES
                    # =========================================

                    for (
                        column,
                        encoder
                    ) in feature_encoders.items():

                        if (
                            column
                            in prediction_df
                        ):

                            value = (
                                prediction_df[
                                    column
                                ]
                                .fillna(
                                    "Missing"
                                )
                                .astype(str)
                            )

                            known_classes = set(
                                encoder.classes_
                            )

                            value = value.apply(
                                lambda x:
                                x
                                if x in known_classes
                                else "__UNKNOWN__"
                            )

                            prediction_df[
                                column
                            ] = (
                                encoder.transform(
                                    value
                                )
                            )


                    # =========================================
                    # IMPUTATION
                    # =========================================

                    if imputer is not None:

                        prediction_df[
                            numerical_columns
                        ] = imputer.transform(
                            prediction_df[
                                numerical_columns
                            ]
                        )


                    # =========================================
                    # COLUMN ORDER
                    # =========================================

                    prediction_df = (
                        prediction_df[
                            feature_columns
                        ]
                    )


                    # =========================================
                    # SCALE
                    # =========================================

                    prediction_scaled = (
                        scaler.transform(
                            prediction_df
                        )
                    )


                    # =========================================
                    # PREDICT
                    # =========================================

                    prediction = (
                        best_model.predict(
                            prediction_scaled
                        )
                    )


                    # =========================================
                    # DECODE TARGET
                    # =========================================

                    if (
                        problem_type
                        == "Classification"
                        and target_encoder
                        is not None
                    ):

                        prediction_result = (
                            target_encoder
                            .inverse_transform(
                                prediction.astype(
                                    int
                                )
                            )[0]
                        )

                    else:

                        prediction_result = (
                            prediction[0]
                        )


                    st.success(
                        "Prediction completed!"
                    )

                    st.metric(
                        "Predicted Value",
                        str(
                            prediction_result
                        )
                    )


                except Exception as error:

                    st.error(
                        f"Prediction Error: {error}"
                    )


        # ====================================================
        # UPLOAD PREDICTION FILE
        # ====================================================

        else:

            prediction_file = st.file_uploader(
                "Upload prediction file:",
                type=[
                    "csv",
                    "xlsx",
                    "xls",
                    "tsv",
                    "json"
                ],
                key="prediction_file"
            )

            if prediction_file is not None:

                try:

                    prediction_df = (
                        load_uploaded_data(
                            prediction_file
                        )
                    )

                    missing_columns = [
                        column
                        for column in feature_columns
                        if column
                        not in prediction_df.columns
                    ]

                    if missing_columns:

                        st.error(
                            "The prediction file is missing "
                            "the following feature columns:"
                        )

                        st.write(
                            missing_columns
                        )

                    else:

                        original_prediction_df = (
                            prediction_df.copy()
                        )

                        prediction_df = (
                            prediction_df[
                                feature_columns
                            ].copy()
                        )


                        # =====================================
                        # CATEGORICAL ENCODING
                        # =====================================

                        for (
                            column,
                            encoder
                        ) in feature_encoders.items():

                            if (
                                column
                                in prediction_df.columns
                            ):

                                prediction_df[
                                    column
                                ] = (
                                    prediction_df[
                                        column
                                    ]
                                    .fillna(
                                        "Missing"
                                    )
                                    .astype(str)
                                )

                                known_classes = set(
                                    encoder.classes_
                                )

                                prediction_df[
                                    column
                                ] = (
                                    prediction_df[
                                        column
                                    ].apply(
                                        lambda x:
                                        x
                                        if x
                                        in known_classes
                                        else "__UNKNOWN__"
                                    )
                                )

                                prediction_df[
                                    column
                                ] = (
                                    encoder.transform(
                                        prediction_df[
                                            column
                                        ]
                                    )
                                )


                        # =====================================
                        # IMPUTATION
                        # =====================================

                        if imputer is not None:

                            prediction_df[
                                numerical_columns
                            ] = imputer.transform(
                                prediction_df[
                                    numerical_columns
                                ]
                            )


                        # =====================================
                        # COLUMN ORDER
                        # =====================================

                        prediction_df = (
                            prediction_df[
                                feature_columns
                            ]
                        )


                        # =====================================
                        # SCALE
                        # =====================================

                        prediction_scaled = (
                            scaler.transform(
                                prediction_df
                            )
                        )


                        # =====================================
                        # PREDICT
                        # =====================================

                        predictions = (
                            best_model.predict(
                                prediction_scaled
                            )
                        )


                        # =====================================
                        # DECODE TARGET
                        # =====================================

                        if (
                            problem_type
                            == "Classification"
                            and target_encoder
                            is not None
                        ):

                            predictions = (
                                target_encoder
                                .inverse_transform(
                                    predictions.astype(
                                        int
                                    )
                                )
                            )


                        # =====================================
                        # RESULTS
                        # =====================================

                        prediction_results = (
                            original_prediction_df.copy()
                        )

                        prediction_results[
                            "Prediction"
                        ] = predictions

                        st.success(
                            "Predictions completed!"
                        )

                        st.dataframe(
                            prediction_results,
                            use_container_width=True
                        )


                        # =====================================
                        # DOWNLOAD PREDICTIONS
                        # =====================================

                        prediction_csv = (
                            prediction_results
                            .to_csv(
                                index=False
                            )
                            .encode(
                                "utf-8"
                            )
                        )

                        st.download_button(
                            label="Download Predictions",
                            data=prediction_csv,
                            file_name=(
                                "predictions.csv"
                            ),
                            mime="text/csv"
                        )

                except Exception as error:

                    st.error(
                        f"Prediction Error: {error}"
                    )

# ============================================================
# NO MODEL MESSAGE
# ============================================================

else:

    st.info(
        "Select your dataset, remove unwanted columns "
        "if necessary, select your target and features, "
        "then train the models."
    )
