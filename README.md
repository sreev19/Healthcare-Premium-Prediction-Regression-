# 🏥 Healthcare Premium Prediction Using Machine Learning

## 📌 Project Overview

Healthcare Premium Prediction is a machine learning-based application designed to estimate health insurance premiums based on an individual's demographic information, financial background, lifestyle habits, medical history, and insurance plan.

The application uses pretrained regression models, feature engineering, categorical encoding, risk score normalization, and feature scaling to generate insurance cost predictions.

An interactive Streamlit interface allows users to enter their details and receive estimated insurance premiums without requiring technical knowledge.

The project demonstrates the practical integration of machine learning models into a user-facing web application.

## 🎯 Problem Statement

Health insurance premiums vary depending on multiple factors, including age, medical conditions, lifestyle choices, income, and insurance coverage.

Manually estimating insurance costs while considering these variables can be complex.

This project addresses the problem by using machine learning regression models to estimate insurance premiums based on structured user inputs.

## 🎯 Project Objectives

- Estimate health insurance premiums using regression models.
- Transform raw user inputs into machine learning-compatible features.
- Calculate normalized medical risk scores.
- Implement age-based model selection.
- Integrate pretrained machine learning models into a web application.
- Provide an interactive and user-friendly prediction interface.
- Demonstrate an end-to-end machine learning inference workflow.

## 🚀 Key Features

- Interactive Streamlit web application.
- Insurance premium estimation using pretrained regression models.
- Twelve user input parameters.
- Age-specific machine learning model selection.
- Medical history-based risk score calculation.
- Manual one-hot encoding of categorical variables.
- Ordinal encoding of insurance plans.
- Automated feature scaling.
- Model and scaler loading using Joblib.
- On-demand predictions without retraining the models.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data transformation and preprocessing |
| NumPy | Numerical computing dependency |
| Scikit-learn | Machine learning and feature scaling |
| XGBoost | Regression model dependency |
| Streamlit | Interactive web application |
| Joblib | Loading serialized models and scalers |

## 📂 Project Structure

```text
Healthcare-Premium-Prediction/
│
├── artifacts/
│   ├── model_young.joblib
│   ├── model_rest.joblib
│   ├── scaler_young.joblib
│   └── scaler_rest.joblib
│
├── main.py
├── prediction_helper.py
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

### File Description

| File | Description |
|---|---|
| main.py | Streamlit user interface and input collection |
| prediction_helper.py | Feature engineering, preprocessing, scaling, and prediction logic |
| model_young.joblib | Pretrained model for individuals aged 25 or below |
| model_rest.joblib | Pretrained model for individuals above 25 |
| scaler_young.joblib | Feature scaler for the younger age group |
| scaler_rest.joblib | Feature scaler for the remaining age group |
| requirements.txt | Required Python libraries and versions |
| LICENSE | Project licensing information |

## 📊 Input Features

The application collects the following twelve input parameters:

| Feature | Description |
|---|---|
| Age | Age of the individual, between 18 and 100 |
| Number of Dependants | Number of dependants, between 0 and 20 |
| Income | Annual income in lakhs |
| Genetic Risk | Genetic risk score between 0 and 5 |
| Gender | Male or Female |
| Marital Status | Married or Unmarried |
| BMI Category | Normal, Underweight, Overweight, or Obesity |
| Smoking Status | Non-smoker, Occasional, or Regular |
| Employment Status | Salaried, Self-Employed, or Freelancer |
| Region | Northwest, Northeast, Southeast, or Southwest |
| Medical History | Existing medical conditions |
| Insurance Plan | Bronze, Silver, or Gold |

**Target Variable:** Predicted Health Insurance Cost

Since the target variable represents a numerical value, this project is formulated as a supervised machine learning regression problem.

## 🏗️ System Architecture

```text
             USER INPUT
                 │
                 ▼
       STREAMLIT INTERFACE
                 │
                 ▼
        DATA PREPROCESSING
                 │
       ┌─────────┴─────────┐
       │                   │
       ▼                   ▼
Categorical Encoding   Medical Risk
                       Calculation
       │                   │
       └─────────┬─────────┘
                 │
                 ▼
         AGE-BASED ROUTING
                 │
        ┌────────┴────────┐
        ▼                 ▼
    Age <= 25          Age > 25
        │                 │
        ▼                 ▼
   Young Scaler       Rest Scaler
        │                 │
        ▼                 ▼
   Young Model        Rest Model
        │                 │
        └────────┬────────┘
                 ▼
       PREDICTED PREMIUM
                 │
                 ▼
        STREAMLIT OUTPUT
```

## 🧠 Machine Learning Workflow

### 1. User Input Collection

The Streamlit interface collects demographic, financial, lifestyle, and medical information through numerical input fields and dropdown menus.

The collected values are organized into a Python dictionary and passed to the prediction helper module.

### 2. Data Preprocessing

The raw input data is converted into a Pandas DataFrame containing 18 expected model features.

This ensures that the input structure matches the feature format expected by the pretrained machine learning models.

### 3. Categorical Encoding

Categorical variables are converted into numerical representations using manual one-hot encoding.

The encoded variables include:

- Gender
- Region
- Marital status
- BMI category
- Smoking status
- Employment status

Reference categories are represented by zero-valued indicator columns.

### 4. Ordinal Encoding

Insurance plans are converted into numerical values based on their coverage tiers.

| Insurance Plan | Encoded Value |
|---|---:|
| Bronze | 1 |
| Silver | 2 |
| Gold | 3 |

This allows the regression models to process insurance plan information numerically.

### 5. Medical Risk Score Calculation

The application assigns predefined risk scores to different medical conditions.

| Medical Condition | Risk Score |
|---|---:|
| No Disease | 0 |
| Diabetes | 6 |
| High Blood Pressure | 6 |
| Thyroid | 5 |
| Heart Disease | 8 |

When an individual has multiple medical conditions, their corresponding risk scores are added together.

For example:

```text
Diabetes Risk Score = 6
Heart Disease Risk Score = 8

Total Risk Score = 6 + 8 = 14
```

These are predefined application-specific weights rather than clinically validated medical risk scores.

### 6. Risk Score Normalization

The calculated medical risk score is normalized using min-max normalization.

```text
Normalized Risk Score =
(Total Risk Score - Minimum Score)
/
(Maximum Score - Minimum Score)
```

The implementation uses a minimum score of 0 and a maximum score of 14.

For an individual with diabetes:

```text
Normalized Risk Score = 6 / 14

Normalized Risk Score = 0.4286
```

The normalized score is included as an input feature for premium prediction.

### 7. Age-Based Model Selection

Instead of using a single regression model for all individuals, the application uses two pretrained models based on age.

| Age Group | Model | Scaler |
|---|---|---|
| Age 25 or below | model_young.joblib | scaler_young.joblib |
| Age above 25 | model_rest.joblib | scaler_rest.joblib |

This architecture allows separate models to handle different age segments.

The application automatically selects the appropriate model and scaler based on the user's age.

### 8. Feature Scaling

The selected pretrained scaler transforms the required input features into the numerical scale expected by the corresponding model.

The application retrieves the required scaling columns directly from the serialized scaler artifact.

This helps maintain consistency between model training and inference.

### 9. Premium Prediction

The processed DataFrame is passed to the selected regression model using its prediction method.

The resulting prediction is converted into an integer and displayed through the Streamlit interface.

## ⚙️ Installation and Setup

### Prerequisites

Ensure the following software is installed:

- Python 3.10 (recommended for compatibility with the pinned dependencies)
- pip
- Git
- VS Code or any Python IDE (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Healthcare-Premium-Prediction.git
```

Replace `YOUR_USERNAME` with your GitHub username.

Navigate to the project directory:

```bash
cd Healthcare-Premium-Prediction
```

### Step 2: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment.

**Windows — Command Prompt:**

```bash
venv\Scripts\activate
```

**Windows — PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**Linux or macOS:**

```bash
source venv/bin/activate
```

### Step 3: Install Required Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The project uses the following dependency versions:

```text
joblib==1.3.2
pandas==2.0.2
streamlit==1.22.0
numpy==1.25.0
scikit-learn==1.3.0
xgboost==2.0.3
```

Using the specified versions is recommended because serialized machine learning models may have compatibility issues with different library versions.

### Step 4: Verify Model Artifacts

Ensure that the `artifacts` directory contains all four required files:

```text
artifacts/model_young.joblib
artifacts/model_rest.joblib
artifacts/scaler_young.joblib
artifacts/scaler_rest.joblib
```

These files are required for preprocessing and generating predictions.

Model retraining is not required to run the application.

### Step 5: Run the Streamlit Application

Execute the following command from the project root directory:

```bash
streamlit run main.py
```

Alternatively:

```bash
python -m streamlit run main.py
```

### Step 6: Access the Application

The application should automatically open in your default browser.

If it does not, navigate to:

```text
http://localhost:8501
```

### Step 7: Generate a Prediction

1. Enter the required personal and demographic details.
2. Select the appropriate medical history.
3. Choose an insurance plan.
4. Click the Predict button.
5. View the estimated health insurance premium.

To stop the application, press `Ctrl + C` in the terminal.

## 🖥️ Example Prediction Scenario

| Input Feature | Example Value |
|---|---|
| Age | 30 |
| Number of Dependants | 2 |
| Income in Lakhs | 12 |
| Genetic Risk | 2 |
| Gender | Female |
| Marital Status | Married |
| BMI Category | Normal |
| Smoking Status | No Smoking |
| Employment Status | Salaried |
| Region | Northwest |
| Medical History | Diabetes |
| Insurance Plan | Gold |

Based on these inputs, the application:

1. Converts categorical variables into numerical features.
2. Calculates the normalized medical risk score.
3. Selects the model for individuals above 25.
4. Applies the corresponding feature scaler.
5. Generates and displays the estimated insurance cost.

The actual predicted amount depends on the pretrained model.

## 🔧 Troubleshooting

### ModuleNotFoundError

Ensure that the virtual environment is activated and all dependencies are installed.

```bash
pip install -r requirements.txt
```

### FileNotFoundError

Verify that all model and scaler artifacts are available in the `artifacts` directory.

Run the application from the project root because the implementation uses relative file paths.

### Model Compatibility Errors

Ensure that the installed Scikit-learn, XGBoost, NumPy, and Joblib versions match the versions specified in `requirements.txt`.

### Port Already in Use

Launch the application using a different port:

```bash
streamlit run main.py --server.port 8502
```

## 💡 Technical Concepts Demonstrated

- Supervised machine learning
- Regression-based prediction
- Feature engineering
- One-hot encoding
- Ordinal encoding
- Feature scaling
- Min-max normalization
- Medical risk score calculation
- Age-based model segmentation
- Model serialization and deserialization
- Machine learning inference
- Interactive web application development
- Modular Python programming
- ML model integration with Streamlit
- Python dependency management

## 📈 Project Outcome

The project demonstrates how pretrained machine learning models can be integrated into an interactive application to solve a regression-based prediction problem.

It combines feature engineering, preprocessing, model selection, and prediction into a unified inference workflow.

Users can generate estimated insurance premiums through a simple web interface without directly interacting with machine learning code.

## ⚠️ Current Limitations

- The repository contains pretrained models but does not include the original training dataset.
- Model training and evaluation notebooks are not included.
- Model performance metrics such as R², MAE, RMSE, and MAPE are not documented.
- Medical risk weights are manually predefined and are not clinically validated.
- The application does not provide prediction confidence intervals.
- The application does not include user authentication or prediction history.
- Predictions are estimates and should not be treated as official insurance quotations.

## 🔮 Future Enhancements

- Include the original dataset and model training notebooks.
- Perform exploratory data analysis and feature importance analysis.
- Compare multiple regression algorithms.
- Implement hyperparameter tuning.
- Document model evaluation metrics.
- Add explainable AI using SHAP.
- Introduce prediction confidence intervals.
- Improve input validation.
- Evaluate model fairness across demographic groups.
- Develop REST APIs using FastAPI.
- Add automated testing.
- Containerize the application using Docker.
- Deploy the application to a cloud platform.
- Implement model monitoring and versioning.

## 📚 Acknowledgements

This project is based on the Codebasics Machine Learning course and its healthcare premium prediction project.

Original project:

https://github.com/codebasics/ml-project-premium-prediction

Course platform:

https://codebasics.io/

Credit goes to Codebasics for the original project implementation and learning resources.

## 📄 License

Refer to the LICENSE file included in the repository for licensing terms.

## Disclaimer

This application is intended for educational and machine learning demonstration purposes only. It is not a clinically validated risk assessment system or an official insurance pricing tool.

---

**Project Domain:** Healthcare and Insurance Analytics

**Project Type:** Machine Learning – Regression

**Application Framework:** Streamlit

**Programming Language:** Python
