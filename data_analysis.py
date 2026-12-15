
import pandas as pd

# Load the placement dataset
df = pd.read_csv("dataset/placement_data.csv")

# Display first 5 records
print("\n--- FIRST 5 RECORDS ---")
print(df.head())

# Display dataset shape
print("\n--- DATASET SHAPE ---")
print(df.shape)

# Display column names
print("\n--- COLUMN NAMES ---")
print(df.columns.tolist())

# Display data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

# Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe(include="all"))


# Step 2: Dataset Inspection

print("\n--- Dataset Shape ---")
print(df.shape)

print("\n--- Column Names ---")
print(df.columns.tolist())

print("\n--- Dataset Information ---")
df.info()

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Duplicate Records ---")
print("Total duplicates:", df.duplicated().sum())

print("\n--- First 5 Records ---")
print(df.head())


# Step 3: Missing Value Analysis

print("\n--- Missing Values Analysis ---")

missing_values = df.isnull().sum()

print(missing_values[missing_values > 0])

# Check placement status distribution
print("\n--- Placement Status Distribution ---")

print(df['status'].value_counts())

# Check whether salary is missing for students
# based on their placement status

print("\n--- Salary Missing by Placement Status ---")

print(pd.crosstab(
    df['status'],
    df['salary'].isnull(),
    margins=True
))

# Salary statistics for placed students

print("\n--- Salary Statistics ---")

print(df.loc[df['status'] == 'Placed', 'salary'].describe())

# ==========================================
# STEP 5: DATA PREPROCESSING
# ==========================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

print("\n========== DATA PREPROCESSING ==========")

# 1. Remove unnecessary columns

df_clean = df.drop(columns=['sl_no', 'salary'])

print("\nUnnecessary columns removed successfully!")

# 2. Convert target variable into numerical values

df_clean['status'] = df_clean['status'].map({
    'Placed': 1,
    'Not Placed': 0
})

print("\nTarget variable converted:")
print(df_clean['status'].value_counts())

# 3. Separate input features and target variable

X = df_clean.drop(columns=['status'])
y = df_clean['status']

print("\nInput Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)

# 4. Identify numerical and categorical columns

numerical_columns = X.select_dtypes(
    include=['int64', 'float64']
).columns.tolist()

categorical_columns = X.select_dtypes(
    include=['object', 'str']
).columns.tolist()

print("\nNumerical Columns:")
print(numerical_columns)

print("\nCategorical Columns:")
print(categorical_columns)

# 5. Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# 6. Encode categorical columns and scale numerical columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_columns),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_columns)
    ]
)

# Fit preprocessing only on training data

X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data

X_test_processed = preprocessor.transform(X_test)

print("\nProcessed Training Data Shape:",
      X_train_processed.shape)

print("Processed Testing Data Shape:",
      X_test_processed.shape)

print("\nDATA PREPROCESSING COMPLETED SUCCESSFULLY!")

# ==========================================
# STEP 6: MACHINE LEARNING MODEL BUILDING
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\n========== MACHINE LEARNING MODEL BUILDING ==========")

# 1. Create machine learning models

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

# 2. Train and evaluate each model

results = []

for name, model in models.items():

    print(f"\n========== {name} ==========")

    # Train model
    model.fit(X_train_processed, y_train)

    # Predict test data
    y_pred = model.predict(X_test_processed)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Not Placed", "Placed"],
        zero_division=0
    ))

    # Confusion matrix
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    results.append({
        "Model": name,
        "Accuracy": round(accuracy * 100, 2)
    })


# 3. Compare all models

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")

print(results_df.to_string(index=False))

# 4. Find the best performing model

best_model_name = results_df.iloc[0]["Model"]

print("\nBest Performing Model:", best_model_name)

print("\nMACHINE LEARNING MODEL TRAINING COMPLETED!")

# ==========================================
# STEP 7: MODEL EVALUATION VISUALIZATION
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns

# 1. Model Accuracy Comparison Graph

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x='Model',
    y='Accuracy'
)

plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)

plt.xticks(rotation=15)

plt.tight_layout()
plt.show()

# 2. Confusion Matrix of Best Model

best_model = models[best_model_name]

y_pred_best = best_model.predict(X_test_processed)

cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Not Placed', 'Placed'],
    yticklabels=['Not Placed', 'Placed']
)

plt.title("Confusion Matrix - Best Model")
plt.xlabel("Predicted Status")
plt.ylabel("Actual Status")
plt.tight_layout()
plt.show()
print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY!")

# ==========================================
# STEP 8: SAVE THE BEST MODEL AND PREPROCESSOR
# ==========================================

import joblib

# Save the best trained model
best_model = models[best_model_name]

joblib.dump(best_model, 'best_model.pkl')

# Save the preprocessing tool
joblib.dump(preprocessor, 'preprocessor.pkl')

print("\nBEST MODEL AND PREPROCESSOR SAVED SUCCESSFULLY!")
print("Best Model:", best_model_name)
python -c "import joblib; p=joblib.load('preprocessor.pkl'); print(type(p)); print(p)" 