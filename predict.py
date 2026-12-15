
import pandas as pd
import joblib

# Load saved model and preprocessor
model = joblib.load('best_model.pkl')
preprocessor = joblib.load('preprocessor.pkl')


# Function to validate and standardize categorical inputs
def get_choice(prompt, choices):
    while True:
        value = input(prompt).strip()

        for choice in choices:
            if value.casefold() == choice.casefold():
                return choice

        print("Invalid choice. Please choose from:", ", ".join(choices))


# Function to get valid percentage values
def get_percentage(prompt):
    while True:
        try:
            value = float(input(prompt))

            if 0 <= value <= 100:
                return value

            print("Please enter a percentage between 0 and 100.")

        except ValueError:
            print("Please enter a valid number.")


print("\n===================================")
print(" STUDENT PLACEMENT PREDICTION SYSTEM")
print("===================================")

# Collect student information
gender = get_choice("Enter Gender (M/F): ", ["M", "F"])

ssc_p = get_percentage("Enter SSC Percentage: ")
ssc_b = get_choice("Enter SSC Board (Central/Others): ",
                   ["Central", "Others"])

hsc_p = get_percentage("Enter HSC Percentage: ")
hsc_b = get_choice("Enter HSC Board (Central/Others): ",
                   ["Central", "Others"])

hsc_s = get_choice("Enter HSC Stream (Science/Commerce/Arts): ",
                   ["Science", "Commerce", "Arts"])

degree_p = get_percentage("Enter Degree Percentage: ")
degree_t = get_choice(
    "Enter Degree Type (Sci&Tech/Comm&Mgmt/Others): ",
    ["Sci&Tech", "Comm&Mgmt", "Others"]
)

workex = get_choice("Work Experience (Yes/No): ", ["Yes", "No"])

etest_p = get_percentage("Enter Employability Test Percentage: ")

specialisation = get_choice(
    "Enter Specialisation (Mkt&Fin/Mkt&HR): ",
    ["Mkt&Fin", "Mkt&HR"]
)

mba_p = get_percentage("Enter MBA Percentage: ")

# Create DataFrame
student = pd.DataFrame([{
    'gender': gender,
    'ssc_p': ssc_p,
    'ssc_b': ssc_b,
    'hsc_p': hsc_p,
    'hsc_b': hsc_b,
    'hsc_s': hsc_s,
    'degree_p': degree_p,
    'degree_t': degree_t,
    'workex': workex,
    'etest_p': etest_p,
    'specialisation': specialisation,
    'mba_p': mba_p
}])

# Preprocess and predict
student_processed = preprocessor.transform(student)
prediction = model.predict(student_processed)

print("\n========== PREDICTION RESULT ==========")

if prediction[0] == 1:
    print("Student is likely to get PLACED!")
else:
    print("Student is likely to be NOT PLACED.")

print("======================================")
print("Prediction is an estimate, not a guarantee.")
