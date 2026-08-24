import joblib


# Load trained model
model = joblib.load("model.pkl")


# Student information
student = [[
    8.2,    # CGPA
    88,     # Attendance
    82,     # CodingScore
    3,      # Projects
    1       # Internship
]]


# Make prediction
prediction = model.predict(student)[0]

if prediction == 1:
    print("Student is predicted to be PLACED")
else:
    print("Student is predicted to be NOT PLACED")