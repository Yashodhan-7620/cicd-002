import joblib
import pandas as pd


def test_model_exists():
    model = joblib.load("model.pkl")
    assert model is not None


def test_model_prediction():
    model = joblib.load("model.pkl")

    student = [[
        8.2,
        88,
        82,
        3,
        1
    ]]

    prediction = model.predict(student)

    assert prediction[0] in [0, 1]


def test_training_data_prediction():
    model = joblib.load("model.pkl")

    data = pd.read_csv("./data/student_placement.csv")

    X = data.drop("Placement", axis=1)
    y = data["Placement"]

    predictions = model.predict(X)

    accuracy = (predictions == y).mean()

    print("Model accuracy:", accuracy)

    assert accuracy >= 0.99