from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/iris_model.pkl", "rb"))

# Home page
@app.route('/')
def home():
    return render_template("index.html")

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values
        features = [float(x) for x in request.form.values()]
        
        # Convert to numpy array
        final_features = np.array([features])
        
        # Predict
        prediction = model.predict(final_features)
        probabilities = model.predict_proba(final_features)[0].tolist()

        # Labels
        labels = ['Setosa', 'Versicolor', 'Virginica']

        result = labels[prediction[0]]

        return render_template("index.html", prediction_text=result, probabilities=probabilities, input_features=features)

    except Exception as e:
        return render_template("index.html", prediction_text="Invalid Input")

# Run app
if __name__ == "__main__":
    app.run(debug=True)