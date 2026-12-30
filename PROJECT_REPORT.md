# Project Report: Streamlit Interactive ML Web App

## 1. Title
Iris Flower Classification Using an Interactive Streamlit Web Application

## 2. Objective
To convert a trained machine-learning model into a simple web application where users can enter flower measurements and receive a prediction instantly.

## 3. Dataset
The project uses the Iris dataset available through scikit-learn. It contains four measurements:
- Sepal length (cm)
- Sepal width (cm)
- Petal length (cm)
- Petal width (cm)

The model predicts one of three species: setosa, versicolor, or virginica.

## 4. Methodology
1. Load the Iris dataset.
2. Split it into training and testing sets (80:20).
3. Build a preprocessing and Decision Tree classification pipeline.
4. Train and evaluate the model.
5. Save the trained pipeline and metadata using `joblib`.
6. Load the saved model in Streamlit.
7. Collect user input through sliders and display the predicted class and probability chart.

## 5. Technologies
Python, Pandas, Scikit-learn, Joblib, and Streamlit.

## 6. Expected Outcome
A locally runnable and cloud-deployable interactive ML application that demonstrates the complete workflow from model training to real-time web predictions.

## 7. Conclusion
The project demonstrates how a machine-learning model can be packaged and presented through a user-friendly interface. Streamlit Community Cloud can be used to publish the application online.
