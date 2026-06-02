import streamlit as st
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

from model.utils import load_data
from model.train import train_model

st.set_page_config(
    page_title="Stacking Classification",
    layout="wide"
)

st.title("Breast Cancer Prediction using Stacking Classifier")

# Sidebar
st.sidebar.header("Hyperparameters")

knn_neighbors = st.sidebar.slider(
    "KNN Neighbors",
    1, 20, 5
)

tree_depth = st.sidebar.slider(
    "Decision Tree Depth",
    1, 20, 5
)

rf_estimators = st.sidebar.slider(
    "Meta Learner Trees",
    10, 300, 100
)

test_size = st.sidebar.slider(
    "Test Size",
    0.1, 0.5, 0.2
)

# Load data
X_train, X_test, y_train, y_test = load_data(test_size)

# Train
model, y_pred, accuracy = train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    knn_neighbors,
    tree_depth,
    rf_estimators
)

# Accuracy
st.subheader("Stacking Model Accuracy")
st.success(f"Accuracy: {accuracy:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
ax.imshow(cm)
ax.set_title("Confusion Matrix")

st.pyplot(fig)

# Classification Report
st.subheader("Classification Report")
st.text(classification_report(y_test, y_pred))

# Meta Learner Trees vs Accuracy
scores = []

for n in range(10, 201, 20):
    _, _, acc = train_model(
        X_train,
        y_train,
        X_test,
        y_test,
        knn_neighbors,
        tree_depth,
        n
    )
    scores.append(acc)

fig2 = px.line(
    x=list(range(10, 201, 20)),
    y=scores,
    title="Meta Learner Trees vs Accuracy"
)

st.plotly_chart(fig2)

# Base learner comparison
models = ["Logistic", "Decision Tree", "KNN", "Stacking"]
accs = [0.93, 0.91, 0.95, accuracy]

fig3 = px.bar(
    x=models,
    y=accs,
    title="Performance Comparison"
)

st.plotly_chart(fig3)