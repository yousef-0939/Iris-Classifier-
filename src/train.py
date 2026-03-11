import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# -------------------------
# Load Dataset
# -------------------------
iris = load_iris()
X = iris.data      # shape (150, 4)
y = iris.target    # shape (150,)

# -------------------------
# Train/Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Decision Tree Model
# -------------------------
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

y_pred = dt_model.predict(X_test)
import joblib

# Save the trained model
joblib.dump(dt_model, "outputs/iris_decision_tree_model.pkl")

print("Model saved successfully!")

print("Decision Tree Predictions:", y_pred[:5])
print("True labels:", y_test[:5])

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Decision Tree Accuracy:", accuracy)

# -------------------------
# K-Nearest Neighbors Model
# -------------------------
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train, y_train)

y_pred_knn = knn_model.predict(X_test)

print("k-NN Accuracy:", accuracy_score(y_test, y_pred_knn))

# -------------------------
# Decision Tree with Depth Limit
# -------------------------
dt_model_limited = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_model_limited.fit(X_train, y_train)

# -------------------------
# Confusion Matrix
# -------------------------
cm = confusion_matrix(y_test, y_pred)

plt.imshow(cm, cmap='Blues')
plt.title("Confusion Matrix")
plt.colorbar()

for i in range(len(cm)):
    for j in range(len(cm)):
        plt.text(j, i, cm[i, j], ha="center", va="center", color="black")

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.savefig("outputs/confusion_matrix.png")
plt.show()

