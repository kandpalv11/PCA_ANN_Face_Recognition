from load_images import load_faces
from pca_model import apply_pca
from ann_model import train_ann

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

print("Loading Images...")

X, y = load_faces("dataset/dataset/faces")

print("Total Images :", len(X))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

print("Applying PCA...")

X_train_pca, X_test_pca = apply_pca(
    X_train,
    X_test,
    k=50
)

print("Training ANN...")

model = train_ann(
    X_train_pca,
    y_train
)

pred = model.predict(X_test_pca)

acc = accuracy_score(
    y_test,
    pred
)

print("\nAccuracy =", round(acc*100,2), "%")