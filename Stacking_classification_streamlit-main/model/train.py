from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


def train_model(
    X_train,
    y_train,
    X_test,
    y_test,
    knn_neighbors,
    tree_depth,
    rf_estimators
):
    base_learners = [
        ("lr", LogisticRegression()),
        ("dt", DecisionTreeClassifier(max_depth=tree_depth)),
        ("knn", KNeighborsClassifier(n_neighbors=knn_neighbors))
    ]

    meta_learner = RandomForestClassifier(
        n_estimators=rf_estimators
    )

    model = StackingClassifier(
        estimators=base_learners,
        final_estimator=meta_learner
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    return model, y_pred, accuracy