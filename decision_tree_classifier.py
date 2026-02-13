def train_decision_tree(X_train, y_train):
    print("Building DecisionTreeClassifier model...")
    from sklearn.tree import DecisionTreeClassifier

    model5 = DecisionTreeClassifier()
    model5.fit(X_train, y_train)
    print("DecisionTreeClassifier model trained.")
    print("Displaying DecisionTreeClassifier model...")
    print(model5)
    print("DecisionTreeClassifier model displayed.\n")
    return model5
