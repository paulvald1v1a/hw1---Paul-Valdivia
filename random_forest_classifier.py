def train_random_forest(X_train, y_train):
    print("Building RandomForestClassifier model...")
    from sklearn.ensemble import RandomForestClassifier

    model6 = RandomForestClassifier(max_depth=2) # max_depth: maximum depth of the tree
    model6.fit(X_train, y_train)
    print("RandomForestClassifier model trained.")
    print("Displaying RandomForestClassifier model...")
    print(model6)
    print("RandomForestClassifier model displayed.\n")
    return model6
