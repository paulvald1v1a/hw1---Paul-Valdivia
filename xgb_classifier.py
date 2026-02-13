def train_xgb(X_train, y_train):
    print("Building XGBClassifier model...")
    from xgboost import XGBClassifier

    model7 = XGBClassifier(
        n_estimators=2, # number of trees in the forest
        max_depth=2, # maximum depth of the tree
        learning_rate=1, # learning rate
        objective="binary:logistic", # objective function for binary classification
    )
    model7.fit(X_train, y_train)
    print("XGBClassifier model trained.")
    print("Displaying XGBClassifier model...")
    print(model7)
    print("XGBClassifier model displayed.\n")
    return model7
