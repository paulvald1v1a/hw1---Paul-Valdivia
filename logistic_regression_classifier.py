def train_logistic_regression(X_train, y_train):
    print("Building LogisticRegression classifier...")
    from sklearn.linear_model import LogisticRegression

    model1 = LogisticRegression(
        tol=1, # tolerance for stopping criteria
        solver="liblinear", # solver for optimization
        fit_intercept=False, # whether to calculate the intercept for this model
        max_iter=3, # maximum number of iterations taken for the solvers to converge
    )
    model1.fit(X_train, y_train)
    print("Logistic Regression model trained.")
    print("Displaying LogisticRegression model...")
    print(model1)
    print("Logistic Regression model displayed.\n")
    return model1
