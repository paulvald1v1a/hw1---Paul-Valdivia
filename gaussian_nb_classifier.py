def train_gaussian_nb(X_train, y_train):
    print("Building GaussianNB model...")
    from sklearn.naive_bayes import GaussianNB

    model8 = GaussianNB() # GaussianNB: Gaussian Naive Bayes classifier
    model8.fit(X_train, y_train)
    print("GaussianNB model trained.")
    print("Displaying GaussianNB model...")
    print(model8)
    print("GaussianNB model displayed.\n")
    return model8
