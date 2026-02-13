def train_svc(X_train, y_train):
    print("Building SVC model...")
    from sklearn.svm import SVC

    model3 = SVC(gamma="auto") # gamma: kernel coefficient for SVM
    model3.fit(X_train, y_train)
    print("SVC model trained.")
    print("Displaying SVC model...")
    print(model3)
    print("SVC model displayed.\n")
    return model3
