def train_mlp(X_train, y_train):
    print("Building MLPClassifier model...")
    from sklearn.neural_network import MLPClassifier

    model4 = MLPClassifier(
        solver="lbfgs", # gradient descent algorithm
        alpha=0.1, # regularization parameter
        hidden_layer_sizes=(1, 5), # number of neurons in each layer
    )
    model4.fit(X_train, y_train)
    print("MLPClassifier model trained.")
    print("Displaying MLPClassifier model...")
    print(model4)
    print("MLPClassifier model displayed.\n")
    return model4
