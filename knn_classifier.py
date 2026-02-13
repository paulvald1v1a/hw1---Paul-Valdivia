def train_knn(X_train, y_train):
    print("Building KNeighborsClassifier model...")
    from sklearn.neighbors import KNeighborsClassifier

    model2 = KNeighborsClassifier(n_neighbors=3, p=2) # n_neighbors: number of neighbors to consider, p: power parameter for the Minkowski distance
    model2.fit(X_train, y_train)
    print("KNeighborsClassifier model trained.")
    print("Displaying KNeighborsClassifier model...")
    print(model2)
    print("KNeighborsClassifier model displayed.\n")
    return model2
