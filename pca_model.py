from sklearn.decomposition import PCA

def apply_pca(X_train, X_test, k=50):

    pca = PCA(n_components=k)

    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    return X_train_pca, X_test_pca