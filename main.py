# Assignment 1 
# Spring 2026
# Course instructor: Ashis Kurner Biswas, Ph.D.
# Student: Paul Valdivia
""" Description: Loads datasets, restores a pre-fit scaler, 
    trains multiple classifiers, scales and predicts on new samples, 
    evaluates models, and reports metrics/results."""

from logger_setup import enable_logging

def main() -> None:
    enable_logging()
    from pathlib import Path

    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    print("Logging enabled. All output goes to logfile.txt.")
    print("Reading A.csv data...")
    print("Loading data into programming workspace...")
    data_path = Path(__file__).with_name("deliverables") / "A.csv"
    data = pd.read_csv(data_path, sep=";")
    pd.set_option("display.max_columns", None)
    print("Loading completed.\n")
    print("Displaying A.csv...\n")
    print(data)
    print("Data displayed.\n")

    print(
        "Separating dependent variable y as the counterfeit column, and rest of the "
        "variables as independent variables (as X)"
    )
    y = data["counterfeit"]
    X = data.drop(columns=["counterfeit"])
    print("Displaying X and y...\n")
    print("Independent variables (X):")
    print(X)
    print("Counterfeit column (y):")
    print(y)

    print("\nSplitting the dataset into training (50%) and test (50%)")
    print("Executing train_test_split...")
    print("train_test_split parameters:")
    print(f"X: {X.shape}")
    print(f"y: {y.shape}")
    print(f"test_size: 0.5")
    print(f"random_state: 42")
    print(f"stratify column: y (counterfeit)\n")

    train_fraction = 0.5
    test_fraction = 1.0 - train_fraction
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_fraction,
        random_state=42,
        stratify=y,
    )
    print("train_test_split completed.")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Loaded {len(data)} rows from {data_path.name}.\n")

    print("Restoring StandardScaler from scaler.json...")
    
    from scaler_loader import restore_standard_scaler
    scaler_path = Path(__file__).with_name("deliverables") / "scaler.json"
    scaler = restore_standard_scaler(scaler_path)
    print("StandardScaler restored.\n")

    # Step 3: Let's use it to transform the training and test splits below.
    # Under any circumstance, do not scale y_train, nor y_test splits.
    print("Scaling X_train and X_test (y remains unscaled)...")
    X_train = pd.DataFrame(
        scaler.transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    print("Scaling completed.")
    print("\nDisplaying X_train")
    print(X_train)
    print("\nDisplaying y_train")
    print(y_train)
    print("\nDisplaying X_test")
    print(X_test)
    print("\nDisplaying y_test")
    print(y_test)
    print("X_train, y_train, X_test, and y_test displayed.\n")

    from logistic_regression_classifier import train_logistic_regression
    from knn_classifier import train_knn
    from svc_classifier import train_svc
    from mlp_classifier import train_mlp
    from decision_tree_classifier import train_decision_tree
    from random_forest_classifier import train_random_forest
    from xgb_classifier import train_xgb
    from gaussian_nb_classifier import train_gaussian_nb

    model1 = train_logistic_regression(X_train, y_train)
    model2 = train_knn(X_train, y_train)
    model3 = train_svc(X_train, y_train)
    model4 = train_mlp(X_train, y_train)
    model5 = train_decision_tree(X_train, y_train)
    model6 = train_random_forest(X_train, y_train)
    model7 = train_xgb(X_train, y_train)
    model8 = train_gaussian_nb(X_train, y_train)

    print("\nLoading D.csv samples for prediction...")
    d_path = Path(__file__).with_name("deliverables") / "D.csv"
    d_samples = pd.read_csv(d_path, sep=";")
    print("Scaling D.csv samples...")
    d_samples_scaled = pd.DataFrame(
        scaler.transform(d_samples),
        columns=d_samples.columns,
        index=d_samples.index,
    )
    print("D.csv samples ready for prediction.\n")
    models = {
        "model1": model1,
        "model2": model2,
        "model3": model3,
        "model4": model4,
        "model5": model5,
        "model6": model6,
        "model7": model7,
        "model8": model8,
    }
    predictions_by_model = {}
    for name, model in models.items():
        if model is None:
            print(f"{name} predictions: skipped (model not available)")
            continue
        preds = model.predict(d_samples_scaled)
        predictions_by_model[name] = preds
        print(f"{name} predictions: {preds}")
    print("\nConsensus predictions (majority vote):")
    if predictions_by_model:
        all_preds = np.vstack(list(predictions_by_model.values()))
        for idx in range(all_preds.shape[1]):
            values, counts = np.unique(all_preds[:, idx], return_counts=True)
            consensus = values[counts.argmax()]
            print(f"Sample {idx + 1}: {consensus}")
    else:
        print("No predictions available for consensus.")

    print("\nEvaluating models on E.csv...")
    from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, precision_score, recall_score, confusion_matrix
    e_path = Path(__file__).with_name("deliverables") / "E.csv"
    e_data = pd.read_csv(e_path, sep=";")
    e_y = e_data["counterfeit"]
    e_X = e_data.drop(columns=["counterfeit"])
    e_X_scaled = pd.DataFrame(
        scaler.transform(e_X),
        columns=e_X.columns,
        index=e_X.index,
    )
    metrics_by_model = {}
    for name, model in models.items():
        if model is None:
            print(f"{name} evaluation: skipped (model not available)")
            continue
        e_pred = model.predict(e_X_scaled)
        tn, fp, fn, tp = confusion_matrix(e_y, e_pred, labels=[0, 1]).ravel()
        fdr = fp / (fp + tp) if (fp + tp) > 0 else 0.0
        metrics_by_model[name] = {
            "accuracy": accuracy_score(e_y, e_pred),
            "precision": precision_score(e_y, e_pred, zero_division=0),
            "recall": recall_score(e_y, e_pred, zero_division=0),
            "f1": f1_score(e_y, e_pred, zero_division=0),
            "fdr": fdr,
            "mcc": matthews_corrcoef(e_y, e_pred),
        }
        print(f"{name} metrics:")
        print(f"accuracy: {metrics_by_model[name]['accuracy']}")
        print(f"precision: {metrics_by_model[name]['precision']}")
        print(f"recall: {metrics_by_model[name]['recall']}")
        print(f"f1: {metrics_by_model[name]['f1']}")
        print(f"fdr: {metrics_by_model[name]['fdr']}")
        print(f"mcc: {metrics_by_model[name]['mcc']}\n")
        
    if metrics_by_model:
        print("\nBest model per metric:")
        best_by_metric = {
            "accuracy": max(metrics_by_model, key=lambda m: metrics_by_model[m]["accuracy"]),
            "precision": max(metrics_by_model, key=lambda m: metrics_by_model[m]["precision"]),
            "recall": max(metrics_by_model, key=lambda m: metrics_by_model[m]["recall"]),
            "f1": max(metrics_by_model, key=lambda m: metrics_by_model[m]["f1"]),
            "mcc": max(metrics_by_model, key=lambda m: metrics_by_model[m]["mcc"]),
            "fdr": min(metrics_by_model, key=lambda m: metrics_by_model[m]["fdr"]),
        }
        for metric, best_model in best_by_metric.items():
            print(f"{metric}: {best_model}")

        recommended = max(
            metrics_by_model,
            key=lambda m: (metrics_by_model[m]["mcc"], metrics_by_model[m]["f1"]),
        )
        rec_metrics = metrics_by_model[recommended]
        print(
            "\nDeployment recommendation: "
            f"{recommended} (highest MCC/F1 balance, "
            f"fdr={rec_metrics['fdr']:.3f}, "
            f"precision={rec_metrics['precision']:.3f}, "
            f"recall={rec_metrics['recall']:.3f})."
        )
    else:
        print("No evaluation metrics available.")

if __name__ == "__main__":
    main()
"""This assignment took longest to wire up the preprocessing and evaluation steps,
 but what most liked besides how each model behaved, is that I had to explore and study
 different libraries to learn and understand what each parameter of the model does.
 This part was also straightfoward because here I could manage to separate each classifier
 in individual modules, so that it does not clutter the main.py file. This approach was the
 most beneficial when it came to predictions because here I could use a loop to execute
 the models with the d_samples_scaled dataframe and get the predictions for each model in a 
 OOP and efficient way saving lines of code. The hardest part was understanding
 of the scaling process. What I undestood was that We scale because many models are
 sensitive to feature scale. So that if one feature has much larger values, it can dominate
 distance calculations and gradients. Scaling keeps features comparable, improves numerical stability,
 helps convergence, and makes distance-based and gradient-based models behave more fairly.
 Using the same pre-fit scaler for new data (like D.csv/E.csv) kept the input consistent
 with training.
 Finally, the part where I took the longest was the last part where I had to
 apply de metrics, specifically where I had to find the best metric for recommendation,
 because balancing multiple metrics took extra time to decide on a fair choice. Besides 
 it was hard to develop and I ran with many debugging problems becuase of the misssusing of 
 iterables with the key lambda function for loops. Overall, this assignment was a great
 way to practice and understand the basics of machine learning and how to apply it to
 real-world problems.
 """