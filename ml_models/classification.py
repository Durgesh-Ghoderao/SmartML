from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from ml_models.preprocessing import preprocess_data


def format_score(score):
    if score < 0:
        return "Poor"
    return f"{round(score * 100, 2)}%"


def run_classification(df, input_cols, target_col):
    try:
        missing_columns = [column for column in input_cols if column not in df.columns]
        if missing_columns:
            raise ValueError(f"Columns not found: {missing_columns}")

        if target_col not in df.columns:
            raise ValueError("Target column not found in dataset")

        X = df[input_cols]
        y = df[target_col]

        combined_df = X.copy()
        combined_df["__target__"] = y
        combined_df = combined_df.dropna()

        y = combined_df["__target__"]
        X = preprocess_data(combined_df.drop(columns=["__target__"]))

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        rf_model = RandomForestClassifier(random_state=42)
        rf_model.fit(X_train, y_train)
        rf_predictions = rf_model.predict(X_test)
        rf_score = accuracy_score(y_test, rf_predictions)

        logistic_model = LogisticRegression(max_iter=1000)
        logistic_model.fit(X_train, y_train)
        logistic_predictions = logistic_model.predict(X_test)
        logistic_score = accuracy_score(y_test, logistic_predictions)

        if rf_score >= logistic_score:
            return {
                "best_model": "RandomForest",
                "predictions": rf_predictions.tolist()[:10],
                "score": format_score(rf_score),
            }

        return {
            "best_model": "LogisticRegression",
            "predictions": logistic_predictions.tolist()[:10],
            "score": format_score(logistic_score),
        }
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Classification training failed: {str(error)}") from error
