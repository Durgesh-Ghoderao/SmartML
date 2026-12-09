import os
import base64
from datetime import datetime
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from werkzeug.utils import secure_filename
from ml_models.clustering import run_clustering
from ml_models.preprocessing import preprocess_data

# Required: pip install openpyxl

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".csv", ".xls", ".xlsx"}

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)


def is_allowed_file(filename: str) -> bool:
    extension = Path(filename).suffix.lower()
    return extension in ALLOWED_EXTENSIONS


@app.route("/")
def serve_index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/result")
def serve_result():
    return send_from_directory(BASE_DIR, "result.html")


@app.route("/upload-columns", methods=["POST"])
def upload_columns():
    file = request.files.get("dataset_file")
    if file is None or file.filename == "":
        return jsonify({"error": "No file provided."}), 400

    if not is_allowed_file(file.filename):
        return jsonify({"error": "Invalid file type. Please upload CSV or Excel files."}), 400

    safe_name = secure_filename(file.filename)
    if not safe_name:
        return jsonify({"error": "Invalid file name."}), 400

    file_path = UPLOAD_DIR / safe_name

    try:
        file.save(file_path)
        extension = file_path.suffix.lower()
        print("Received file:", safe_name)
        print("File extension:", extension)

        if extension == ".csv":
            dataframe = pd.read_csv(file_path)
        else:
            dataframe = pd.read_excel(file_path, engine="openpyxl", sheet_name=0)

        columns = dataframe.columns.tolist()
        return jsonify({"columns": columns}), 200
    except Exception as e:
        print("ERROR while reading file:", str(e))
        return jsonify(
            {
                "error": "Unable to read columns from the uploaded file. Please check file format."
            }
        ), 500


def _parse_input_columns(payload_input_cols):
    if isinstance(payload_input_cols, list):
        return [str(column).strip() for column in payload_input_cols if str(column).strip()]

    if isinstance(payload_input_cols, str):
        return [column.strip() for column in payload_input_cols.split(",") if column.strip()]

    return []


def _load_dataframe_from_request():
    file = request.files.get("dataset_file")
    if file and file.filename:
        safe_name = secure_filename(file.filename)
        if not safe_name:
            raise ValueError("Invalid file name.")
        if not is_allowed_file(safe_name):
            raise ValueError("Invalid file type. Please upload CSV or Excel files.")

        file_path = UPLOAD_DIR / safe_name
        file.save(file_path)
    else:
        filename = request.form.get("filename")
        if filename is None and request.is_json:
            filename = (request.get_json(silent=True) or {}).get("filename")
        if not filename:
            raise ValueError("No dataset file provided.")

        safe_name = secure_filename(filename)
        if not safe_name:
            raise ValueError("Invalid file name.")

        file_path = UPLOAD_DIR / safe_name
        if not file_path.exists():
            raise ValueError("Dataset file not found. Upload the file first.")

    extension = file_path.suffix.lower()
    if extension == ".csv":
        return pd.read_csv(file_path), file_path
    return pd.read_excel(file_path, engine="openpyxl", sheet_name=0), file_path


def _format_score(score):
    if score < 0:
        return "Poor"
    return f"{round(score * 100, 2)}%"


def _train_regression_with_graph(df, input_cols, target_col):
    original_df = df.copy()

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

    rf_model = RandomForestRegressor(random_state=42)
    rf_model.fit(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)
    rf_score = r2_score(y_test, rf_predictions)

    decision_tree_model = DecisionTreeRegressor(random_state=42)
    decision_tree_model.fit(X_train, y_train)
    decision_tree_predictions = decision_tree_model.predict(X_test)
    decision_tree_score = r2_score(y_test, decision_tree_predictions)

    if rf_score >= decision_tree_score:
        best_model_name = "RandomForest"
        best_model = rf_model
        test_predictions = rf_predictions
        best_score = rf_score
    else:
        best_model_name = "DecisionTree"
        best_model = decision_tree_model
        test_predictions = decision_tree_predictions
        best_score = decision_tree_score

    full_predictions = best_model.predict(X)

    output_df = original_df[input_cols + [target_col]].dropna().reset_index(drop=True)
    output_df["Predicted"] = full_predictions
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    output_filename = f"output_{timestamp}.csv"
    output_df.to_csv(UPLOAD_DIR / output_filename, index=False)

    sample_size = min(50, len(y_test))
    plt.figure(figsize=(10, 5))
    plt.plot(y_test.to_numpy()[:sample_size], label="Actual", linewidth=2)
    plt.plot(test_predictions[:sample_size], label="Predicted", linewidth=2)
    plt.title("Actual vs Predicted (Sample View)")
    plt.xlabel("Sample")
    plt.ylabel(target_col)
    plt.legend()
    plt.tight_layout()

    graph_buffer = BytesIO()
    plt.savefig(graph_buffer, format="png")
    plt.close()
    graph_base64 = base64.b64encode(graph_buffer.getvalue()).decode("utf-8")

    return {
        "model": best_model_name,
        "score": _format_score(best_score),
        "graph": graph_base64,
        "download_file": output_filename,
        "predictions": full_predictions.tolist()[:10],
    }


def _train_clustering_with_artifacts(df, input_cols):
    missing_columns = [column for column in input_cols if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Columns not found: {missing_columns}")

    selected_df = df[input_cols].dropna().reset_index(drop=True)
    X = preprocess_data(selected_df)

    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = model.fit_predict(X)

    output_df = selected_df.copy()
    output_df["Predicted"] = clusters

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    output_filename = f"output_{timestamp}.csv"
    output_df.to_csv(UPLOAD_DIR / output_filename, index=False)

    graph_base64 = None
    if X.shape[1] >= 2:
        plt.figure(figsize=(8, 5))
        plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=clusters, cmap="viridis", s=24)
        plt.title("Cluster Visualization (Sample View)")
        plt.xlabel("Feature 1")
        plt.ylabel("Feature 2")
        plt.tight_layout()

        graph_buffer = BytesIO()
        plt.savefig(graph_buffer, format="png")
        plt.close()
        graph_base64 = base64.b64encode(graph_buffer.getvalue()).decode("utf-8")

    return {
        "model": "KMeans",
        "best_model": "KMeans",
        "score": "N/A",
        "graph": graph_base64,
        "download_file": output_filename,
        "download": output_filename,
        "predictions": clusters.tolist()[:10],
    }


def _train_classification_with_artifacts(df, input_cols, target_col):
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
        best_model_name = "RandomForest"
        best_model = rf_model
        y_pred_test = rf_predictions
        best_score = rf_score
    else:
        best_model_name = "LogisticRegression"
        best_model = logistic_model
        y_pred_test = logistic_predictions
        best_score = logistic_score

    full_predictions = best_model.predict(X)

    output_df = combined_df.drop(columns=["__target__"]).copy()
    output_df[target_col] = y.values
    output_df["Predicted_Value"] = full_predictions
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S%f")
    output_filename = f"output_{timestamp}.csv"
    output_df.to_csv(UPLOAD_DIR / output_filename, index=False)

    sample_size = min(50, len(y_test))
    plt.figure(figsize=(10, 5))
    plt.plot(y_test.to_numpy()[:sample_size], label="Actual", linewidth=2)
    plt.plot(y_pred_test[:sample_size], label="Predicted", linewidth=2)
    plt.title("Actual vs Predicted (Sample View)")
    plt.xlabel("Sample")
    plt.ylabel(target_col)
    plt.legend()
    plt.tight_layout()

    graph_buffer = BytesIO()
    plt.savefig(graph_buffer, format="png")
    plt.close()
    graph_base64 = base64.b64encode(graph_buffer.getvalue()).decode("utf-8")

    return {
        "model": best_model_name,
        "best_model": best_model_name,
        "score": _format_score(best_score),
        "graph": graph_base64,
        "download_file": output_filename,
        "download": output_filename,
        "predictions": full_predictions.tolist()[:10],
    }


@app.route("/train", methods=["POST"])
def train_model():
    try:
        payload = request.get_json(silent=True) or {}
        form_data = request.form

        problem_type = (form_data.get("problem_type") or payload.get("problem_type") or "").strip().lower()
        target_col = (form_data.get("target_col") or payload.get("target_col") or "").strip()
        raw_input_cols = form_data.get("input_cols") if form_data.get("input_cols") is not None else payload.get("input_cols")
        input_cols = _parse_input_columns(raw_input_cols)

        if problem_type == "clustering":
            # Target is kept in UI, but clustering ignores it by design.
            target_col = ""

        if problem_type not in {"regression", "classification", "clustering"}:
            return jsonify({"error": "Invalid problem_type. Use regression, classification, or clustering."}), 400

        if not input_cols:
            return jsonify({"error": "Input columns are required."}), 400

        if problem_type in {"regression", "classification"} and not target_col:
            return jsonify({"error": "Target column is required for regression/classification."}), 400

        df, _file_path = _load_dataframe_from_request()

        missing_cols = [col for col in input_cols if col not in df.columns]
        if missing_cols:
            return jsonify({"error": f"Columns not found: {missing_cols}"}), 400

        if problem_type == "regression":
            result = _train_regression_with_graph(df, input_cols, target_col)
            return jsonify(result), 200

        if problem_type == "classification":
            result = _train_classification_with_artifacts(df, input_cols, target_col)
            return jsonify(result), 200

        result = _train_clustering_with_artifacts(df, input_cols)
        return jsonify(result), 200
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        return jsonify({"error": f"Training failed: {str(error)}"}), 500


@app.route("/download/<filename>", methods=["GET"])
def download_file(filename):
    safe_name = secure_filename(filename)
    if not safe_name:
        return jsonify({"error": "Invalid file name."}), 400
    return send_from_directory(UPLOAD_DIR, safe_name, mimetype="text/csv", as_attachment=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=True, host="127.0.0.1", port=port)
