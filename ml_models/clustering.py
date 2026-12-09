from sklearn.cluster import KMeans

from ml_models.preprocessing import preprocess_data


def run_clustering(df, input_cols):
    try:
        missing_columns = [column for column in input_cols if column not in df.columns]
        if missing_columns:
            raise ValueError(f"Columns not found: {missing_columns}")

        X = df[input_cols]
        X = preprocess_data(X)

        model = KMeans(n_clusters=3, random_state=42, n_init=10)
        cluster_labels = model.fit_predict(X)

        return {"model_used": "KMeans", "predictions": cluster_labels.tolist()[:10]}
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(f"Clustering failed: {str(error)}") from error
