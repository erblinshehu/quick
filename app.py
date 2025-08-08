
import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Quick ML App", page_icon="🤖", layout="wide")
st.title("🤖 Quick ML: No-fuss ML App")

st.markdown(
    "This app trains a quick ML model from a CSV or a demo dataset. "
    "Pick a target, train, and evaluate. Then test predictions on a sample row."
)

with st.sidebar:
    st.header("Data source")
    data_mode = st.radio("Choose data", ["Upload CSV", "Demo: Iris (classification)", "Demo: Diabetes (regression)"], index=1)

def load_demo(mode):
    if mode == "Demo: Iris (classification)":
        from sklearn.datasets import load_iris
        ds = load_iris(as_frame=True)
        df = ds.frame
        target = "target"
        return df, target
    elif mode == "Demo: Diabetes (regression)":
        from sklearn.datasets import load_diabetes
        ds = load_diabetes(as_frame=True)
        df = ds.frame
        df["target"] = ds.target
        target = "target"
        return df, target
    return None, None

uploaded_df = None
target_col = None

if data_mode == "Upload CSV":
    file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if file is not None:
        try:
            uploaded_df = pd.read_csv(file)
        except Exception as e:
            st.error(f"Could not read CSV: {e}")
            uploaded_df = None
else:
    uploaded_df, target_col = load_demo(data_mode)

if uploaded_df is None:
    st.info("Upload a CSV or pick a demo dataset from the sidebar to begin.")
    st.stop()

st.subheader("Data preview")
st.dataframe(uploaded_df.head(), use_container_width=True)

# Target selection
if data_mode == "Upload CSV":
    with st.expander("Pick target column", expanded=True):
        target_col = st.selectbox("Target column", uploaded_df.columns)

if target_col is None or target_col not in uploaded_df.columns:
    st.warning("Select a valid target column.")
    st.stop()

# Decide task type: classification if target is object or small unique values; else regression
y_raw = uploaded_df[target_col]
if y_raw.dtype == "O" or y_raw.nunique() <= 20:
    task_type = "classification"
else:
    task_type = "regression"

st.write(f"**Detected task**: {task_type} (target = `{target_col}`)")

# Basic cleaning and encoding
df = uploaded_df.copy()
# Drop rows with NA in target
df = df.dropna(subset=[target_col]).copy()

# Separate X and y
y = df[target_col]
X = df.drop(columns=[target_col])

# Encode categoricals with get_dummies
X = pd.get_dummies(X, drop_first=True)

# Remove columns with all NA
X = X.dropna(axis=1, how="all")

# Fill remaining NA with column medians for numeric and mode for others (post-dummies should be numeric)
for col in X.columns:
    if X[col].isna().any():
        X[col] = X[col].fillna(X[col].median())

# For regression, ensure y is numeric; for classification, ensure labels are strings
if task_type == "regression":
    try:
        y = pd.to_numeric(y)
    except Exception:
        st.error("For regression, target must be numeric. Convert or choose a different target.")
        st.stop()
else:
    y = y.astype(str)

# Train-test split
test_size = st.sidebar.slider("Test size", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random state", min_value=0, value=42, step=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if task_type=="classification" else None)

with st.expander("Model training", expanded=True):
    if task_type == "classification":
        n_estimators = st.slider("n_estimators", 50, 500, 200, 50)
        max_depth = st.slider("max_depth", 2, 50, 10, 1)
        model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
    else:
        n_estimators = st.slider("n_estimators", 50, 500, 200, 50)
        max_depth = st.slider("max_depth", 2, 50, 10, 1)
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)

    train_btn = st.button("Train model")
    if train_btn:
        model.fit(X_train, y_train)
        st.success("Model trained.")

        # Evaluation
        y_pred = model.predict(X_test)
        if task_type == "classification":
            acc = accuracy_score(y_test, y_pred)
            st.metric("Accuracy", f"{acc:.3f}")
            cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
            cm_df = pd.DataFrame(cm, index=[f"True {l}" for l in sorted(y.unique())], columns=[f"Pred {l}" for l in sorted(y.unique())])
            st.write("Confusion matrix")
            st.dataframe(cm_df, use_container_width=True)

            # Class probabilities for the first test row
            if hasattr(model, "predict_proba"):
                st.subheader("Prediction playground")
                idx = st.number_input("Pick a test index", min_value=0, max_value=len(X_test)-1, value=0, step=1)
                row = X_test.iloc[[idx]]
                proba = model.predict_proba(row)[0]
                labels = model.classes_
                pred_label = labels[int(np.argmax(proba))]
                st.write(f"Predicted: **{pred_label}**")
                prob_df = pd.DataFrame([proba], columns=[str(c) for c in labels])
                st.dataframe(prob_df.style.format("{:.3f}"), use_container_width=True)
                st.caption("Using a held-out test row.")

        else:
            rmse = mean_squared_error(y_test, y_pred, squared=False)
            r2 = r2_score(y_test, y_pred)
            st.metric("RMSE", f"{rmse:.3f}")
            st.metric("R2", f"{r2:.3f}")
            st.subheader("Prediction playground")
            idx = st.number_input("Pick a test index", min_value=0, max_value=len(X_test)-1, value=0, step=1)
            row = X_test.iloc[[idx]]
            pred = model.predict(row)[0]
            st.write(f"Predicted value: **{pred:.3f}**")
            st.caption("Using a held-out test row.")

with st.expander("Feature info"):
    st.write("X shape:", X.shape)
    st.write("Numeric features after encoding:")
    st.dataframe(pd.DataFrame({"feature": X.columns}), use_container_width=True)
