
# Quick ML: No-fuss ML App

An example Streamlit app that lets you:
- Upload a CSV or choose a demo dataset
- Pick a target column
- Auto-detect classification vs regression
- Train a RandomForest model
- View metrics (accuracy for classification, RMSE and R2 for regression)
- Try a simple prediction playground on a held-out test row

## Local run

1. Create a virtual environment (optional but recommended).
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the app:
   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Push these files to a public GitHub repo.
2. In Streamlit Community Cloud, create a new app and point to `app.py` in your repo.
3. Set the Python version if needed and deploy.

## Notes

- Categorical features are one-hot encoded via `pandas.get_dummies`.
- For regression, the target must be numeric. For classification, labels are treated as strings.
- This is a minimal baseline. You can extend with model selection, hyperparameter search, better preprocessing, and custom prediction forms.
