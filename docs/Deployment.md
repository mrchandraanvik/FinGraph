# Deployment checklist

1. Extract FinGraph_GitHub.zip. Upload the **contents** of the FinGraph folder to a new GitHub repository, including `.streamlit/config.toml`. Do not upload the zip itself or the private package.
2. To test locally, open a terminal in the repository and run `python -m pip install -r requirements.txt`, then `python -m streamlit run app.py`.
3. Visit https://share.streamlit.io/ and sign in. Choose Create app, select your GitHub repository, branch (usually main), and main file `app.py`. Select an available Python 3.12 or 3.13 runtime if necessary.
4. Deploy. Check all five pages and share the resulting URL. Add the URL to README. Hosting is subject to Community Cloud limits and availability.
5. The public app does not require weights, raw CSVs, or GPU dependencies. Keep record-level exports local unless you have verified permission; never upload sensitive data to a hosted demo.

For private local use, extract the Local ZIP instead; it includes the saved predictions and explanation edges. Use the same commands. The full notebook expects the three original dataset CSVs alongside it. The archive does not include those large CSVs.
