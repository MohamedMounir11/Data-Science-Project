# Build and verification status

Completed in this package:
- Raw dataset copied unchanged (50,000 × 20).
- Cleaning pipeline executed; cleaned data and audit saved.
- Regression and classification baselines executed on a reproducible stratified sample.
- E01–E09 result tables generated.
- Five-fold classification CV generated.
- Regression/classification/clustering pipelines saved.
- Streamlit app source created with manual input, batch CSV, model comparisons and export.
- Five evaluation figures and a PDF report generated.
- Saved model artifacts smoke-tested on unseen rows from the holdout-compatible feature schema.

Not verified in this runtime:
- Streamlit browser interaction, because Streamlit is not installed in the build environment. Install `requirements.txt` and launch with `streamlit run app/streamlit_app.py`.
- Full 50,000-row supervised training; this package uses a fixed 15,000-row sample to keep runtime manageable.
- Final report customization with actual group contributions, instructor/team details and any required live demo recording.
