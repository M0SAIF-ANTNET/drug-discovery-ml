# Interface

Two screens, nothing else. Everything the first version had (dashboard, ranking
page, about page, separate visualisation page) was removed: it repeated numbers
that belong in the report and gave a visitor four places to start instead of one.

Run it:

```bash
streamlit run app/streamlit_app.py
```

## Screen 1 - Predict

![Predict screen](images/single_prediction.png)

* One SMILES input box.
* Three example molecules as buttons: gefitinib and erlotinib (known EGFR
  inhibitors) and aspirin (a negative control a chemist recognises).
* A **Predict** button.
* The result: the predicted probability, the active / inactive call at the
  model's decision threshold (0.50), and the structure drawn by RDKit.
* A collapsed panel on the same screen, *Score several compounds at once*: paste
  one SMILES per line and the compounds come back ranked by predicted
  probability, with unparsable lines reported separately.

The prediction is kept in session state, so changing something else on the page
does not wipe the result.

## Screen 2 - Model

![Model screen](images/model_performance.png)

* Which model is loaded and the hyperparameters that were selected.
* The held-out test metrics: ROC-AUC, PR-AUC, F1, MCC, with the cross-validated
  scores underneath for context.
* The ROC curve, the precision-recall curve and the confusion matrix.
* Precision, recall, and how many actives were found out of how many.

## Where the numbers come from

The app does not compute metrics. It reads:

* `models/best_model_egfr.joblib` - the pipeline and its metadata, for scoring;
* `reports/results/app_model_summary.json` - every number displayed;
* `reports/figures/{roc_curve,pr_curve,confusion_matrix}.png` - the figures.

All three are written by `python -m src.evaluation.export_app_artifacts`, which
uses the same model and the same test split as `reports/report.md`. If the
artifacts are missing, the app says which command to run instead of showing
placeholder numbers.

## Code

```
app/
  streamlit_app.py            both screens
  services/
    model_service.py          loads the artifact and the summary, actionable errors
    prediction_service.py     SMILES -> features -> probability, and molecule drawing
```

The service layer is what the tests exercise (`tests/test_gui_services.py`), so
the scoring path is covered without needing a browser.
