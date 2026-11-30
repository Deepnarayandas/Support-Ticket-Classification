# FUTURE_ML_02 — Support Ticket Classification

Machine Learning Internship · Future Interns · Task 2

An NLP system that automatically **categorises** customer support tickets and assigns a **priority** (High / Medium / Low) so support teams can respond faster.

## Pipeline
1. **Text cleaning & tokenisation** (`text_utils.py`): lowercase, strip URLs/numbers/punctuation, stop-word removal (negations like *not / cannot* are kept), light stemming
2. **TF-IDF** features with unigrams + bigrams
3. **Category classification**: Naive Bayes vs Logistic Regression vs Linear SVM, selected by 5-fold CV (macro-F1)
4. **Priority tagging**: ML classifier on text + predicted category, compared against a rule engine (critical keywords such as *system is down*, *charged twice*, urgency words) and a hybrid of both; the best strategy by macro-F1 is saved
5. **Evaluation**: held-out 20 % test set, classification reports, confusion matrices

## Results (sample dataset, test set)
| Task | Model | Accuracy | Macro-F1 |
|---|---|---|---|
| Category (6 classes) | Naive Bayes | **96.9 %** | 0.97 |
| Priority (3 levels) | Logistic Regression | 77.9 % | 0.77 |

Priority is harder because it is inherently subjective (the sample labels include deliberate noise); the rule-based approach scored 0.73 and the hybrid 0.70, so pure ML was kept. On real data, re-run `train.py` and the best strategy is re-selected automatically.

![confusion](outputs/01_category_confusion_matrix.png)

## Run it
```bash
pip install -r requirements.txt
python generate_data.py        # optional: synthetic tickets
python train.py
python predict.py "Our entire system is down and none of the users can work, urgent"
python predict.py --file new_tickets.csv --text-col ticket_text
```
Real dataset (e.g. Kaggle *Customer Support Ticket Dataset*):
```bash
python train.py --data tickets.csv --text-col Description --category-col Type --priority-col Priority
```

## Files
`train.py` · `predict.py` · `text_utils.py` · `generate_data.py` · `models/` (saved pipelines) · `outputs/` (metrics, charts, top terms per category)

## Limitations
Bundled data is synthetic and template-based, so category accuracy is optimistic. Real tickets are messier; expect lower scores and consider adding more training data, or transformer embeddings, as a next step.

**Skills demonstrated:** text preprocessing, NLP classification, priority logic, support analytics.
