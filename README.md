# Spam Email Classifier — Day 14

A first machine-learning project: classify an email/message as **spam** or **ham**
(not spam) using **TF-IDF + Multinomial Naive Bayes** (scikit-learn).

## How to run

```bash
pip install -r requirements.txt

# Classify one message
python spam_classifier.py "Congratulations! You won a free prize, click here now!"

# Train, evaluate on held-out messages, and classify samples
python spam_classifier.py --demo

# Interactive mode — type messages, get a verdict (empty line quits)
python spam_classifier.py --interactive
```

Example output:

```
SPAM (spam probability: 99.2%)
```

## Run the tests

```bash
python -m unittest discover -v
```

## How it works

1. **Dataset** — 60 labelled messages built into `spam_classifier.py`
   (30 spam, 30 ham), so it runs offline with no download.
2. **TF-IDF vectorizer** — turns each message into word-importance scores,
   ignoring common English stop words.
3. **Multinomial Naive Bayes** — learns which words point to spam vs ham.
4. **Train/test split** — 45 messages train, 15 held out for an honest
   accuracy check (stratified, so both classes appear in the test set).

## What you learn

- Text classification end-to-end: data → features → model → evaluation
- TF-IDF: why rare, distinctive words matter more than common ones
- Naive Bayes: a simple, fast baseline that is hard to beat on small text data
- `train_test_split` + `classification_report`: accuracy, precision, recall
- `sklearn.pipeline.Pipeline`: keep preprocessing and model in one object

## Try it

| Message | Expected |
| --- | --- |
| "You won the lottery! Send your bank details to claim it." | SPAM |
| "Can we move tomorrow's meeting to 10am?" | HAM |
| "Your account is locked, verify your password immediately." | SPAM |
| "Please send the homework before 5pm today." | HAM |

## Ideas to extend

- Load a real dataset (e.g. the SMS Spam Collection, 5,572 messages)
- Compare Logistic Regression / SVM against Naive Bayes
- Add a confusion matrix plot
- Save the trained model with `joblib` and load it in a small Flask app
