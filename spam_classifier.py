"""Spam Email Classifier — Day 14 of the Daily AI & CS Mini Projects.

Trains a TF-IDF + Multinomial Naive Bayes classifier on a small built-in
labelled dataset of spam / ham (not spam) messages, then classifies new text.

Usage:
    python spam_classifier.py "You have won a free prize, click now!"
    python spam_classifier.py --demo        # train + evaluate + classify samples
    python spam_classifier.py --interactive # type messages, get a verdict

Requires scikit-learn (see requirements.txt). Everything runs on CPU;
no API key, no network, no paid service.
"""

import argparse
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------------
# Built-in labelled dataset: (message, label) — 1 = spam, 0 = ham.
# Small on purpose: the point is the pipeline, not a huge corpus.
# ---------------------------------------------------------------------------
DATASET = [
    # --- spam ---
    ("Congratulations! You have won a $1000 gift card. Click here to claim your prize now!", 1),
    ("URGENT: Your bank account will be closed. Verify your password immediately.", 1),
    ("You have won the lottery! Send your bank details to receive your millions.", 1),
    ("FREE Viagra now! Limited offer, buy cheap medicine online today.", 1),
    ("Dear customer, you are selected for a free iPhone. Claim within 24 hours!", 1),
    ("Make $5000 a week working from home. No experience needed, start today!", 1),
    ("Your package delivery failed. Click this link to reschedule and pay the fee.", 1),
    ("Act now! 90% off designer watches. Only today, order before midnight.", 1),
    ("You inherited $2,000,000 from a distant relative. Reply with your account number.", 1),
    ("Hot singles in your area want to meet you tonight. Click here!", 1),
    ("Your subscription has expired. Renew now or lose access forever. Pay here.", 1),
    ("Get rich quick with crypto! Double your money in 24 hours, guaranteed.", 1),
    ("Winner winner! You have been chosen for a free cruise. Call now to claim.", 1),
    ("Low interest loan approved! No credit check needed. Apply instantly.", 1),
    ("Your email storage is full. Upgrade now or your account will be deleted.", 1),
    ("Claim your free Amazon voucher before it expires today. Limited stock!", 1),
    ("Earn money fast with this secret trick. Banks hate this one simple method!", 1),
    ("Your PayPal account is locked. Confirm your identity using this link now.", 1),
    ("Buy one get three free! Miracle weight loss pills, doctors shocked.", 1),
    ("Final notice: your tax refund is waiting. Enter your card details to receive it.", 1),
    ("Your account has been hacked! Change your password by clicking this link now.", 1),
    ("Double your bitcoin in one day! Send 0.01 BTC and get 0.02 back instantly.", 1),
    ("You have an unpaid parking fine. Pay now or your licence will be suspended.", 1),
    ("Exclusive deal: luxury handbags 95% off. Order now before the sale ends!", 1),
    ("Your Netflix payment failed. Update your billing details here to avoid suspension.", 1),
    ("Work from your phone and earn $300 a day. Join thousands already making money!", 1),
    ("Your phone has a virus! Install this cleaner app immediately to remove it.", 1),
    ("Claim 500 free followers on Instagram now. No password needed, just click!", 1),
    ("Your Amazon order could not be delivered. Confirm your address and pay the fee.", 1),
    ("Act fast! Your credit card has been charged $999. Call this number to cancel.", 1),
    # --- ham ---
    ("Hi, can we move tomorrow's meeting to 10am? Let me know if that works for you.", 0),
    ("Please find attached the quarterly report. Let me know if you have questions.", 0),
    ("Happy birthday! Hope you have a wonderful day with your family.", 0),
    ("Don't forget to pick up milk and bread on your way home from work.", 0),
    ("The project deadline has been extended to Friday. Please update your tasks.", 0),
    ("Thanks for your help yesterday, I really appreciate it. See you on Monday.", 0),
    ("Can you send me the slides from today's presentation when you get a chance?", 0),
    ("Lunch is at 1pm in the cafeteria. Bring your laptop if you want to keep working.", 0),
    ("Your order has been shipped and will arrive on Thursday. Tracking number inside.", 0),
    ("Reminder: parent-teacher meeting is scheduled for next Tuesday at 4pm.", 0),
    ("I finished reading the book you recommended. It was really good, let's discuss it.", 0),
    ("The dentist appointment is confirmed for 9am tomorrow. Please arrive 15 minutes early.", 0),
    ("Could you review my draft and leave comments by Wednesday? Thanks a lot.", 0),
    ("The train to Lahore leaves at 7:30am from platform 3. Don't be late.", 0),
    ("Your electricity bill for this month is ready. You can pay it online or at the bank.", 0),
    ("Great job on the presentation today! The whole team was impressed.", 0),
    ("Let's plan the weekend trip. I was thinking of the mountains if the weather is good.", 0),
    ("The library book you borrowed is due back on Friday. You can renew it online.", 0),
    ("Please confirm your attendance for the workshop by replying to this email.", 0),
    ("Mom called and said dinner is ready. Come home when you finish studying.", 0),
    ("Please send the homework before 5pm today. The teacher asked for it by email.", 0),
    ("Please send me the meeting notes when you are done writing them up.", 0),
    ("Can you send the photos from the trip? I want to show them to my parents.", 0),
    ("The exam timetable is on the notice board. Check it before you leave today.", 0),
    ("I will be home late today, there is extra practice after class. Don't wait up.", 0),
    ("Your library card has been renewed for another year. No action is needed.", 0),
    ("The bus leaves the campus at 8am sharp. Please be at the gate by 7:45.", 0),
    ("Thanks for lending me your notes. I will return them after the exam.", 0),
    ("The football match starts at 4pm on Saturday. Bring water and your kit.", 0),
    ("Could you pick up my parcel from the post office on your way back?", 0),
]

LABELS = {0: "ham", 1: "spam"}


def load_data():
    """Return (texts, labels) from the built-in dataset."""
    texts = [text for text, _ in DATASET]
    labels = [label for _, label in DATASET]
    return texts, labels


def build_model():
    """Return an untrained TF-IDF + Naive Bayes pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", lowercase=True)),
        ("clf", MultinomialNB()),
    ])


def train(texts=None, labels=None, test_size=0.25, random_state=42):
    """Train on part of the data, evaluate on the rest.

    Returns (model, metrics dict). The model is trained on the training
    split only, so the metrics are an honest held-out estimate.
    """
    if texts is None or labels is None:
        texts, labels = load_data()
    if not texts:
        raise ValueError("No training data provided.")
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state,
        stratify=labels,
    )
    model = build_model()
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "report": classification_report(
            y_test, predictions, target_names=["ham", "spam"], zero_division=0
        ),
        "test_size": len(y_test),
    }
    return model, metrics


def train_full():
    """Train on the whole dataset (best model for real use)."""
    texts, labels = load_data()
    model = build_model()
    model.fit(texts, labels)
    return model


def classify(model, text):
    """Classify one message. Returns (label, probability_of_spam)."""
    if not text or not text.strip():
        raise ValueError("Message must not be empty.")
    proba = model.predict_proba([text])[0]
    label = int(model.predict([text])[0])
    return label, float(proba[1])


def demo():
    model, metrics = train()
    print(f"Trained on {len(DATASET) - metrics['test_size']} messages, "
          f"tested on {metrics['test_size']}.")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(metrics["report"])

    full = train_full()
    samples = [
        "Congratulations, you won a free cruise! Click here to claim now!",
        "Can we reschedule the meeting to Friday morning?",
        "Your account is locked, verify your password immediately.",
        "Please send the homework before 5pm today.",
    ]
    print("Sample classifications (model trained on all data):")
    for sample in samples:
        label, prob = classify(full, sample)
        print(f"  [{LABELS[label]:>4} {prob:5.1%} spam] {sample}")


def interactive(model):
    print("Spam classifier — type a message, get spam/ham (empty line quits).")
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not text.strip():
            print("Bye!")
            break
        label, prob = classify(model, text)
        print(f"  -> {LABELS[label].upper()} (spam probability: {prob:.1%})")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Spam Email Classifier — TF-IDF + Naive Bayes."
    )
    parser.add_argument("message", nargs="?", help="Message to classify.")
    parser.add_argument("--demo", action="store_true",
                        help="Train, evaluate and classify sample messages.")
    parser.add_argument("--interactive", action="store_true",
                        help="Classify messages interactively.")
    args = parser.parse_args(argv)

    if args.demo:
        demo()
        return 0
    if args.interactive:
        interactive(train_full())
        return 0
    if args.message:
        model = train_full()
        label, prob = classify(model, args.message)
        print(f"{LABELS[label].upper()} (spam probability: {prob:.1%})")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
