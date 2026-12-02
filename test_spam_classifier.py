"""Tests for the Spam Email Classifier (Day 14)."""

import subprocess
import sys
import unittest

from spam_classifier import (
    DATASET,
    build_model,
    classify,
    load_data,
    train,
    train_full,
)


class TestDataset(unittest.TestCase):
    def test_dataset_is_balanced_and_labelled(self):
        texts, labels = load_data()
        self.assertEqual(len(texts), len(DATASET))
        self.assertEqual(len(texts), 60)
        self.assertEqual(sum(labels), 30)  # 30 spam, 30 ham
        self.assertTrue(all(t.strip() for t in texts))
        self.assertTrue(all(l in (0, 1) for l in labels))

    def test_train_rejects_empty_data(self):
        with self.assertRaises(ValueError):
            train([], [])


class TestModel(unittest.TestCase):
    def setUp(self):
        self.model = train_full()

    def test_obvious_spam_is_spam(self):
        label, prob = classify(
            self.model, "Congratulations! You won a free iPhone, click here to claim!")
        self.assertEqual(label, 1)
        self.assertGreater(prob, 0.5)

    def test_lottery_scam_is_spam(self):
        label, _ = classify(
            self.model, "You won the lottery, send your bank details now.")
        self.assertEqual(label, 1)

    def test_plain_work_email_is_ham(self):
        label, prob = classify(
            self.model, "Can we move tomorrow's meeting to 10am?")
        self.assertEqual(label, 0)
        self.assertLess(prob, 0.5)

    def test_birthday_message_is_ham(self):
        label, _ = classify(self.model, "Happy birthday! Have a great day!")
        self.assertEqual(label, 0)

    def test_empty_message_raises(self):
        with self.assertRaises(ValueError):
            classify(self.model, "   ")

    def test_probability_is_in_range(self):
        _, prob = classify(self.model, "Hello, how are you?")
        self.assertGreaterEqual(prob, 0.0)
        self.assertLessEqual(prob, 1.0)

    def test_held_out_accuracy_is_reasonable(self):
        _, metrics = train()
        # Small dataset, but a working pipeline should beat chance clearly.
        self.assertGreaterEqual(metrics["accuracy"], 0.8)
        self.assertEqual(metrics["test_size"], 15)

    def test_pipeline_has_tfidf_and_naive_bayes(self):
        model = build_model()
        self.assertIn("tfidf", model.named_steps)
        self.assertIn("clf", model.named_steps)


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "spam_classifier.py", *args],
            capture_output=True, text=True, timeout=120,
        )

    def test_cli_classifies_spam_message(self):
        result = self.run_cli("You won a free prize, click here now!")
        self.assertEqual(result.returncode, 0)
        self.assertIn("SPAM", result.stdout)

    def test_cli_classifies_ham_message(self):
        result = self.run_cli("Can we move the meeting to Friday?")
        self.assertEqual(result.returncode, 0)
        self.assertIn("HAM", result.stdout)

    def test_cli_demo_reports_accuracy(self):
        result = self.run_cli("--demo")
        self.assertEqual(result.returncode, 0)
        self.assertIn("Accuracy:", result.stdout)
        self.assertIn("Sample classifications", result.stdout)

    def test_cli_no_args_shows_help(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0)
        self.assertIn("usage:", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
