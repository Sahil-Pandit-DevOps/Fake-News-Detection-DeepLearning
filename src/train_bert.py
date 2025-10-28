# src/train_bert.py
"""
Fine-tune BERT using HuggingFace Trainer API.
Supports a local CSV with columns 'text' and 'label'. Splits into train/test automatically.
Requires a GPU for reasonable speed.
"""
import argparse
import numpy as np
from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import os


def compute_metrics(pred):
    labels = pred.label_ids
    preds = np.argmax(pred.predictions, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def prepare_dataset_from_csv(csv_path, text_col="text", label_col="label", test_size=0.2, val_size=0.1, seed=42):
    # load csv into a datasets.Dataset and split
    raw = load_dataset("csv", data_files={"full": csv_path})["full"]
    # normalize column names if necessary
    if text_col not in raw.column_names:
        raise ValueError(f"text_col '{text_col}' not found in CSV columns: {raw.column_names}")
    if label_col not in raw.column_names:
        raise ValueError(f"label_col '{label_col}' not found in CSV columns: {raw.column_names}")

    # Quick label normalization to 0/1
    def norm_label(example):
        x = str(example[label_col]).strip().lower()
        if x in ("fake", "1", "true", "yes"):
            return {"label": 1}
        if x in ("real", "0", "false", "no"):
            return {"label": 0}
        try:
            return {"label": int(x)}
        except Exception:
            return {"label": 0}

    raw = raw.map(norm_label)

    # split: train / temp
    ds = raw.train_test_split(test_size=(test_size + val_size), seed=seed, stratify_by_column="label")
    # split temp into val/test
    rel_val = val_size / (test_size + val_size)
    temp = ds["test"].train_test_split(test_size=(1 - rel_val), seed=seed, stratify_by_column="label")
    dataset = DatasetDict(
        {
            "train": ds["train"],
            "validation": temp["train"],
            "test": temp["test"],
        }
    )
    return dataset


def tokenize_function(examples, tokenizer, text_col="text", max_length=256):
    return tokenizer(examples[text_col], padding="max_length", truncation=True, max_length=max_length)


def main(csv_path, model_name="bert-base-uncased", output_dir="./bert_output", epochs=3, per_device_batch_size=8, lr=2e-5, max_length=256):
    dataset = prepare_dataset_from_csv(csv_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    tokenized = dataset.map(lambda x: tokenize_function(x, tokenizer, text_col="text", max_length=max_length), batched=True)
    tokenized = tokenized.remove_columns([c for c in tokenized["train"].column_names if c not in ("input_ids", "attention_mask", "label", "text")])
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=epochs,
        per_device_train_batch_size=per_device_batch_size,
        per_device_eval_batch_size=per_device_batch_size,
        learning_rate=lr,
        logging_steps=100,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        push_to_hub=False,
        fp16=torch.cuda.is_available() if "torch" in globals() else False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_results = trainer.evaluate(tokenized["test"])
    print("Test eval results:", eval_results)

    # Save model & tokenizer
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved fine-tuned model to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", help="Path to CSV with 'text' and 'label' columns")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--output_dir", default="./bert_output")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=256)
    args = parser.parse_args()

    # lazy import torch for fp16 check
    try:
        import torch  # noqa: F401
    except Exception:
        pass

    main(
        csv_path=args.csv_path,
        model_name=args.model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        per_device_batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
    )
