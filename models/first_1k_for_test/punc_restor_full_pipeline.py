import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import re
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import optuna

from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForTokenClassification,
    Trainer,
    TrainingArguments
)

from datasets import Dataset, DatasetDict

import os
os.environ["WANDB_DISABLED"] = "true"

############################################
# DEFINE VARIABLES
############################################
DATA_PATH = "../../data/TR_ABS.csv"
LABEL_MAP = {"O":0, "COMMA":1, "PERIOD":2, "QUESTION":3}
REVERSE_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}
N_TRIAL_OPTUNA = 2
TEST_SIZE = 0.2
VAL_SIZE = 0.1

OUTPUT_LOGS_DIR = "./run_logs"
MODELS_SAVE_DIR = "./saved_models"
PREDICTIONS_DIR = "./predictions"
VISUALS_DIR = "./visuals"

os.makedirs(MODELS_SAVE_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_DIR, exist_ok=True)
os.makedirs(VISUALS_DIR, exist_ok=True)

############################################
# 1. LOAD DATA
############################################

df = pd.read_csv(DATA_PATH, 
    encoding="utf-8", 
    header=None, 
    names=["text"], 
    on_bad_lines="skip", 
    low_memory=False,
    nrows=1000)

df = df.dropna()

############################################
# 2. CLEAN TEXT
############################################

# This removes:
# - leading/trailing spaces
# - multiple spaces -> single space
# - keeps punctuation intact

def clean_text(text):
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


############################################
# 3. CREATE DATAFRAME
############################################

df["text"] = df["text"].apply(clean_text)
df = df[df["text"].str.len() > 30]
texts = df["text"].tolist()

print("Total samples:", {len(texts)})

############################################
# 4. LABEL CREATION
############################################

def extract_labels(text):
    tokens = text.split()
    clean_tokens, labels = [], []

    for tok in tokens:
        if tok.endswith(","):
            clean_tokens.append(tok[:-1])
            labels.append("COMMA")
        elif tok.endswith("."):
            clean_tokens.append(tok[:-1])
            labels.append("PERIOD")
        elif tok.endswith("?"):
            clean_tokens.append(tok[:-1])
            labels.append("QUESTION")
        else:
            clean_tokens.append(tok)
            labels.append("O")

    return clean_tokens, labels

processed = []
for t in df["text"]:
    tokens, labels = extract_labels(t)
    processed.append({"tokens":tokens, "labels":labels})
    
total_samples = len(processed)
total_words = sum(len(row["tokens"]) for row in processed)
total_punctuations = sum(1 for row in processed for l in row["labels"] if l != "O")
   
############################################
# 5. VISUALIZATION - LABEL DISTRIBUTION
############################################

all_labels = [l for row in processed for l in row["labels"]]
plt.figure(figsize=(8, 5))
sns.countplot(x=all_labels, hue=all_labels, palette="viridis", legend=False) 
plt.title("Overall Label Distribution")
plt.xlabel("Labels")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, "label_distribution.png"))
plt.close()

############################################
# 6. TOKENIZATION
############################################

def tokenize_dataset(data, tokenizer):
    def align(example):
        tokenized = tokenizer(example["tokens"], is_split_into_words=True,
                              truncation=True, padding='max_length', max_length=128)

        word_ids = tokenized.word_ids()
        labels = []
        prev = None

        for idx in word_ids:
            if idx is None:
                labels.append(-100)
            elif idx != prev:
                labels.append(LABEL_MAP[example["labels"][idx]])
            else:
                labels.append(-100)
            prev = idx

        tokenized["labels"] = labels
        return tokenized

    ds = Dataset.from_list(data)
    ds = ds.map(align)
    
    train_test_split = ds.train_test_split(test_size=(TEST_SIZE + VAL_SIZE), seed=42)
    corrected_test_ratio= TEST_SIZE / (TEST_SIZE + VAL_SIZE)
    val_test_split = train_test_split["test"].train_test_split(test_size=corrected_test_ratio, seed=42)
    
    return DatasetDict({
        "train": train_test_split["train"],
        "validation": val_test_split["train"],
        "test": val_test_split["test"]
    })

temp_tokenizer = AutoTokenizer.from_pretrained("dbmdz/bert-base-turkish-cased")
dataset_splits = tokenize_dataset(processed, temp_tokenizer)

def get_label_counts(dataset_split):
    counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for labels in dataset_split["labels"]:
        for l in labels:
            if l in counts:
                counts[l] += 1
    return counts
    
train_label_counts = get_label_counts(dataset_splits["train"])
val_label_counts = get_label_counts(dataset_splits["validation"])
test_label_counts = get_label_counts(dataset_splits["test"])

def format_counts(counts_dict):
    return f"O: {counts_dict[0]} | COMMA: {counts_dict[1]} | PERIOD: {counts_dict[2]} | QUESTION: {counts_dict[3]}"


train_count = len(dataset_splits["train"])
val_count = len(dataset_splits["validation"])
test_count = len(dataset_splits["test"])

stats_content = f"""DATASET STATISTICS
-------------------------
Total Samples: {total_samples}
Total Words: {total_words}
Total Punctuation Marks: {total_punctuations}

DATASET SPLITS & LABEL DISTRIBUTION
-------------------------
Train Set Samples: {train_count}
Train Labels -> {format_counts(train_label_counts)}

Validation Set Samples: {val_count}
Validation Labels -> {format_counts(val_label_counts)}

Test Set Samples: {test_count}
Test Labels -> {format_counts(test_label_counts)}
"""

with open("dataset_statistics.txt", "w", encoding="utf-8") as f:
    f.write(stats_content)

print("Dataset statistics have been successfully exported to 'dataset_statistics.txt'.")

############################################
# 7. METRICS
############################################

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    true_labels, true_preds = [], []
    for p, l in zip(preds, labels):
        for pi, li in zip(p, l):
            if li != -100:
                true_labels.append(li)
                true_preds.append(pi)

    return {
        "accuracy": accuracy_score(true_labels, true_preds),
        "precision": precision_score(true_labels, true_preds, average="weighted", zero_division=0),
        "recall": recall_score(true_labels, true_preds, average="weighted", zero_division=0),
        "f1": f1_score(true_labels, true_preds, average="weighted", zero_division=0)
    }

############################################
# 8. CUSTOM MODELS (ADVANCED ARCHITECTURES)
############################################

# --- Model 1: SPT-TR (Gated Transformer) ---
class SPT_TR(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.gate = nn.Linear(hidden, 1)
        self.punct = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        g = torch.sigmoid(self.gate(h))
        h = h * g
        logits = self.punct(h)
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        return {"loss": loss, "logits": logits}

# --- Model 2: BERT + BiLSTM ---
class BERT_BiLSTM(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.lstm = nn.LSTM(hidden, hidden//2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h, _ = self.lstm(h)
        logits = self.fc(h)
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        return {"loss": loss, "logits": logits}

# --- Model 3: BERT + CNN ---
class BERT_CNN(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.fc = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = h.permute(0,2,1)
        h = self.conv(h).permute(0,2,1)
        logits = self.fc(h)
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        return {"loss": loss, "logits": logits}

# --- Model 4: BERT + Transformer Encoder ---
class BERT_Transformer(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=8)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.transformer(h)
        logits = self.fc(h)
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        return {"loss": loss, "logits": logits}
        
# --- Model 5: BERT + CNN + LSTM (Hybrid) ---
class BERT_CNN_LSTM(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
        self.lstm = nn.LSTM(hidden, hidden//2, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.conv(h.permute(0,2,1)).permute(0,2,1)
        h, _ = self.lstm(h)
        logits = self.fc(h)
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        return {"loss": loss, "logits": logits}
        
# --- Model 6: FNet-style Encoder (Fourier Transform based) ---
class FNetLayer(nn.Module):
    def forward(self, x):
        return torch.fft.fft(torch.fft.fft(x, dim=-1), dim=-2).real

class BERT_FNET(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.fnet = FNetLayer()
        self.fc = nn.Linear(hidden, num_labels)

    def forward(self, input_ids, attention_mask, labels=None):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        h = self.fnet(h)
        logits = self.fc(h)
        loss = None
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), labels.view(-1))
        return {"loss": loss, "logits": logits}


############################################
# 9. HUGGINGFACE MODELS (EXTENDED LIST)
############################################

MODELS = [
    "dbmdz/bert-base-turkish-cased",
    "bert-base-multilingual-cased",
    "xlm-roberta-base",
    "distilbert-base-multilingual-cased",
    "google/electra-base-discriminator",
    "microsoft/deberta-v3-base",
    "albert-base-v2",
    "bert-base-uncased"
]

############################################
# 10. MODEL REGISTRY
############################################

CUSTOM_MODELS = {
    "SPT_TR": SPT_TR,
    "BERT_BiLSTM": BERT_BiLSTM,
    "BERT_CNN": BERT_CNN,
    "BERT_Transformer": BERT_Transformer,
    "BERT_CNN_LSTM": BERT_CNN_LSTM,
    "BERT_FNET": BERT_FNET
}

############################################
# 11. TRAIN LOOP
############################################

results = []
all_hyperparameters = {}

f_inf = open("Running_Inf.txt","w")
f_inf.close()

for m in MODELS + list(CUSTOM_MODELS.keys()):
    print(f"--- Initiating Training and Evaluation for: {m} ---")
    f_inf = open("Running_Inf.txt", "a")
    f_inf.write(m + "\n")
    f_inf.close()

    is_custom = m in CUSTOM_MODELS
    base_model = "dbmdz/bert-base-turkish-cased"
    safe_model_name = m.replace("/", "_")

    def build_model():
        if is_custom:
            return CUSTOM_MODELS[m](base_model, len(LABEL_MAP))
        else:
            return AutoModelForTokenClassification.from_pretrained(m, num_labels=len(LABEL_MAP))

    study = optuna.create_study(direction="maximize")

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 5e-5, log=True)
        batch = trial.suggest_categorical("batch", [16, 32])
        epochs = trial.suggest_int("epochs", 2, 6)
        weight_decay = trial.suggest_float("weight_decay", 0.0, 0.1)
        warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.2)

        tokenizer = AutoTokenizer.from_pretrained(base_model if is_custom else m)
        dataset = tokenize_dataset(processed, tokenizer)

        model = build_model()

        args = TrainingArguments(
            output_dir=OUTPUT_LOGS_DIR,
            learning_rate=lr,
            per_device_train_batch_size=batch,
            num_train_epochs=epochs,
            weight_decay=weight_decay,
            warmup_ratio=warmup_ratio,
            evaluation_strategy="epoch",
            save_strategy="no", 
            report_to="none",
            overwrite_output_dir=True,
            fp16=torch.cuda.is_available()
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
            tokenizer=tokenizer,
            compute_metrics=compute_metrics
        )
        
        trainer.train()
        metrics = trainer.evaluate()
        return metrics["eval_f1"]
   
    study.optimize(objective, n_trials=N_TRIAL_OPTUNA)
    
    best = study.best_params
    
    all_hyperparameters[m] = best
    
    with open("best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(all_hyperparameters, f, indent=4)
    
    tokenizer = AutoTokenizer.from_pretrained(base_model if is_custom else m)
    dataset = tokenize_dataset(processed, tokenizer)
    
    model = build_model()
    
    args = TrainingArguments(
        output_dir=OUTPUT_LOGS_DIR,
        learning_rate=best["lr"],
        per_device_train_batch_size=best["batch"],
        num_train_epochs=best["epochs"],
        weight_decay=best["weight_decay"],
        warmup_ratio=best["warmup_ratio"],
        evaluation_strategy="epoch",
        save_strategy="no",
        report_to="none",
        overwrite_output_dir=True,
        fp16=torch.cuda.is_available()
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )
    
    trainer.train()
    
    metrics = trainer.evaluate(dataset["test"], metric_key_prefix="test")
    results.append({"model": m, **metrics})
    
    model_save_path = os.path.join(MODELS_SAVE_DIR, safe_model_name)
    trainer.save_model(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    
    predictions, labels, _ = trainer.predict(dataset["test"])
    preds_argmax = np.argmax(predictions, axis=-1)

    model_predictions = []
    test_data_tokens = dataset["test"]["tokens"]
    
    y_true_flat = []
    y_pred_flat = []

    for i, (pred, label) in enumerate(zip(preds_argmax, labels)):
        valid_indices = [idx for idx, val in enumerate(label) if val != -100]
        
        true_labels_str = [REVERSE_LABEL_MAP[label[idx]] for idx in valid_indices]
        pred_labels_str = [REVERSE_LABEL_MAP[pred[idx]] for idx in valid_indices]
        
        y_true_flat.extend(true_labels_str)
        y_pred_flat.extend(pred_labels_str)
        
        if len(true_labels_str) == len(test_data_tokens[i]):
             model_predictions.append({
                 "tokens": test_data_tokens[i],
                 "true_labels": true_labels_str,
                 "predicted_labels": pred_labels_str
             })

    with open(os.path.join(PREDICTIONS_DIR, f"{safe_model_name}_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(model_predictions, f, ensure_ascii=False, indent=4)
        
    labels_order = ["O", "COMMA", "PERIOD", "QUESTION"]
    cm = confusion_matrix(y_true_flat, y_pred_flat, labels=labels_order)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_order, yticklabels=labels_order)
    plt.title(f"Confusion Matrix\nModel: {m}", fontsize=14, fontweight="bold")
    plt.xlabel("Predicted Labels", fontsize=12)
    plt.ylabel("True Labels", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, f"confusion_matrix_{safe_model_name}.png"), dpi=300)
    plt.close()

with open("best_hyperparameters.json", "w", encoding="utf-8") as f:
    json.dump(all_hyperparameters, f, indent=4)   
    
############################################
# 12. SAVE & VISUALIZE
############################################

results_df = pd.DataFrame(results)
results_df.to_csv("all_models_results.csv", index=False) 

metrics_names = ["test_accuracy", "test_precision", "test_recall", "test_f1"]
clean_metrics_names = ["Accuracy", "Precision", "Recall", "F1 Score"]
angles = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False).tolist()
angles += angles[:1]

for _, row in results_df.iterrows():
    values = [row[m] for m in metrics_names]
    values += values[:1]

    plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)
    ax.plot(angles, values, linewidth=2)
    ax.fill(angles, values, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(clean_metrics_names)
    plt.title(f"Performance: {row['model']}", pad=20)
    
    safe_model_name = row["model"].replace("/", "_")
    plt.tight_layout()
    plt.savefig(os.path.join(VISUALS_DIR, f"radar_individual_{safe_model_name}.png"))
    plt.close()
    
# 12.B COMBINED Radar Chart (All models in one)
plt.figure(figsize=(10, 8))
ax = plt.subplot(111, polar=True)
for _, row in results_df.iterrows():
    values = [row[m] for m in metrics_names]
    values += values[:1]
    ax.plot(angles, values, linewidth=2, label=row["model"])
    ax.fill(angles, values, alpha=0.05) # Very light fill to avoid messy overlap

ax.set_xticks(angles[:-1])
ax.set_xticklabels(clean_metrics_names)
plt.title("Combined Model Performance (Radar Chart)", pad=20, fontsize=16, fontweight='bold')
plt.legend(loc='upper right', bbox_to_anchor=(1.4, 1.1))
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, "radar_combined_all_models.png"), dpi=300)
plt.close()

# 12.C Model Comparison - F1 Score Barchart
plt.figure(figsize=(12, 6))
sns.barplot(x="test_f1", y="model", data=results_df.sort_values("test_f1", ascending=False), palette="Blues_r", hue="model", legend=False)
plt.title("Model Comparison by F1 Score", fontsize=16, fontweight='bold')
plt.xlabel("F1 Score", fontsize=12)
plt.ylabel("Models", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, "models_f1_comparison_barchart.png"), dpi=300)
plt.close()

# 12.D Grouped Bar Chart for ALL Metrics
# Melting the dataframe to make it suitable for a grouped bar chart
melted_df = results_df.melt(id_vars=["model"], value_vars=metrics_names, var_name="Metric", value_name="Score")
melted_df["Metric"] = melted_df["Metric"].str.replace("test_", "").str.title() 

plt.figure(figsize=(16, 8))
sns.barplot(x="model", y="Score", hue="Metric", data=melted_df, palette="muted")
plt.title("Comprehensive Metric Comparison Across All Models", fontsize=18, fontweight='bold')
plt.xlabel("Models", fontsize=14)
plt.ylabel("Scores", fontsize=14)
plt.xticks(rotation=45, ha="right")
plt.legend(title="Metrics", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(os.path.join(VISUALS_DIR, "grouped_barchart_all_metrics.png"), dpi=300)
plt.close()

best_model = results_df.sort_values("test_f1", ascending=False).iloc[0]

print("\n================ RESULTS ================")
print("✅ All hyperparameters saved to 'best_hyperparameters.json'.")
print("✅ Dataset and label distribution statistics saved to 'dataset_statistics.txt'.")
print("✅ Trained models and tokenizers saved in the './saved_models' directory.")
print("✅ Individual model predictions saved in the './predictions' directory.")
print("✅ All powerful visualizations saved in the './visuals' directory.")
print("✅ Full metric results saved to 'all_models_results.csv'.")
print("=========================================")
print(f"🏆 Best Model: {best_model['model']} with an F1 Score of {best_model['test_f1']:.4f}")
print("PIPELINE EXECUTION COMPLETE 🚀")
