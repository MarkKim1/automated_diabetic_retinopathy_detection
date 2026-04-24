"""
Training loop and evaluation utilities for DR classification.
"""

import time
import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    cohen_kappa_score, roc_auc_score
)


def compute_class_weights(labels, num_classes=5):
    """Compute inverse-frequency class weights for imbalanced data."""
    counts = np.bincount(labels, minlength=num_classes)
    total = len(labels)
    weights = total / (num_classes * counts.astype(float))
    return torch.FloatTensor(weights)


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch. Returns average loss and accuracy."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, dataloader, criterion, device):
    """Evaluate model. Returns loss, accuracy, all predictions, and all labels."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    total = len(all_labels)
    epoch_loss = running_loss / total
    epoch_acc = accuracy_score(all_labels, all_preds)

    return epoch_loss, epoch_acc, np.array(all_preds), np.array(all_labels), np.array(all_probs)


def train_model(model, train_loader, val_loader, criterion, optimizer,
                scheduler, device, num_epochs=20, patience=5):
    """
    Full training loop with early stopping.
    Returns trained model, training history.
    """
    best_model_wts = copy.deepcopy(model.state_dict())
    best_kappa = -1.0
    epochs_no_improve = 0

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_kappa': []
    }

    for epoch in range(num_epochs):
        start = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        val_loss, val_acc, val_preds, val_labels, _ = evaluate(
            model, val_loader, criterion, device
        )

        val_kappa = cohen_kappa_score(val_labels, val_preds, weights='quadratic')

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_kappa)
            else:
                scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_kappa'].append(val_kappa)

        elapsed = time.time() - start
        lr = optimizer.param_groups[0]['lr']
        print(f"Epoch {epoch+1:3d}/{num_epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} Kappa: {val_kappa:.4f} | "
              f"LR: {lr:.2e} | {elapsed:.1f}s")

        if val_kappa > best_kappa:
            best_kappa = val_kappa
            best_model_wts = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1} (patience={patience})")
            break

    print(f"\nBest Val Kappa: {best_kappa:.4f}")
    model.load_state_dict(best_model_wts)
    return model, history


def full_evaluation(model, dataloader, device, class_names):
    """
    Comprehensive evaluation: accuracy, kappa, classification report, confusion matrix.
    """
    criterion = nn.CrossEntropyLoss()
    _, acc, preds, labels, probs = evaluate(model, dataloader, criterion, device)

    kappa = cohen_kappa_score(labels, preds, weights='quadratic')

    report = classification_report(
        labels, preds, target_names=class_names, output_dict=True
    )
    report_str = classification_report(
        labels, preds, target_names=class_names
    )

    cm = confusion_matrix(labels, preds)

    # ROC-AUC (one-vs-rest)
    try:
        auc = roc_auc_score(labels, probs, multi_class='ovr', average='weighted')
    except ValueError:
        auc = None

    results = {
        'accuracy': acc,
        'quadratic_weighted_kappa': kappa,
        'roc_auc': auc,
        'classification_report': report,
        'classification_report_str': report_str,
        'confusion_matrix': cm,
        'predictions': preds,
        'labels': labels,
        'probabilities': probs,
    }
    return results
