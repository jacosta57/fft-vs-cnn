"""
cnn.py — Train a small CNN on raw RGB images for AI-generated image detection.

USAGE:
    python cnn.py --features features.npz --epochs 30 --batch_size 64 --lr 0.001

Expects .npz from preprocess.py with X_rgb_*, y_* arrays.
Uses PyTorch. Runs on GPU if available, otherwise CPU.
"""

import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


class SmallCNN(nn.Module):
    """
    4-layer CNN for 64x64 RGB binary classification.
    Conv(3→32) → Conv(32→64) → Conv(64→128) → Conv(128→128) → FC(512→1)
    """
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 64x64x3 → 32x32x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 2: 32x32x32 → 16x16x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 3: 16x16x64 → 8x8x128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            # Block 4: 8x8x128 → 4x4x128
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x.squeeze(1)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    """Convert numpy arrays to DataLoader. X is NxHxWx3 uint8, y is N int."""
    # HWC uint8 → CHW float32 normalized to [0,1]
    X_tensor = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    y_tensor = torch.from_numpy(y).float()
    return DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=batch_size,
                      shuffle=shuffle, num_workers=0, pin_memory=True)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
        preds = (torch.sigmoid(logits) >= 0.5).long()
        correct += (preds == y_batch.long()).sum().item()
        total += len(y_batch)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        total_loss += loss.item() * len(y_batch)
        preds = (torch.sigmoid(logits) >= 0.5).long()
        correct += (preds == y_batch.long()).sum().item()
        total += len(y_batch)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().long().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, default="features.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Load data ---
    print("Loading data...")
    data = np.load(args.features)
    train_loader = make_loader(data["X_rgb_train"], data["y_train"], args.batch_size, shuffle=True)
    val_loader = make_loader(data["X_rgb_val"], data["y_val"], args.batch_size, shuffle=False)
    test_loader = make_loader(data["X_rgb_test"], data["y_test"], args.batch_size, shuffle=False)
    print(f"  Train: {len(data['y_train'])}, Val: {len(data['y_val'])}, Test: {len(data['y_test'])}")

    # --- Model ---
    model = SmallCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)

    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {param_count:,}")

    # --- Training loop ---
    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    print(f"\nTraining for up to {args.epochs} epochs (patience={args.patience})...\n")
    print(f"  {'Epoch':>5s}  {'TrainLoss':>10s}  {'TrainAcc':>9s}  {'ValLoss':>10s}  {'ValAcc':>9s}")
    print(f"  {'-'*48}")

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        print(f"  {epoch:>5d}  {train_loss:>10.4f}  {train_acc:>9.4f}  {val_loss:>10.4f}  {val_acc:>9.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\n  Early stopping at epoch {epoch}")
                break

    train_time = time.time() - t_start
    print(f"\n  Total training time: {train_time:.1f}s")

    # --- Evaluate best model on test set ---
    model.load_state_dict(best_state)
    model.to(device)
    test_loss, test_acc, y_pred, y_true = evaluate_loader(model, test_loader, criterion, device)

    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{'='*50}")
    print(f"  CNN Test Results")
    print(f"{'='*50}")
    print(f"  Accuracy:  {test_acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-score:  {f1:.4f}")
    print(f"  Confusion matrix:")
    print(f"    TN={cm[0,0]:5d}  FP={cm[0,1]:5d}")
    print(f"    FN={cm[1,0]:5d}  TP={cm[1,1]:5d}")

    # --- Save model ---
    torch.save(best_state, "cnn_best.pt")
    print(f"\nModel saved to cnn_best.pt")


if __name__ == "__main__":
    main()