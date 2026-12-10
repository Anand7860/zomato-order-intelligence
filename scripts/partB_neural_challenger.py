from pathlib import Path
import random
import copy
import json
import hashlib
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TARGET = 'cancelled'
BATCH_SIZE = 256
DEVICE = torch.device('cpu')

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)

def prepare_datasets():
    train = pd.read_csv(ROOT / 'data/train.csv')
    test = pd.read_csv(ROOT / 'data/test.csv')
    assert len(train) == 9568 and len(test) == 2392
    assert set(train.order_id).isdisjoint(set(test.order_id))
    assert set(train[TARGET].unique()) == set(test[TARGET].unique()) == {0, 1}
    fit_data, val_data = train_test_split(train, test_size=0.2, random_state=SEED, stratify=train[TARGET])
    fit_data = fit_data.reset_index(drop=True)
    val_data = val_data.reset_index(drop=True)
    assert set(fit_data.order_id).isdisjoint(set(val_data.order_id))
    pipeline = joblib.load(ROOT / 'models/cancel_pipeline.joblib')
    preprocessing = pipeline[:-1]
    print('\nREUSED PREPROCESSING STEPS')
    for name, transformer in preprocessing.steps:
        print(name, type(transformer).__name__)
    generator = torch.Generator().manual_seed(SEED)
    loaders = []
    input_dim = 0
    print('\nDATASET PREPARATION')
    for name, frame in [('Training', fit_data), ('Validation', val_data), ('Testing', test)]:
        X = np.asarray(preprocessing.transform(frame), dtype=np.float32)
        y = frame[TARGET].to_numpy(dtype=np.float32).reshape(-1, 1)
        assert X.ndim == 2 and len(X) == len(y)
        assert np.isfinite(X).all() and np.isfinite(y).all()
        if name == 'Training':
            input_dim = X.shape[1]
        assert X.shape[1] == input_dim
        dataset = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=name == 'Training', generator=generator if name == 'Training' else None, num_workers=0)
        loaders.append(loader)
        print(f'{name}: X={X.shape}, y={y.shape}, cancelled={int(y.sum())}, rate={y.mean():.6f}, batches={len(loader)}')
    negatives = int((fit_data[TARGET] == 0).sum())
    positives = int((fit_data[TARGET] == 1).sum())
    assert positives > 0
    pos_weight = negatives / positives
    print(f'Positive class weight: {pos_weight:.6f}')
    batch_X, batch_y = next(iter(loaders[0]))
    assert batch_X.dtype == batch_y.dtype == torch.float32
    print('First batch:', batch_X.shape, batch_y.shape)
    generator.manual_seed(SEED)
    print('STEP 2 COMPLETED SUCCESSFULLY')
    return dict(pipeline=pipeline, fit_loader=loaders[0], val_loader=loaders[1], test_loader=loaders[2], input_dim=input_dim, pos_weight=pos_weight, fit_data=fit_data, val_data=val_data, test_data=test)

class CancelMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_dim, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 1))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, mode='fan_in', nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm1d):
                if layer.weight is not None:
                    nn.init.ones_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

def verify_architecture(model: CancelMLP, input_dim: int):
    print('\nNEURAL NETWORK ARCHITECTURE')
    print(model)
    manual = (input_dim * 64 + 64) + 2 * 64 + (64 * 32 + 32) + 2 * 32 + (32 + 1)
    actual = sum(p.numel() for p in model.parameters() if p.requires_grad)
    for name, p in model.named_parameters():
        print(name, tuple(p.shape), p.numel())
    print('Manual parameter count:', manual)
    print('PyTorch parameter count:', actual)
    assert manual == actual
    print('Parameter count assertion: PASSED')
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(5, input_dim, device=DEVICE))
        probabilities = torch.sigmoid(logits)
    assert logits.shape == (5, 1)
    assert torch.isfinite(logits).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    print('Forward pass shape:', logits.shape)
    print('Forward pass assertion: PASSED')
    model.train()
    print('TASK 17 COMPLETED SUCCESSFULLY')

def evaluate(model, loader, criterion):
    model.eval()
    logits_list, labels_list = [], []
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            total_loss += criterion(logits, y).item() * len(y)
            count += len(y)
            logits_list.append(logits.cpu())
            labels_list.append(y.cpu())
    logits = torch.cat(logits_list)
    labels = torch.cat(labels_list).numpy().ravel()
    probabilities = torch.sigmoid(logits).numpy().ravel()
    ap = float(average_precision_score(labels, probabilities))
    return total_loss / count, ap, logits


def train_model(model, data):
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([data['pos_weight']], dtype=torch.float32, device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    best_ap = -float('inf')
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    print('\nNEURAL NETWORK TRAINING')
    print('Epoch | Train loss | Val loss | Val PR-AUC | LR used | Next LR')
    for epoch in range(1, 61):
        model.train()
        total_loss = 0.0
        count = 0
        lr_used = float(optimizer.param_groups[0]['lr'])
        for X, y in data['fit_loader']:
            X, y = X.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)
            count += len(y)
        val_loss, ap, _ = evaluate(model, data['val_loader'], criterion)
        assert np.isfinite(val_loss) and np.isfinite(ap)
        scheduler.step(ap)
        next_lr = float(optimizer.param_groups[0]['lr'])
        history.append(dict(epoch=epoch, train_loss=total_loss/count, val_loss=val_loss, val_pr_auc=ap, learning_rate=lr_used, next_learning_rate=next_lr))
        print(f'{epoch:3d} | {total_loss/count:.6f} | {val_loss:.6f} | {ap:.6f} | {lr_used:.8f} | {next_lr:.8f}')
        if ap > best_ap:
            best_ap, best_epoch = ap, epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 8:
            print(f'Early stopping triggered at epoch {epoch}')
            break
    else:
        print('Maximum epoch cap reached')
    model.load_state_dict(best_state)
    _, restored_ap, before = evaluate(model, data['val_loader'], criterion)
    assert abs(restored_ap - best_ap) < 1e-9
    path = ROOT / 'models/cancel_mlp.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    fresh = CancelMLP(data['input_dim']).to(DEVICE)
    fresh.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    _, _, after = evaluate(fresh, data['val_loader'], criterion)
    torch.testing.assert_close(before, after, atol=1e-6, rtol=0)
    assert 0 < path.stat().st_size < 25_000_000
    frame = pd.DataFrame(history)
    reports = ROOT / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    frame.to_csv(reports / 'neural_training_history.csv', index=False)
    lines = ['# Part B — Neural Network Challenger', '', '## Tasks 17–20', '', f"Input features: {data['input_dim']}; trainable parameters: {sum(p.numel() for p in model.parameters())}.", 'Architecture: Linear 64, BatchNorm, ReLU, Linear 32, BatchNorm, ReLU, Linear 1; He initialisation.', f"Weighted BCEWithLogitsLoss; positive weight {data['pos_weight']:.6f}; Adam; batch size 256; seed 42; CPU.", 'Reused Stage 2 fitted preprocessing. Validation features contributed to its fitting statistics; test data did not.', '', '| Epoch | Training loss | Validation loss | Validation PR-AUC | LR used | Next LR |', '|---:|---:|---:|---:|---:|---:|']
    for row in history:
        lines.append(f"| {row['epoch']} | {row['train_loss']:.6f} | {row['val_loss']:.6f} | {row['val_pr_auc']:.6f} | {row['learning_rate']:.8f} | {row['next_learning_rate']:.8f} |")
    lines += ['', f'Best epoch: {best_epoch}; validation PR-AUC: {best_ap:.6f}.', f'Stopped at epoch {len(history)}; reason: {"early stopping" if stale >= 8 else "epoch cap"}.', f'Checkpoint size: {path.stat().st_size} bytes. Reload logits assertion passed (absolute tolerance 1e-6).', '', f"Manual parameter count: 64 × {data['input_dim']} + 2369 = {64*data['input_dim']+2369}; PyTorch count: {sum(p.numel() for p in model.parameters())}; assertion passed.", '', 'Task 21 pending.']
    (reports / 'partB_neural_challenger.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('Best epoch:', best_epoch)
    print(f'Best validation PR-AUC: {best_ap:.6f}')
    print('Checkpoint bytes:', path.stat().st_size)
    print('Maximum reload logit difference:', (before-after).abs().max().item())
    print('Checkpoint reload assertion: PASSED')
    print('TASKS 18 THROUGH 20 COMPLETED SUCCESSFULLY')
    return fresh, history

def policy_metrics(y, scores, threshold):
    flags = (scores >= threshold).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, flags, labels=[0, 1]).ravel())
    return dict(threshold=float(threshold), PR_AUC=float(average_precision_score(y, scores)),
                precision=float(precision_score(y, flags, zero_division=0)),
                recall=float(recall_score(y, flags, zero_division=0)),
                TN=tn, FP=fp, FN=fn, TP=tp,
                cost_per_1000=(120*fn+15*fp)/len(y)*1000)


def compare_models(model, data):
    print('\nTASK 21 — VALIDATION THRESHOLD OPTIMISATION')
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([data['pos_weight']], dtype=torch.float32))
    _, _, val_logits = evaluate(model, data['val_loader'], criterion)
    val_scores = torch.sigmoid(val_logits).numpy().ravel()
    y_val = data['val_data'][TARGET].to_numpy()
    sweep = pd.DataFrame([policy_metrics(y_val, val_scores, i/100) for i in range(5, 96)])
    assert len(sweep) == 91
    ranked = sweep.sort_values(['cost_per_1000', 'threshold'])
    threshold = float(ranked.iloc[0]['threshold'])
    print(ranked.head(5).to_string(index=False))
    print('Selected neural threshold:', threshold)
    reports = ROOT / 'reports'
    sweep.to_csv(reports / 'neural_threshold_sweep.csv', index=False)
    config = dict(threshold=threshold, selection_method='minimum validation cost; ties lower threshold',
                  validation_cost_per_1000=float(ranked.iloc[0]['cost_per_1000']),
                  false_negative_cost=120, false_positive_cost=15, input_dim=int(data['input_dim']),
                  preprocessing_sha256=hashlib.sha256((ROOT/'models/cancel_pipeline.joblib').read_bytes()).hexdigest())
    (ROOT/'models/cancel_mlp_threshold.json').write_text(json.dumps(config, indent=2)+'\n')
    # Test evaluation only after the neural threshold is fixed.
    _, _, test_logits = evaluate(model, data['test_loader'], criterion)
    neural_scores = torch.sigmoid(test_logits).numpy().ravel()
    test = data['test_data']
    y = test[TARGET].to_numpy()
    classical_scores = np.asarray(data['pipeline'].predict_proba(test))[:, 1]
    classical_threshold = float(json.loads((ROOT/'models/cancel_threshold.json').read_text())['threshold'])
    classical = policy_metrics(y, classical_scores, classical_threshold)
    neural = policy_metrics(y, neural_scores, threshold)
    comparison = pd.DataFrame([dict(model='Logistic Regression', **classical), dict(model='Neural MLP', **neural)])
    comparison.to_csv(reports/'neural_model_comparison.csv', index=False)
    print('\nFINAL TEST COMPARISON')
    print(comparison.to_string(index=False))
    # Conservative deployment recommendation, not a new test-tuned model selection.
    recommendation = (f"Retain Logistic Regression as the established serving model. Its test PR-AUC is {classical['PR_AUC']:.6f} versus {neural['PR_AUC']:.6f} for the MLP, and its estimated cost per 1,000 orders is INR {classical['cost_per_1000']:.2f} versus INR {neural['cost_per_1000']:.2f}. Logistic Regression is easier to interpret and deploy. " +
        ("The MLP has lower observed cost; validate that benefit on a fresh prospective sample before replacing the incumbent. " if neural['cost_per_1000'] < classical['cost_per_1000'] else "The MLP does not reduce observed operating cost. ") +
        "Both models use synthetic data; weighted neural scores are not independently calibrated. The comparison is descriptive, not a basis for further test-set tuning.")
    assert len(recommendation.split()) <= 150
    path = reports/'partB_neural_challenger.md'
    original = path.read_text().split("## Task 21", 1)[0].rstrip()
    original = original.removesuffix("Task 21 pending.").rstrip()
    lines = [original, '', '## Task 21 — Model comparison', '',
             'Neural threshold selected on validation predictions only; classical threshold retained from training OOF. Costs: FN INR 120, FP INR 15. Ties choose lower threshold.', '',
             f"Neural threshold: {threshold:.2f}; validation cost per 1000: {config['validation_cost_per_1000']:.2f}.", '',
             '| Model | Threshold | PR-AUC | Recall | Precision | Cost per 1000 (INR) |', '|---|---:|---:|---:|---:|---:|']
    for name, m in [('Logistic Regression', classical), ('Neural MLP', neural)]:
        lines.append(f"| {name} | {m['threshold']:.2f} | {m['PR_AUC']:.6f} | {m['recall']:.6f} | {m['precision']:.6f} | {m['cost_per_1000']:.2f} |")
    lines += ['', '### Recommendation', '', recommendation, '', 'All Tasks 17–21 completed successfully.']
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print('\nRECOMMENDATION:', recommendation)
    print('TASK 21 COMPLETED SUCCESSFULLY')


def main():
    set_seed()
    print('ZOMATO PYTORCH NEURAL NETWORK CHALLENGER')
    print('PyTorch:', torch.__version__, 'Device:', DEVICE)
    data = prepare_datasets()
    model = CancelMLP(data['input_dim']).to(DEVICE)
    verify_architecture(model, data['input_dim'])
    best_model, _ = train_model(model, data)
    compare_models(best_model, data)
    print('TASKS 17 THROUGH 21 COMPLETED SUCCESSFULLY')

if __name__ == '__main__':
    main()
