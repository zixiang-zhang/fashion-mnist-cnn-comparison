import time, copy, torch
import torch.nn as nn

def train_one(model, train_loader, val_loader, epochs=8, lr=0.001, device="cpu", patience=4):
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, best_state, bad = 0.0, None, 0
    start = time.time()
    for epoch in range(epochs):
        model.train(); tl=ta=tn=0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
            tl += loss.item()*len(y); ta += (model(x).argmax(1)==y).sum().item() if False else 0; tn += len(y)
        # recompute train acc cheaply via last pass is skipped; use eval loop for train subset accuracy
        tr_loss, tr_acc = evaluate_loss_acc(model, train_loader, crit, device, max_batches=50)
        va_loss, va_acc = evaluate_loss_acc(model, val_loader, crit, device)
        history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss); history["val_acc"].append(va_acc)
        print(f"  epoch {epoch+1}/{epochs} train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} val_loss={va_loss:.4f} val_acc={va_acc:.4f}", flush=True)
        if va_acc > best_acc:
            best_acc, best_state, bad = va_acc, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print(f"  early stopping at epoch {epoch+1}"); break
    elapsed = time.time()-start
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, elapsed, best_acc

@torch.no_grad()
def evaluate_loss_acc(model, loader, crit, device="cpu", max_batches=None):
    model.eval(); tl=correct=n=0
    for i,(x,y) in enumerate(loader):
        if max_batches and i>=max_batches: break
        x,y = x.to(device), y.to(device)
        out = model(x); tl += crit(out,y).item()*len(y)
        correct += (out.argmax(1)==y).sum().item(); n += len(y)
    return tl/max(n,1), correct/max(n,1)
