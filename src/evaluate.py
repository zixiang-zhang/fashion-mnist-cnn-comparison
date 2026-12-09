import torch, numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

@torch.no_grad()
def evaluate(model, loader, device="cpu"):
    model.eval(); ys=[]; ps=[]
    for x,y in loader:
        ps.extend(model(x.to(device)).argmax(1).cpu().numpy()); ys.extend(y.numpy())
    ys=np.array(ys); ps=np.array(ps)
    acc=accuracy_score(ys,ps)
    p,r,f1,_=precision_recall_fscore_support(ys,ps,average="macro",zero_division=0)
    per_class=[]
    for c in range(10):
        m=ys==c; per_class.append(float((ps[m]==c).mean()) if m.sum() else 0.0)
    cm=confusion_matrix(ys,ps).tolist()
    return {"accuracy":float(acc),"precision_macro":float(p),"recall_macro":float(r),"f1_macro":float(f1),
            "per_class_accuracy":per_class,"confusion_matrix":cm}, ys, ps
