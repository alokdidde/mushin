"""Free check: frozen Qwen3.5-0.8B vision features (mean-pooled, scene+wrist) + logistic regression,
500 training-lab and 400 unseen-lab DROID samples, at 256 and 512 px."""
import json, random, sys, time, numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from PIL import Image
from transformers import AutoModel, AutoProcessor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
D="/home/user/data/real/"
torch.set_num_threads(4)
info={json.loads(l)["episode_id"]:json.loads(l) for l in open(D+"analysis.jsonl")}
recs=[json.loads(l) for l in open(D+"records.jsonl")]
rng=random.Random(0)
sel={}
for q in ("outcome","holding"):
    rs=[r for r in recs if r["faults"]["question"]==q]
    tr=[r for r in rs if info[r["episode_id"]]["split"]=="train"]; te=[r for r in rs if info[r["episode_id"]]["split"]=="test"]
    sel[q]=(rng.sample(tr,500),rng.sample(te,400))
proc=AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B").image_processor
full=AutoModel.from_pretrained("Qwen/Qwen3.5-0.8B",dtype=torch.float32)
m=getattr(full,"model",full); vis=m.visual.eval()
def emb(img):
    out=proc(images=[img],return_tensors="pt")
    with torch.no_grad():
        h=vis(out["pixel_values"],grid_thw=out["image_grid_thw"])
    h=getattr(h,"pooler_output",h) if not torch.is_tensor(h) else h
    return h.float().mean(0).numpy()
res={}
for size in (256,512):
    for q,(tr,te) in sel.items():
        t=time.time()
        def X(rs): return np.stack([np.concatenate([emb(Image.open(D+r["frames"][v]).convert("RGB").resize((size,size),Image.BICUBIC)) for v in ("scene","wrist")]) for r in rs])
        Xtr,Xte=X(tr),X(te)
        ytr=[r["labels"]["choice"] for r in tr]; yte=[r["labels"]["choice"] for r in te]
        clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=3000,C=0.01)).fit(Xtr,ytr)
        acc=float(np.mean(clf.predict(Xte)==np.array(yte)))
        pos=[i for i,c in enumerate(clf.classes_) if "succeeded" in c or "closed" in c][0]
        auc=roc_auc_score([("succeeded" in y or "closed" in y) for y in yte],clf.predict_proba(Xte)[:,pos])
        res[f"{q}@{size}"]={"accuracy":round(acc,3),"auroc":round(auc,3),"s":round(time.time()-t)}
        print(res, flush=True)
json.dump(res,open("/home/user/data/probe_size.json","w"),indent=1)
