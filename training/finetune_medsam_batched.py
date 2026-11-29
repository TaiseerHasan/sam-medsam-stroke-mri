import os, time, random
import numpy as np, torch
from torch.utils.data import Dataset, DataLoader
from segment_anything import sam_model_registry

DEVICE="cuda"
EPOCHS=int(os.environ.get("EPOCHS","40"))
LR=float(os.environ.get("LR","1e-4"))
BS=int(os.environ.get("BS","8"))
NW=int(os.environ.get("NW","4"))
CKPT="/workspace/weights/sam_medsam/medsam_vit_b.pth"
CACHE="/workspace/fine_tuning/cache"
OUT="/workspace/fine_tuning"
TAG=os.environ.get("TAG",f"lr{LR}")
BEST=f"{OUT}/medsam_decoder_best_{TAG}.pth"

def manifest(split):
    d=os.path.join(CACHE,split)
    with open(os.path.join(d,"manifest.txt")) as f:
        return [os.path.join(d,l.strip()) for l in f if l.strip()]

class SliceDS(Dataset):
    def __init__(self,files): self.files=files
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        d=np.load(self.files[i])
        img=torch.from_numpy(d["img"]).permute(2,0,1).float()   # 3,1024,1024
        box=torch.from_numpy(d["box"]).float()                  # 4
        gt =torch.from_numpy(d["gt"]).float().unsqueeze(0)      # 1,256,256
        return img,box,gt

train_ds=SliceDS(manifest("train")); val_ds=SliceDS(manifest("val"))
train_dl=DataLoader(train_ds,batch_size=BS,shuffle=True,num_workers=NW,pin_memory=True,drop_last=False)
val_dl=DataLoader(val_ds,batch_size=BS,shuffle=False,num_workers=NW,pin_memory=True)
print(f"train slices: {len(train_ds)}  val slices: {len(val_ds)}  BS={BS} NW={NW}",flush=True)

model=sam_model_registry["vit_b"](checkpoint=CKPT).to(DEVICE)
for p in model.image_encoder.parameters():  p.requires_grad=False
for p in model.prompt_encoder.parameters(): p.requires_grad=False
for p in model.mask_decoder.parameters():   p.requires_grad=True
n_tr=sum(p.numel() for p in model.parameters() if p.requires_grad)
n_all=sum(p.numel() for p in model.parameters())
print(f"Trainable: {n_tr:,}/{n_all:,} ({100*n_tr/n_all:.1f}%) LR={LR} TAG={TAG}",flush=True)

opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=LR,weight_decay=1e-4)
bce=torch.nn.BCEWithLogitsLoss()
def dice_loss(logits,gt):
    p=torch.sigmoid(logits); inter=(p*gt).sum((1,2,3)); den=p.sum((1,2,3))+gt.sum((1,2,3))
    return (1-(2*inter+1)/(den+1)).mean()

def forward_batch(img,box):
    img=img.to(DEVICE,non_blocking=True)
    box=box.to(DEVICE,non_blocking=True)
    with torch.no_grad():
        emb=model.image_encoder(img)               # B,256,64,64
    outs=[]
    pe=model.prompt_encoder.get_dense_pe()
    for i in range(emb.shape[0]):
        with torch.no_grad():
            sp,dn=model.prompt_encoder(points=None,boxes=box[i:i+1].unsqueeze(1),masks=None)
        lg,_=model.mask_decoder(image_embeddings=emb[i:i+1],
            image_pe=pe,sparse_prompt_embeddings=sp,dense_prompt_embeddings=dn,multimask_output=False)
        outs.append(lg)
    return torch.cat(outs,dim=0)  # B,1,256,256

@torch.no_grad()
def val_dice():
    model.eval(); ds=[]
    for img,box,gt in val_dl:
        logits=forward_batch(img,box)
        pred=(torch.sigmoid(logits).cpu()>0.5).float()
        for b in range(pred.shape[0]):
            p=pred[b,0].numpy().astype(np.uint8); g=gt[b,0].numpy().astype(np.uint8)
            inter=np.logical_and(p,g).sum(); den=p.sum()+g.sum()
            ds.append(2*inter/den if den>0 else 0.0)
    model.train(); return float(np.mean(ds)) if ds else 0.0

best=-1.0; patience=6; since=0; model.train()
for ep in range(EPOCHS):
    t0=time.time(); run=0.0; n=0
    for img,box,gt in train_dl:
        gt=gt.to(DEVICE,non_blocking=True)
        logits=forward_batch(img,box)
        loss=bce(logits,gt)+dice_loss(logits,gt)
        opt.zero_grad(); loss.backward(); opt.step()
        run+=loss.item(); n+=1
    vd=val_dice()
    print(f"epoch {ep+1}/{EPOCHS} train_loss={run/max(n,1):.4f} val_dice={vd:.4f} ({time.time()-t0:.0f}s)",flush=True)
    if vd>best:
        best=vd; since=0; torch.save(model.mask_decoder.state_dict(),BEST)
        print(f"  saved best (val_dice={vd:.4f}) -> {BEST}",flush=True)
    else:
        since+=1
        if since>=patience:
            print(f"  early stop: no val improvement in {patience} epochs",flush=True); break
print(f"DONE {TAG}. best val_dice={best:.4f}",flush=True)
