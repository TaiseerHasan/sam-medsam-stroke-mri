import os, csv, glob, time
import nibabel as nib, numpy as np, torch
import torch.nn.functional as F
from skimage.transform import resize
from scipy.ndimage import distance_transform_edt, binary_erosion
from segment_anything import sam_model_registry

DEVICE  = "cuda"
MEDSAM_CKPT = "/workspace/weights/sam_medsam/sam_vit_b_01ec64.pth"
FT_DECODER  = os.environ.get("FT_DECODER", "/workspace/fine_tuning/sam_decoder_best_sam_lr0.0001.pth")
DATA_ROOT   = "/workspace/Data"
FOLD_MAP    = "/workspace/Data/site_fold_map.csv"
SPLIT_CSV   = "/workspace/Data/subject_site_index.csv"
SPLIT       = os.environ.get("SPLIT", "test")
OUT_CSV     = f"/workspace/samvitb_finetuned_{SPLIT}.csv"

medsam = sam_model_registry["vit_b"](checkpoint=MEDSAM_CKPT).to(DEVICE).eval()

# ---- swap in fine-tuned decoder (only mask_decoder weights differ) ----
sd = torch.load(FT_DECODER, map_location=DEVICE)
missing, unexpected = medsam.mask_decoder.load_state_dict(sd, strict=True)
medsam.eval()
print(f"Loaded fine-tuned decoder: {FT_DECODER}", flush=True)

# ---- test-subject set ----
test_subjects = set()
with open(SPLIT_CSV) as f:
    for r in csv.DictReader(f):
        if r["split"].strip().lower() == SPLIT:
            test_subjects.add(r["subject"].strip())
print(f"Test subjects in split CSV: {len(test_subjects)}", flush=True)

def load_subject(t1_path, mask_path):
    for p in (t1_path, mask_path):
        if not os.path.exists(p) or os.path.getsize(p) == 0: return None
    try:
        t1i, mki = nib.load(t1_path), nib.load(mask_path)
        t1, mask = t1i.get_fdata(), mki.get_fdata()
    except Exception: return None
    if t1.shape != mask.shape or not np.allclose(t1i.affine, mki.affine): return None
    return t1, mask

def preprocess_slice(sl, model="medsam"):
    nz = sl[sl > 0]
    if nz.size == 0: return None
    lo, hi = np.percentile(nz, 0.5), np.percentile(nz, 99.5)
    sl = np.clip(sl, lo, hi)
    sl = (sl - sl.min()) / np.clip(sl.max()-sl.min(), 1e-8, None) * 255.0
    sl = np.stack([sl]*3, axis=-1)
    sl = resize(sl, (1024,1024,3), order=3, preserve_range=True, anti_aliasing=True)
    if model == "medsam": sl = sl/255.0
    else:
        mean=np.array([123.675,116.28,103.53]); std=np.array([58.395,57.12,57.375])
        sl=(sl-mean)/std
    return sl.astype(np.float32)

def get_box_from_mask(ms, orig_shape, box_size=1024, padding=5):
    ys, xs = np.where(ms > 0)
    if len(xs) == 0: return None
    H, W = orig_shape
    x0,x1 = max(0,xs.min()-padding), min(W,xs.max()+padding)
    y0,y1 = max(0,ys.min()-padding), min(H,ys.max()+padding)
    sx,sy = box_size/W, box_size/H
    return np.array([x0*sx,y0*sy,x1*sx,y1*sy])

@torch.no_grad()
def medsam_infer(pre, box, oh, ow):
    img = torch.tensor(pre).float().permute(2,0,1).unsqueeze(0).to(DEVICE)
    emb = medsam.image_encoder(img)
    bt = torch.tensor(box, dtype=torch.float, device=DEVICE).reshape(1,1,4)
    sp, dn = medsam.prompt_encoder(points=None, boxes=bt, masks=None)
    logits,_ = medsam.mask_decoder(image_embeddings=emb,
        image_pe=medsam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sp, dense_prompt_embeddings=dn, multimask_output=False)
    prob = torch.sigmoid(logits)
    prob = F.interpolate(prob, size=(oh,ow), mode="bilinear", align_corners=False)
    return (prob.squeeze().cpu().numpy() > 0.5).astype(np.uint8)

def dice(p,g):
    inter=np.logical_and(p,g).sum(); den=p.sum()+g.sum()
    return 2*inter/den if den>0 else 0.0

def surface(m):
    if m.sum()==0: return m.astype(bool)
    return m.astype(bool) & ~binary_erosion(m)

def hd95(pred,gt,spacing=1.0):
    pred,gt=pred.astype(bool),gt.astype(bool)
    ps,gs=pred.sum(),gt.sum()
    if ps==0 and gs==0: return 0.0
    if ps==0 or gs==0: return float(np.sqrt(np.sum(np.array(gt.shape)**2))*spacing)
    psf,gsf=surface(pred),surface(gt)
    dg=distance_transform_edt(~gsf)*spacing; dp=distance_transform_edt(~psf)*spacing
    return float(np.percentile(np.concatenate([dg[psf],dp[gsf]]),95))

def volumetric(t1v,mkv,model="medsam"):
    pv=np.zeros_like(mkv,dtype=np.uint8)
    zs=np.where(mkv.sum(axis=(0,1))>0)[0]
    for z in zs:
        pre=preprocess_slice(t1v[:,:,z].T,model=model)
        if pre is None: continue
        msT=mkv[:,:,z].T
        box=get_box_from_mask(msT, msT.shape)
        if box is None: continue
        pv[:,:,z]=medsam_infer(pre,box,msT.shape[0],msT.shape[1]).T
    return dice(pv,mkv), pv, len(zs)

# ---- discovery (test subjects only) ----
site_fold={}
with open(FOLD_MAP) as f:
    for r in csv.DictReader(f): site_fold[r["site"]]=int(r["fold"])

def discover():
    subs=[]
    for site in sorted(os.listdir(DATA_ROOT)):
        sd_=os.path.join(DATA_ROOT,site)
        if not os.path.isdir(sd_) or site not in site_fold: continue
        for sub in sorted(os.listdir(sd_)):
            if sub not in test_subjects: continue
            anat=os.path.join(sd_,sub,"ses-1","anat")
            if not os.path.isdir(anat): continue
            t1=glob.glob(f"{anat}/*_desc-brainnorm_T1w.nii.gz")
            mk=glob.glob(f"{anat}/*_label-lesion_desc-T1lesion_mask.nii.gz")
            if t1 and mk: subs.append((sub,site,site_fold[site],t1[0],mk[0]))
    return subs

all_subs = discover()
print(f"Discovered {len(all_subs)} test subjects on disk", flush=True)

already=set()
if os.path.exists(OUT_CSV):
    with open(OUT_CSV) as f: already={r["subject"] for r in csv.DictReader(f)}
write_header = not os.path.exists(OUT_CSV)
with open(OUT_CSV,"a",newline="") as f:
    w=csv.writer(f)
    if write_header: w.writerow(["subject","site","fold","dice","hd95","tp","fp","fn","lesion_voxels","n_slices","status"])
    for i,(sub,site,fold,t1p,mkp) in enumerate(all_subs):
        if sub in already: continue
        t0=time.time()
        loaded=load_subject(t1p,mkp)
        if loaded is None:
            w.writerow([sub,site,fold,"","","","","SKIP_LOAD"]); f.flush(); continue
        t1v,mkv=loaded
        try:
            d,pv,ns=volumetric(t1v,mkv,"sam"); h=hd95(pv,mkv); lv=int(mkv.sum())
            _p=pv.astype(bool); _g=mkv.astype(bool)
            tp=int((_p&_g).sum()); fp=int((_p&~_g).sum()); fn=int((~_p&_g).sum())
            w.writerow([sub,site,fold,round(d,4),round(h,2),tp,fp,fn,lv,ns,"OK"]); f.flush()
            print(f"[{i+1}/{len(all_subs)}] {sub}: Dice={d:.3f} HD95={h:.1f} ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            w.writerow([sub,site,fold,"","","","",f"ERR:{e}"]); f.flush()
            print(f"[ERR] {sub}: {e}", flush=True)
print("DONE finetuned test eval", flush=True)
