import os, sys, csv, glob, gc, time
sys.path.insert(0, "/workspace/BiomedParse_v2")
os.chdir("/workspace/BiomedParse_v2")
import numpy as np, torch, torch.nn.functional as F, nibabel as nib
import hydra
from hydra import compose
from hydra.core.global_hydra import GlobalHydra
from scipy.ndimage import distance_transform_edt, binary_erosion
from utils import process_input, process_output, slice_nms

POD_ID    = int(os.environ.get("POD_ID", "0"))
N_PODS    = int(os.environ.get("N_PODS", "1"))
LIMIT     = int(os.environ.get("LIMIT", "0"))
PROMPT    = os.environ.get("PROMPT", "stroke lesion")
THRS      = [float(t) for t in os.environ.get("THRS", "0.2,0.3,0.4,0.5").split(",")]
CKPT      = "/workspace/weights/biomedparse_v2.ckpt"
DATA_ROOT = "/workspace/Data"
FOLD_MAP  = "/workspace/Data/site_fold_map.csv"
OUT_CSV   = f"/workspace/bp2_sweep_pod{POD_ID}.csv"
SIZE      = 512

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GlobalHydra.instance().clear()
hydra.initialize(config_path="configs", version_base=None, job_name="bp2_sweep")
cfg = compose(config_name="evaluate_biomedparse")
model = hydra.utils.instantiate(cfg.model, _convert_="object")
model.load_pretrained(CKPT)
model.to(device).eval()
print(f"POD {POD_ID}/{N_PODS} BiomedParseV2 ready | device={device} THRS={THRS} "
      f"PROMPT='{PROMPT}' -> {OUT_CSV}", flush=True)


def postprocess(mo, oe, threshold=0.5, do_nms=True):
    if do_nms and mo.shape[0] > 1:
        return slice_nms(mo.sigmoid(), oe.sigmoid(),
                         iou_threshold=0.5, score_threshold=threshold)
    return (mo.sigmoid()) * (oe.sigmoid() > threshold).int().unsqueeze(-1).unsqueeze(-1)


def prep_volume(t1):
    nz = t1[t1 > 0]
    if nz.size == 0: return None
    lo, hi = np.percentile(nz, 0.5), np.percentile(nz, 99.5)
    v = np.clip(t1, lo, hi)
    return (v - v.min()) / (v.max() - v.min() + 1e-8) * 255.0


def dice(p, g):
    p, g = p > 0, g > 0
    den = p.sum() + g.sum()
    return 2 * np.logical_and(p, g).sum() / den if den > 0 else 0.0


def surface(m):
    if m.sum() == 0: return m.astype(bool)
    return m.astype(bool) & ~binary_erosion(m)


def hd95(pred, gt, spacing=1.0):
    pred, gt = pred.astype(bool), gt.astype(bool)
    ps, gs = pred.sum(), gt.sum()
    if ps == 0 and gs == 0: return 0.0
    if ps == 0 or gs == 0: return float(np.sqrt(np.sum(np.array(gt.shape) ** 2)) * spacing)
    psf, gsf = surface(pred), surface(gt)
    dg = distance_transform_edt(~gsf) * spacing; dp = distance_transform_edt(~psf) * spacing
    return float(np.percentile(np.concatenate([dg[psf], dp[gsf]]), 95))


site_fold = {}
with open(FOLD_MAP) as f:
    for r in csv.DictReader(f): site_fold[r["site"]] = int(r["fold"])

def discover():
    subs = []
    for site in sorted(os.listdir(DATA_ROOT)):
        sd = os.path.join(DATA_ROOT, site)
        if not os.path.isdir(sd) or site not in site_fold: continue
        for sub in sorted(os.listdir(sd)):
            anat = os.path.join(sd, sub, "ses-1", "anat")
            if not os.path.isdir(anat): continue
            t1 = glob.glob(f"{anat}/*_desc-brainnorm_T1w.nii.gz")
            mk = glob.glob(f"{anat}/*_label-lesion_desc-T1lesion_mask.nii.gz")
            if t1 and mk: subs.append((sub, site, site_fold[site], t1[0], mk[0]))
    return subs

all_subs = discover()
chunk = all_subs[POD_ID::N_PODS]
if LIMIT: chunk = chunk[:LIMIT]
print(f"POD {POD_ID}/{N_PODS}: {len(chunk)} subjects of {len(all_subs)} total", flush=True)

hdr = ["subject", "site", "fold", "lesion_voxels", "n_slices"]
for t in THRS:
    hdr += [f"dice_{t}", f"hd95_{t}", f"dice_full_{t}"]
hdr += ["secs", "status"]

already = set()
if os.path.exists(OUT_CSV):
    with open(OUT_CSV) as f: already = {r["subject"] for r in csv.DictReader(f)}
write_header = not os.path.exists(OUT_CSV)

with open(OUT_CSV, "a", newline="") as f:
    w = csv.writer(f)
    if write_header: w.writerow(hdr)
    for i, (sub, site, fold, t1p, mkp) in enumerate(chunk):
        if sub in already: continue
        blank = [""] * (3 * len(THRS))
        t0 = time.time()
        try:
            if os.path.getsize(mkp) == 0 or os.path.getsize(t1p) == 0:
                w.writerow([sub,site,fold,"",""]+blank+["","SKIP_EMPTY"]); f.flush(); continue
            t1i, mki = nib.load(t1p), nib.load(mkp)
            if t1i.shape != mki.shape or not np.allclose(t1i.affine, mki.affine):
                w.writerow([sub,site,fold,"",""]+blank+["","SKIP_MISMATCH"]); f.flush(); continue
            t1v = t1i.get_fdata(); gt = mki.get_fdata() > 0
            if gt.sum() == 0:
                w.writerow([sub,site,fold,"",""]+blank+["","SKIP_NOLESION"]); f.flush(); continue
            vol = prep_volume(t1v)
            if vol is None:
                w.writerow([sub,site,fold,"",""]+blank+["","SKIP_BLANK"]); f.flush(); continue

            imgs, pad_width, padded_size, valid_axis = process_input(vol, SIZE)
            imgs = imgs.to(device).int()
            with torch.no_grad():
                out = model({"image": imgs.unsqueeze(0), "text": [PROMPT]},
                            mode="eval", slice_batch_size=4)
            mp = out["predictions"]["pred_gmasks"]
            mp = F.interpolate(mp, size=(SIZE, SIZE), mode="bicubic",
                               align_corners=False, antialias=True)
            oe = out["predictions"]["object_existence"]

            lesion_z = gt.sum(axis=(0, 1)) > 0        # lesion-bearing slices
            row = [sub, site, fold, int(gt.sum()), int(lesion_z.sum())]
            for t in THRS:
                m = postprocess(mp.clone(), oe.clone(), threshold=t)
                m = (m.max(dim=0)[0] > 0.5).int() if m.dim() == 4 else (m > 0.5).int()
                pred_full = np.asarray(process_output(m, pad_width, padded_size, valid_axis)) > 0
                if pred_full.shape != gt.shape:
                    row += ["", "", ""]; continue
                pred_les = pred_full.copy()
                pred_les[:, :, ~lesion_z] = False      # restrict to lesion-bearing slices
                row += [round(float(dice(pred_les, gt)), 4),
                        round(float(hd95(pred_les, gt)), 2),
                        round(float(dice(pred_full, gt)), 4)]
            secs = round(time.time() - t0, 1)
            w.writerow(row + [secs, "OK"]); f.flush()
            summ = "  ".join(f"{t}:{row[5 + 3*j]}" for j, t in enumerate(THRS))
            print(f"POD{POD_ID} [{i+1}/{len(chunk)}] {sub}: {summ} ({secs}s)", flush=True)
            del imgs, out, mp, oe; gc.collect(); torch.cuda.empty_cache()
        except Exception as e:
            w.writerow([sub,site,fold,"",""]+blank+["",f"ERR:{e}"]); f.flush()
            print(f"POD{POD_ID} [ERR] {sub}: {e}", flush=True)
            gc.collect(); torch.cuda.empty_cache()
print(f"POD {POD_ID} DONE", flush=True)
