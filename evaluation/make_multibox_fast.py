import sys, re, shutil
src = sys.argv[1]; dst = sys.argv[2]
shutil.copy(src, dst)
s = open(dst).read(); a = s

a = a.replace("from scipy.ndimage import distance_transform_edt, binary_erosion",
              "from scipy.ndimage import distance_transform_edt, binary_erosion, label as _cc")

a = a.replace("def volumetric(",
'''def get_boxes_from_mask(ms, orig_shape, box_size=1024, padding=5):
    lab, n = _cc(ms > 0, structure=np.ones((3,3), int))
    H, W = orig_shape
    sx, sy = box_size/W, box_size/H
    out = []
    for k in range(1, n+1):
        ys, xs = np.where(lab == k)
        if len(xs) == 0: continue
        x0, x1 = max(0, xs.min()-padding), min(W, xs.max()+padding)
        y0, y1 = max(0, ys.min()-padding), min(H, ys.max()+padding)
        out.append(np.array([x0*sx, y0*sy, x1*sx, y1*sy]))
    return out
@torch.no_grad()
def infer_boxes(pre, boxes, oh, ow):
    img = torch.tensor(pre).float().permute(2,0,1).unsqueeze(0).to(DEVICE)
    emb = medsam.image_encoder(img)
    B = len(boxes)
    bt = torch.tensor(np.stack(boxes), dtype=torch.float, device=DEVICE).unsqueeze(1)
    sp, dn = medsam.prompt_encoder(points=None, boxes=bt, masks=None)
    logits, _ = medsam.mask_decoder(image_embeddings=emb.expand(B,-1,-1,-1),
        image_pe=medsam.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sp, dense_prompt_embeddings=dn, multimask_output=False)
    prob = F.interpolate(torch.sigmoid(logits), size=(oh,ow), mode="bilinear", align_corners=False)
    return (prob.squeeze(1).cpu().numpy() > 0.5).any(axis=0).astype(np.uint8)
def volumetric(''')

a = a.replace('''        box=get_box_from_mask(msT, msT.shape)
        if box is None: continue
        pv[:,:,z]=medsam_infer(pre,box,msT.shape[0],msT.shape[1]).T''',
'''        boxes=get_boxes_from_mask(msT, msT.shape)
        if not boxes: continue
        pv[:,:,z]=infer_boxes(pre,boxes,msT.shape[0],msT.shape[1]).T''')

a = re.sub(r'OUT_CSV\s*=\s*f?"[^"]*"',
           'OUT_CSV   = f"' + sys.argv[3] + '_pod{POD_ID}.csv"', a)
open(dst,'w').write(a)
print(("OK  " if a != s else "NO CHANGE  ") + dst)
