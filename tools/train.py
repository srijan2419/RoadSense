"""Run the verified RoadSense notebook on the complete BDD100K segmentation archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import random
import threading
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
NB_HASH = "c3a9f372f35f0f7a3159886d90deda8ac1b371b5664eae01fb5e707727445bf7"
DATA_HASH = "ca29c1a143749139da4c357290784ad4cefaf12ae4d2e586d14e71776085884d"
parser = argparse.ArgumentParser()
parser.add_argument("archive", type=Path)
parser.add_argument("run", type=Path)
parser.add_argument("--epochs", type=int, default=6)
parser.add_argument("--workers", type=int, default=6)
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()
archive = args.archive.resolve()
run = args.run.resolve()
run.mkdir(exist_ok=True, parents=True)
if (run / "last.pt").exists() and not args.resume:
    raise SystemExit("Choose a new run or use --resume.")
with archive.open("rb") as f:
    if file_digest(f, "sha256").hexdigest() != DATA_HASH:
        raise SystemExit("Unexpected BDD100K archive hash.")
raw = (ROOT / "CaseStudy2_Traffic_Signs_Signals.ipynb").read_bytes()
if sha256(raw).hexdigest() != NB_HASH:
    raise SystemExit("Notebook changed. Review cells before executing.")
cells = json.loads(raw)["cells"]

def cell(i):
    return "".join(cells[i]["source"])

os.chdir(run)
os.environ.update(BATCH="8", ENCODER="resnet34", EPOCHS=str(args.epochs), WARMUP="1",
                  TRAIN_H="512", TRAIN_W="896", EVAL_H="736", EVAL_W="1280", AMP="1",
                  P_FOCUS="0.5", LOSS="ce_dice", USE_WEIGHTS="1", WEIGHTS="imagenet",
                  RESUME="0", USE_MLFLOW="0", MPLBACKEND="Agg", NO_ALBUMENTATIONS_UPDATE="1")
exec(cell(2).replace("os.chdir(BASE_DIR)", "os.chdir(run)"))
cv2.setNumThreads(1)
torch.set_num_threads(3)
z = ZipFile(archive)
files = set(z.namelist())

def split_pairs(split):
    prefix = "bdd100k/seg/"
    masks = sorted(s for s in files if s.startswith(prefix + "labels/" + split + "/")
                   and s.endswith("_train_id.png"))
    pairs = [(prefix + "images/" + split + "/" + Path(m).name[:-13] + ".jpg", m, "bdd")
             for m in masks]
    assert all(i in files for i, _, _ in pairs), pairs[:1]
    random.Random(SEED).shuffle(pairs)
    return pairs

train_p = split_pairs("train")
held = split_pairs("val")
val_p, test_p = held[:500], held[500:]
assert (len(train_p), len(val_p), len(test_p)) == (7000, 500, 500)
random.Random(SEED).shuffle(train_p)
print("Training 7000 | validation 500 | reserved test 500", flush=True)
Path("split.json").write_text(json.dumps(dict(train=train_p, val=val_p, test=test_p)))

# Read each compressed sample once and never share the ZIP stream across threads.
needed = {p for pair in train_p + val_p for p in pair[:2]}
payloads = {name: z.read(name) for name in z.namelist() if name in needed}
z.close()

def decode(path, mode):
    return cv2.imdecode(np.frombuffer(payloads[path], np.uint8), mode)

def read_mask(path, _):
    return decode(path, cv2.IMREAD_GRAYSCALE)

exec(cell(8).split("class Drive(")[0])
exec(cell(10).split("for n, f, wi")[0])
assert np.all(count > 0) and count.sum() > 0
exec(cell(12))
model.to(memory_format=torch.channels_last)
exec(cell(14).split("json.dump(")[0])
meta = dict(encoder=ENCODER, classes=NC, names=NAMES, eval_hw=[EH, EW])
Path("scene_meta.json").write_text(json.dumps(meta, indent=1))
Path("config.json").write_text(json.dumps(dict(notebook=NB_HASH, data=DATA_HASH,
    epochs=args.epochs, seed=SEED, crop=[TH,TW], focus=P_FOCUS, batch=BATCH, loss=LOSS,
    encoder_lr=ENC_LR, decoder_lr=DEC_LR, gpu=torch.cuda.get_device_name(0),
    torch=torch.__version__, cv2=cv2.__version__, smp=smp.__version__, albumentations=A.__version__,
    weights=w.tolist(), workers=args.workers), indent=2))
local = threading.local()

def sample(task):
    (ip, mp, src), training, seed = task
    im = cv2.cvtColor(decode(ip, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    mask = read_mask(mp, src)
    if mask.shape != im.shape[:2]:
        mask = cv2.resize(mask, (im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST)
    if training:
        if not hasattr(local, "augment"):
            local.photo = copy.deepcopy(photo)
            local.rng = random.Random()
            ns = dict(globals(), photo=local.photo, random=local.rng)
            exec("def train_sample" + cell(8).split("def train_sample")[1].split("class Drive(")[0], ns)
            local.augment = ns["train_sample"]
        local.photo.set_random_seed(seed)
        local.rng.seed(seed)
        im, mask = local.augment(im, mask)
    else:
        im, mask = pad_to(*fit(im, mask, EH, EW), EH, EW)
    return im, mask

mean = torch.tensor(MEAN,device=DEVICE)
std = torch.tensor(STD,device=DEVICE)

def batches(items, bs, epoch, training):
    order = list(items)
    if training:
        random.Random(SEED+epoch).shuffle(order)
    def submit(start):
        return [pool.submit(sample,(p,training,SEED+epoch*10000+start+i))
                for i,p in enumerate(order[start:start+bs])]
    pending = collections.deque(submit(i) for i in range(0,bs*4,bs))
    for i in range(0,len(order),bs):
        results = [f.result() for f in pending.popleft()]
        pending.append(submit(i+bs*4))
        images, masks = zip(*results)
        x = torch.from_numpy(np.stack(images)).to(DEVICE, non_blocking=True)
        y = torch.from_numpy(np.stack(masks)).to(DEVICE, non_blocking=True)
        x = ((x.float()/255-mean)/std).permute(0,3,1,2)
        yield x,y.long()

@torch.inference_mode()
def validate():
    model.eval()
    cm = torch.zeros(NC*NC,device=DEVICE,dtype=torch.int64)
    for x,y in batches(val_p,4,0,False):
        pred = probs_of(model,x).argmax(1)
        valid = y!=IGNORE
        idx = (y*NC+pred).masked_fill_(~valid,0).flatten()
        cm.scatter_add_(0,idx,valid.flatten().long())
    cm = cm.cpu().view(NC,NC).double().numpy()
    np.save(f"val_{ep+1:02d}.npy",cm)
    gt = cm.sum(1)
    iou = cm.diagonal()/np.maximum(1,gt+cm.sum(0)-cm.diagonal())
    iou[gt==0]=np.nan
    return iou

def save(obj,name):
    torch.save(obj,name+".partial")
    os.replace(name+".partial",name)

start,best,hist = 0,-1.0,[]
if args.resume:
    ck=torch.load("last.pt",map_location=DEVICE,weights_only=True)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    sch.load_state_dict(ck["sch"])
    scaler.load_state_dict(ck["amp"])
    start,best,hist=ck["ep"]+1,ck["best"],ck["hist"]
    del ck
with ThreadPoolExecutor(args.workers) as pool:
    for ep in range(start,args.epochs):
        frozen=ep<WARMUP
        freeze_encoder(frozen)
        model.train()
        if frozen: model.encoder.eval()
        t0=time.perf_counter()
        total=torch.zeros((),device=DEVICE)
        for it,(x,y) in enumerate(batches(train_p,BATCH,ep,True),1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=AMP):
                loss=loss_fn(model(x),y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total+=loss.detach()
            if it in (1,10,875) or it%50==0:
                avg=total.item()/it
                if not np.isfinite(avg): raise RuntimeError("Non-finite loss")
                elapsed=time.perf_counter()-t0
                print(f"epoch {ep+1} step {it}/875 loss={avg:.5f} elapsed={elapsed:.1f}s",flush=True)
        iou=validate()
        sc=float(score(iou))
        if not frozen: sch.step(sc)
        rec=dict(ep=ep+1,loss=avg,miou=float(np.nanmean(iou)),tl=float(iou[TL]),
                 ts=float(iou[TS]),score=sc,lr=opt.param_groups[1]["lr"],seconds=time.perf_counter()-t0)
        hist.append(rec)
        if sc>best:
            best=sc
            save(model.state_dict(),"scene_deeplabv3plus.pt")
        save(dict(ep=ep,model=model.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),
                  amp=scaler.state_dict(),best=best,hist=hist),"last.pt")
        Path("history.json").write_text(json.dumps(hist,indent=2))
        print("checkpoint",json.dumps(rec),flush=True)
        if ep+1-max(r["ep"] for r in hist if r["score"]==best)>=PATIENCE: break
print("Training complete",flush=True)
