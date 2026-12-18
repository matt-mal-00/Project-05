# -*- coding: utf-8 -*-
"""
SEL LENGKAP PELATIHAN MusicGen v2  (Google Colab, GPU T4)

Perbedaan dari skrip lama: optimizer diganti ke AdamW (lr 1e-5; lr 1e-5 terbukti terlalu besar), EMA dimatikan, dan hasil pelatihan
ditulis ke folder BARU (MusicGen_Checkpoints_v2) agar tidak bercampur dengan checkpoint lama yang bobotnya
identik dengan model dasar.

CARA PAKAI
1) Runtime -> Change runtime type -> T4 GPU. Tempel SELURUH isi berkas ini ke SATU sel, MODE = "train", Run.
2) Tunggu sampai di log muncul "Checkpoint saved" (akhir epoch 1, sekitar 8-10 menit), lalu tekan Stop.
3) Ubah MODE = "audit", Run. Jika selisih maksimum > 1e-4 -> bobot benar-benar berubah. Ubah MODE = "train"
   lagi dan Run untuk melanjutkan (Dora otomatis resume dari checkpoint terakhir).
"""
MODE = "train"            # "train" atau "audit"

import os, sys, site, glob, json, random, shutil, subprocess, gc, re
import torch
from google.colab import drive

OUT = "/content/drive/MyDrive/MusicGen_Checkpoints_v2"
DATASET_LOCAL = "/content/dataset_ready"
DESKRIPSI = "instrumental music, melodic, high quality"
os.environ["USER"] = "root"
os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["PYTHONPATH"] = "/content/audiocraft"
os.environ["AUDIOCRAFT_DORA_DIR"] = OUT
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"      # PyTorch >= 2.6: izinkan memuat checkpoint Dora

# ------------------------------------------------------------------ 1. Drive & GPU
if not os.path.ismount("/content/drive"):
    if os.path.exists("/content/drive"):
        shutil.rmtree("/content/drive")
    drive.mount("/content/drive", force_remount=True)
assert torch.cuda.is_available(), "GPU belum aktif: Runtime -> Change runtime type -> T4 GPU"
print("GPU:", torch.cuda.get_device_name(0))
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ 2. Jembatan xformers -> PyTorch SDPA
for sp in site.getsitepackages():
    for item in glob.glob(os.path.join(sp, "xformers*")):
        shutil.rmtree(item, ignore_errors=True) if os.path.isdir(item) else os.remove(item)
xf = os.path.join(site.getsitepackages()[0], "xformers")
os.makedirs(xf, exist_ok=True)
open(os.path.join(xf, "__init__.py"), "w").write("from . import ops\ndef _is_triton_available():\n    return False\n")
open(os.path.join(xf, "ops.py"), "w").write(
    "import torch.nn.functional as F\n"
    "class AttentionBias: pass\n"
    "class LowerTriangularMask(AttentionBias): pass\n"
    "def memory_efficient_attention(q, k, v, attn_bias=None, p=0.0, scale=None):\n"
    "    q_t, k_t, v_t = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)\n"
    "    return F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=(attn_bias is not None), dropout_p=p)\n"
    "def unbind(x, dim=0): return x.unbind(dim)\n")

# ------------------------------------------------------------------ 3. Audiocraft + dependensi
if not os.path.exists("/content/audiocraft/audiocraft/models/__init__.py"):
    shutil.rmtree("/content/audiocraft", ignore_errors=True)
    subprocess.run(["git", "clone", "-q", "https://github.com/facebookresearch/audiocraft.git",
                    "/content/audiocraft"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/audiocraft", "--no-deps"], check=True)
pkgs = ["av", "dora-search", "omegaconf", "hydra-core>=1.1", "hydra_colorlog", "flashy>=0.0.1", "julius",
        "encodec", "einops", "torchaudio", "soundfile", "librosa", "spacy", "num2words", "torchmetrics",
        "pesq", "pystoi", "torchdiffeq", "sentencepiece", "protobuf", "transformers", "huggingface_hub", "tqdm"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=True)
if "/content/audiocraft" not in sys.path:
    sys.path.insert(0, "/content/audiocraft")

# ------------------------------------------------------------------ 4. Patch kompatibilitas (aman dijalankan berulang)
tf = "/content/audiocraft/audiocraft/modules/transformer.py"
t = open(tf).read()
if "def _verify_xformers_memory_efficient_compat():\n    return" not in t:
    t = t.replace("def _verify_xformers_memory_efficient_compat():",
                  "def _verify_xformers_memory_efficient_compat():\n    return", 1)
    open(tf, "w").write(t)

cp = "/content/audiocraft/audiocraft/utils/checkpoint.py"
c = open(cp).read()
if "SLIM_SAVE" not in c:
    c = "import gc\n" + c
    slim = ("    # SLIM_SAVE: buang EMA & status optimizer agar file kecil dan tidak memicu OOM (-9)\n"
            "    gc.collect()\n"
            "    if isinstance(state, dict):\n"
            "        state.pop('ema', None)\n"
            "        if isinstance(state.get('optimizer'), dict):\n"
            "            state['optimizer'] = {'state': {}, 'param_groups': state['optimizer'].get('param_groups', [])}\n"
            "        if isinstance(state.get('best_state'), dict):\n"
            "            state['best_state'].pop('optimizer', None)\n"
            "            state['best_state'].pop('ema', None)\n")
    c, n = re.subn(r"(def save_checkpoint\([^)]*\)[^\n]*:\n)", lambda m: m.group(1) + slim, c, count=1)
    print("patch save_checkpoint:", "OK" if n else "GAGAL (cek manual)")
    open(cp, "w").write(c)

# ------------------------------------------------------------------ 5. MODE AUDIT
def audit():
    from audiocraft.models import MusicGen
    cks = glob.glob(f"{OUT}/xps/*/checkpoint.th")
    assert cks, f"Belum ada checkpoint.th di {OUT}/xps/ -> selesaikan minimal 1 epoch dulu."
    ck = max(cks, key=os.path.getmtime)
    shutil.copyfile(ck, "/content/ckpt_audit.th")
    pkg = torch.load("/content/ckpt_audit.th", map_location="cpu", weights_only=False, mmap=True)
    print("checkpoint:", ck, "| epoch di history:", len(pkg.get("history", [])))
    try:
        import omegaconf
        print(omegaconf.OmegaConf.to_yaml(pkg["xp.cfg"].optim))
        print(omegaconf.OmegaConf.to_yaml(pkg["xp.cfg"].schedule))
    except Exception as e:
        print("(xp.cfg tidak terbaca:", e, ")")
    base = {k: v.float() for k, v in MusicGen.get_pretrained("facebook/musicgen-small", device="cpu").lm.state_dict().items()}
    for nama, raw in [("model (bobot akhir)", pkg.get("model")), ("best_state", (pkg.get("best_state") or {}).get("model"))]:
        if raw is None:
            continue
        sd = {k.replace("model.", "").replace("condition_provider.", ""): v for k, v in raw.items()}
        d = [(sd[k].float() - base[k]).abs().max().item() for k in sd if k in base and base[k].dtype.is_floating_point]
        mx = max(d)
        print(f"{nama}: {len(d)} tensor | maks selisih = {mx:.3e} | tensor berubah >1e-5: {sum(x > 1e-5 for x in d)}")
        print("   ->", "BOBOT BERUBAH (pelatihan bekerja)" if mx > 1e-4 else "MASIH IDENTIK dengan model dasar (ada masalah)")
    print("Pembanding: valid ce model dasar pada solver yang sama = 3.603 (dari log lama yang bobotnya tidak berubah).")
    print("Fine-tuning berhasil jika valid ce turun DI BAWAH 3.603.")
    print("Loss tiap epoch (train/valid):")
    for i, h in enumerate(pkg.get("history", []), 1):
        print(f"  epoch {i}: train ce={h.get('train', {}).get('ce')}  valid ce={h.get('valid', {}).get('ce')}")


def train():
    # ------------------------------------------------------------------ 6. Dataset lokal + manifes
    os.makedirs(DATASET_LOCAL, exist_ok=True)
    wavs = sorted(f for f in os.listdir(DATASET_LOCAL) if f.endswith(".wav"))
    if not wavs:
        print("Memulihkan dataset dari Google Drive ...")
        kandidat = ["/content/drive/MyDrive/dataset_ready_backup", "/content/drive/MyDrive/potongan",
                    "/content/drive/MyDrive/potongan ", "/content/drive/MyDrive/dataset_raw"]
        src = next((p for p in kandidat if os.path.isdir(p) and os.listdir(p)), None)
        assert src, "Folder dataset tidak ditemukan di Drive"
        zips = glob.glob(f"{src}/*.zip")
        if zips:
            subprocess.run(["unzip", "-q", "-j", zips[0], "-d", DATASET_LOCAL], check=True)
        else:
            for w in glob.glob(f"{src}/**/*.wav", recursive=True) + glob.glob(f"{src}/**/*.txt", recursive=True):
                shutil.copy(w, DATASET_LOCAL)
        wavs = sorted(f for f in os.listdir(DATASET_LOCAL) if f.endswith(".wav"))
    print("klip WAV:", len(wavs))

    mdir = "/content/audiocraft/egs/custom_music"
    os.makedirs(mdir, exist_ok=True)
    entries = []
    for fn in wavs:
        tp = os.path.join(DATASET_LOCAL, os.path.splitext(fn)[0] + ".txt")
        desc = open(tp, encoding="utf-8").read().strip() if os.path.exists(tp) else DESKRIPSI
        entries.append({"path": os.path.join(DATASET_LOCAL, fn), "duration": 10.0, "sample_rate": 32000,
                        "amplitude": None, "weight": 1.0, "info_path": None, "description": desc})
    random.seed(42); random.shuffle(entries)
    cut = int(len(entries) * 0.9)
    n_train, n_valid = cut, len(entries) - cut
    for name, part in [("train.jsonl", entries[:cut]), ("valid.jsonl", entries[cut:])]:
        with open(os.path.join(mdir, name), "w", encoding="utf-8") as f:
            for e in part:
                f.write(json.dumps(e) + "\n")
    open("/content/audiocraft/config/dset/audio/custom_music.yaml", "w").write(
        "# @package __global__\ndatasource:\n  max_sample_rate: 32000\n  max_channels: 1\n"
        f"  train: {mdir}/train.jsonl\n  valid: {mdir}/valid.jsonl\n  evaluate: {mdir}/valid.jsonl\n  generate: {mdir}/valid.jsonl\n")
    print(f"manifes: {n_train} train, {n_valid} valid")

    # ------------------------------------------------------------------ 7. Jalankan Dora
    gc.collect(); torch.cuda.empty_cache()
    dora_bin = shutil.which("dora") or "/usr/local/bin/dora"
    cmd = [
        dora_bin, "run", f"dora.dir={OUT}",
        "solver=musicgen/musicgen_base_32khz",
        "model/lm/model_scale=small",
        "conditioner=text2music",
        "dset=audio/custom_music",
        f"dataset.train.num_samples={n_train}",
        f"dataset.valid.num_samples={n_valid}",
        "dataset.evaluate.num_samples=50",
        "dataset.generate.num_samples=2",
        "dataset.segment_duration=10",
        "dataset.num_workers=2",
        "dataset.batch_size=2",
        "optim.epochs=20",
        "optim.updates_per_epoch=500",
        "optim.optimizer=adamw",      # <- PERBAIKAN: bukan dadam
        "optim.lr=1e-6",              # <- 5e-5 dan 1e-5 membuat loss naik seiring lr naik; epoch 1 (lr kecil) terbaik
    "schedule.cosine.warmup=200", # <- bawaan 4000 langkah terlalu panjang untuk total 10.000 langkah
        "optim.ema.use=false",        # <- hemat RAM/VRAM
        "autocast=true",
        "continue_from=//pretrained/facebook/musicgen-small",
    ]
    print("\nMenjalankan Dora ... (stop manual setelah log 'Checkpoint saved' pertama untuk audit)\n")
    proc = subprocess.Popen(cmd, cwd="/content/audiocraft", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
    if proc.returncode != 0:
        print("\nPelatihan berhenti dengan kode:", proc.returncode)


if MODE == "audit":
    audit()
else:
    train()
