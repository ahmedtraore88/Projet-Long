"""
Fine-tuning du modèle de diffusion DiffPIR sur des images de microscopie
=========================================================================

Principe :
    Le modèle `256x256_diffusion_uncond.pt` a été entraîné sur ImageNet/FFHQ.
    On continue son entraînement sur des patches de microscopie avec la loss DSM :

        L = E_{x0, t, ε} [ || ε_θ(x_t, t) - ε ||² ]

    où x_t = sqrt(ā_t)·x_0 + sqrt(1 - ā_t)·ε,  ε ~ N(0, I).

Stratégie CPU-friendly :
    On gèle tout le modèle sauf les dernières couches :
    - output_blocks[-1]  (dernier bloc décodeur)
    - out                (convolution de sortie finale)
    → ~15M params entraînés sur ~256M totaux

Utilisation :
    python finetune_diffusion.py

Après l'entraînement :
    Remplace dans configs/deblur.yaml :
        model_name: 256x256_diffusion_uncond
    par :
        model_name: 256x256_diffusion_microscopy
    puis relance main_ddpir.py.
"""

import os, sys, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import tifffile
import matplotlib.pyplot as plt

# Ajouter le dossier DiffPIR au path pour importer guided_diffusion
DIFFPIR_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIFFPIR_DIR))

from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    args_to_dict,
)
from utils import utils_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device : {device}")
print(f"DiffPIR dir : {DIFFPIR_DIR}")

# =============================================================================
# PARAMÈTRES (à ajuster selon ton matériel)
# =============================================================================

# ── Chemins ──────────────────────────────────────────────────────────────────
# TIFFs à utiliser pour le fine-tuning
# Règle : 2-3 échantillons suffisent. Le temps dépend de N_STEPS, pas du nombre de TIFFs.
TIFF_PATHS = [
    #r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\FineTuning\DiffPIR\testsets\demo_test\raw.tif", keep for test part
    r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\dataset\Lame280519_champ2\z=0\raw.tif",
    r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\dataset\Lame280519_champ3\z=0\raw.tif",
    r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\dataset\LameTamis_champ1\z=0\raw.tif",
    r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\dataset\LameTamis_champ2\z=0\raw.tif",
    r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\dataset\LameTamis_champ3\z=0\raw.tif",
    # Optionnel — ajoute d'autres si tu veux plus de diversité (même temps d'entraînement) :
    # r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\dataset\z=0_2\raw.tif",
    # r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\dataset\z=0_3\raw.tif",
]

CHECKPOINT_IN  = r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\FineTuning\DiffPIR\model_zoo\256x256_diffusion_uncond.pt"
CHECKPOINT_OUT = r"C:\Users\mouss\OneDrive\Bureau\MASTER TRIED\PROJET LONG\FineTuning\DiffPIR\model_zoo\256x256_diffusion_microscopy_new.pt"

# ── Hyperparamètres ───────────────────────────────────────────────────────────
PATCH_SIZE   = 256     # taille des patches (doit rester 256 pour ce modèle)
N_STEPS      = 150     # nombre de pas de gradient  (100 ≈ 1h CPU, 300 ≈ 3h CPU)
LR           = 5e-6    # learning rate faible pour ne pas détruire les poids pré-entraînés
BATCH_SIZE   = 1       # 1 sur CPU pour éviter OOM
SAVE_EVERY   = 25      # sauvegarder un checkpoint intermédiaire tous les X pas
SEED         = 42

# Couches à dégeler (False = geler, True = entraîner)
FINETUNE_LAYERS = {
    "output_blocks_last": True,   # dernier bloc décodeur 
    "out_conv": True,             # convolution de sortie finale (~16K params)
    "middle_block": False,        # bloc central
    "other_output_blocks": False, # autres blocs décodeurs
    "input_blocks": False,        # encodeur
}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

print("Configuration chargée.")
print(f"N_STEPS={N_STEPS} | LR={LR} | BATCH={BATCH_SIZE}")
print(f"TIFFs : {len(TIFF_PATHS)} fichier(s)")

# =============================================================================
# CHARGEMENT DES PATCHES
# =============================================================================

def load_patches_from_tiff(tiff_path, patch_size=256, max_patches_per_frame=None):
    """
    Extrait des patches 256x256 depuis un stack TIFF (13, H, W).
    Retourne une liste de np.float32 dans [0, 1], shape (1, 3, 256, 256).
    """
    with tifffile.TiffFile(tiff_path) as tif:
        stack = tif.asarray()
    if stack.ndim == 2:
        stack = stack[np.newaxis]  # (1, H, W)
    scale = float(stack.max()) or 1.0
    L, H, W = stack.shape

    patches = []
    for frame_idx in range(L):
        img = stack[frame_idx].astype(np.float32) / scale  # [0, 1]

        # Positions de patch : grille + centre
        y_positions = list(range(0, H - patch_size + 1, patch_size // 2))
        x_positions = list(range(0, W - patch_size + 1, patch_size // 2))
        # Toujours inclure le centre
        y_positions.append((H - patch_size) // 2)
        x_positions.append((W - patch_size) // 2)

        coords = list(set((y, x) for y in y_positions for x in x_positions))
        if max_patches_per_frame:
            random.shuffle(coords)
            coords = coords[:max_patches_per_frame]

        for y, x in coords:
            patch = img[y:y+patch_size, x:x+patch_size]  # (256, 256)
            # Convertir en (1, 3, 256, 256) float32
            patch_rgb = np.stack([patch]*3, axis=0)[np.newaxis].astype(np.float32)
            patches.append(patch_rgb)

    return patches, scale


all_patches = []
for tiff_path in TIFF_PATHS:
    if not os.path.exists(tiff_path):
        print(f"  TIFF introuvable: {tiff_path}  (ignoré)")
        continue
    p, sc = load_patches_from_tiff(tiff_path, patch_size=PATCH_SIZE, max_patches_per_frame=6)
    all_patches.extend(p)
    print(f"  {os.path.basename(os.path.dirname(tiff_path))}/{os.path.basename(tiff_path)} → {len(p)} patches (scale={sc:.0f})")

print(f"\nTotal patches disponibles : {len(all_patches)}")

# Aperçu visuel de quelques patches
n_show = min(6, len(all_patches))
fig, axes = plt.subplots(1, n_show, figsize=(3*n_show, 3))
if n_show == 1:
    axes = [axes]
for i, ax in enumerate(axes):
    ax.imshow(all_patches[i][0, 0], cmap='gray')
    ax.set_title(f"Patch {i}", fontsize=8)
    ax.axis('off')
plt.suptitle("Aperçu des patches d'entraînement", fontsize=11)
plt.tight_layout()
plt.savefig("patches_preview.png", dpi=100)
plt.show()

# =============================================================================
# CHARGEMENT DU MODÈLE + GEL SÉLECTIF
# =============================================================================

model_config = dict(
    model_path=CHECKPOINT_IN,
    num_channels=256,
    num_res_blocks=2,
    attention_resolutions="8,16,32",
)
args = utils_model.create_argparser(model_config).parse_args([])
model, diffusion = create_model_and_diffusion(
    **args_to_dict(args, model_and_diffusion_defaults().keys())
)
model.load_state_dict(torch.load(CHECKPOINT_IN, map_location="cpu"))
model = model.to(device)

# ── Gel sélectif ──────────────────────────────────────────────────────────────
# 1. Geler tout par défaut
for p in model.parameters():
    p.requires_grad = False

# 3. Dégeler selon la config
n_output_blocks = len(model.output_blocks)
trainable_params = 0

EXTRA_OUTPUT_BLOCKS = [-2]
extra_abs_idx = []
for i in EXTRA_OUTPUT_BLOCKS:
    idx = n_output_blocks + i if i < 0 else i
    if 0 <= idx < n_output_blocks:
        extra_abs_idx.append(idx)


for name, param in model.named_parameters():
    unfreeze = False

    if FINETUNE_LAYERS["out_conv"] and name.startswith("out."):
        unfreeze = True
    elif FINETUNE_LAYERS["output_blocks_last"] and name.startswith(f"output_blocks.{n_output_blocks-1}."):
        unfreeze = True
    elif any(name.startswith(f"output_blocks.{k}.") for k in extra_abs_idx):
        unfreeze = True
    elif FINETUNE_LAYERS["other_output_blocks"] and name.startswith("output_blocks."):
        unfreeze = True
    elif FINETUNE_LAYERS["middle_block"] and name.startswith("middle_block."):
        unfreeze = True
    elif FINETUNE_LAYERS["input_blocks"] and name.startswith("input_blocks."):
        unfreeze = True

    if unfreeze:
        param.requires_grad = True
        trainable_params += param.numel()

total_params = sum(p.numel() for p in model.parameters())
frozen_params = total_params - trainable_params

print(f"Modèle chargé depuis : {os.path.basename(CHECKPOINT_IN)}")
print(f"Params totaux    : {total_params:>12,}")
print(f"Params gelés     : {frozen_params:>12,}  ({100*frozen_params/total_params:.1f}%)")
print(f"Params entraînés : {trainable_params:>12,}  ({100*trainable_params/total_params:.1f}%)")
print()
print("Couches entraînables :")
for name, param in model.named_parameters():
    if param.requires_grad:
        print(f"  {name:60s} {param.numel():>10,}")

# =============================================================================
# BOUCLE D'ENTRAÎNEMENT — DENOISING SCORE MATCHING
# =============================================================================
#
# Pour chaque patch x_0 (image propre) :
#   1. Tirer un timestep t aléatoire dans [1, T]
#   2. Ajouter du bruit gaussien : x_t = sqrt(ā_t)·x_0 + sqrt(1-ā_t)·ε
#   3. Prédire le bruit avec le réseau : ε_θ(x_t, t)
#   4. Loss = MSE(ε_θ(x_t, t), ε)
#   5. Rétropropager et mettre à jour les couches dégelées

# ── Planification du bruit (identique à DiffPIR) ─────────────────────────────
num_train_timesteps = 1000
betas = np.linspace(1e-4, 0.02, num_train_timesteps, dtype=np.float32)
betas_t = torch.from_numpy(betas).to(device)
alphas_t = 1.0 - betas_t
alphas_cumprod = torch.cumprod(alphas_t, dim=0)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad],
    lr=LR, weight_decay=1e-4
)

# Répertoire pour checkpoints intermédiaires
ckpt_dir = Path(CHECKPOINT_OUT).parent / "finetune_checkpoints"
ckpt_dir.mkdir(exist_ok=True)

# ── Boucle principale ─────────────────────────────────────────────────────────
model.train()
losses_history = []
t0_total = time.time()

print(f"Début du fine-tuning ({N_STEPS} pas de gradient) ...\n", flush=True)
print(f"{'Pas':>5} {'Loss':>10} {'Temps/pas':>10} {'ETA':>10}", flush=True)
print("-" * 42, flush=True)

for step in range(1, N_STEPS + 1):
    t0 = time.time()

    # 1. Sélectionner un batch aléatoire
    batch_indices = random.choices(range(len(all_patches)), k=BATCH_SIZE)
    x0 = torch.cat([torch.from_numpy(all_patches[i]) for i in batch_indices], dim=0).to(device)
    # x0 : (B, 3, 256, 256) dans [0, 1] → ramener dans [-1, 1] comme attendu par le modèle
    x0 = x0 * 2.0 - 1.0

    # 2. Tirer des timesteps aléatoires
    t_idx = torch.randint(0, num_train_timesteps, (BATCH_SIZE,), device=device)

    # 3. Calculer x_t = sqrt(ā_t)·x_0 + sqrt(1-ā_t)·ε
    noise = torch.randn_like(x0)
    sqrt_a = sqrt_alphas_cumprod[t_idx].view(-1, 1, 1, 1)
    sqrt_1a = sqrt_one_minus_alphas_cumprod[t_idx].view(-1, 1, 1, 1)
    x_t = sqrt_a * x0 + sqrt_1a * noise

    # 4. Prédire le bruit
    model_out = model(x_t, t_idx.float())
    B, C, H, W = x_t.shape
    if model_out.shape[1] == C * 2:
        pred_noise, _ = model_out.chunk(2, dim=1)  # ignorer la variance
    else:
        pred_noise = model_out

    # 5. Loss MSE sur le bruit
    loss = F.mse_loss(pred_noise, noise)

    # 6. Rétroprop
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], max_norm=1.0
    )
    optimizer.step()

    dt = time.time() - t0
    loss_val = float(loss.item())
    losses_history.append(loss_val)

    elapsed = time.time() - t0_total
    eta_s = (N_STEPS - step) * (elapsed / step)
    eta_str = f"{int(eta_s//60)}m{int(eta_s%60):02d}s"

    print(f"{step:>5}  {loss_val:>10.5f}  {dt:>8.1f}s  {eta_str:>10}", flush=True)

    if step % SAVE_EVERY == 0:
        ckpt_path = ckpt_dir / f"step_{step:04d}.pt"
        torch.save(model.state_dict(), ckpt_path)
        print(f"         → Checkpoint sauvegardé : {ckpt_path.name}", flush=True)

total_time = time.time() - t0_total
print(f"\nEntraînement terminé en {int(total_time//60)}m{int(total_time%60):02d}s", flush=True)

# =============================================================================
# COURBE DE LOSS
# =============================================================================

plt.figure(figsize=(10, 4))
plt.plot(losses_history, alpha=0.5, label="Loss brute")

if len(losses_history) >= 10:
    window = max(5, len(losses_history) // 10)
    smooth = np.convolve(losses_history, np.ones(window)/window, mode='valid')
    plt.plot(range(window-1, len(losses_history)), smooth, 'r', linewidth=2, label=f"Moyenne glissante ({window})")

plt.xlabel("Pas de gradient")
plt.ylabel("MSE Loss")
plt.title("Fine-tuning — Denoising Score Matching Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=100)
plt.show()

print(f"Loss initiale  : {losses_history[0]:.5f}")
print(f"Loss finale    : {losses_history[-1]:.5f}")
print(f"Réduction      : {(1 - losses_history[-1]/losses_history[0])*100:.1f}%")

# =============================================================================
# SAUVEGARDE DU CHECKPOINT FINAL
# =============================================================================

torch.save(model.state_dict(), CHECKPOINT_OUT)
print(f"Checkpoint fine-tuné sauvegardé : {CHECKPOINT_OUT}")

# ── Vérification rapide ──────────────────────────────────────────────────────
orig_state = torch.load(CHECKPOINT_IN, map_location='cpu')
ft_state   = torch.load(CHECKPOINT_OUT, map_location='cpu')

print("\nVérification — couches modifiées :")
for k in ft_state:
    orig_w = orig_state[k]
    ft_w   = ft_state[k]
    diff   = float((ft_w - orig_w).abs().mean())
    if diff > 1e-8:
        print(f"  Δ {k:60s} = {diff:.6f}")

print("\nDone. Le checkpoint est prêt.")
print(f"\nPour utiliser avec DiffPIR, modifie configs/deblur.yaml :")
print(f"    model_name: 256x256_diffusion_microscopy")
print(f"puis relance : python main_ddpir.py --opt configs/deblur.yaml")
