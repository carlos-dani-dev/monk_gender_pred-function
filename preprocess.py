"""Pré-processamento e vetorização para a inferência (autossuficiente).

Recorte do rosto (MTCNN), imagem inteira redimensionada, FaceNet fine-tunado e
descritores de cor CIELAB (grade e histograma), exatamente como no treino dos
MACs de best_macs/.

ORIGEM: cópia fiel das funções de inferência do pipeline de treino, na versão
usada para treinar os modelos de best_macs/ (dezembro de 2026):
  Monk/vectorizer.py  load_single_image, _decode_with_pil, target_stream,
                      crop_and_resize, resize_full_image, best_face,
                      _detect_and_crop / _full_images (aqui: iter_images)
  Monk/embedders.py   load_facenet, facenet_preprocess, FaceNetSkinTone.embeddings
                      (aqui: FaceNetEmbedder), rgb_to_lab e auxiliares,
                      convert_color, compute_color_hist, _color_grid_stats,
                      _l2_normalize_blocks, CHANNEL_RANGES
Removido o que a inferência não usa (treino, cache do STW, correção de luz
"_ctx", descritor "_light", pesos VGGFace2 originais) e a leitura de variáveis
de ambiente: os parâmetros vêm de best_macs/manifest.csv.

NÃO altere a lógica sem revalidar contra o pipeline de treino: interpolação,
escolha do rosto, margem, faixas e bins do histograma e a fórmula do L*a*b*
mudam os vetores, e o MAC só funciona com vetores iguais aos do treino.
"""

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
from tqdm import tqdm

FACENET_INPUT_SIZE = 160
COLOR_SPACES = ("lab", "rgb")
INPUT_MODES = ("face", "full")

# Faixa (min, max) de cada canal em cada espaço; usada nos histogramas.
CHANNEL_RANGES = {
    "lab": [(0.0, 100.0), (-128.0, 127.0), (-128.0, 127.0)],
    "rgb": [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
}


@dataclass
class DetectionConfig:
    """Parâmetros da leitura e do recorte (os do treino vêm do manifest)."""
    det_size: int = 480               # lado do canvas quadrado usado na detecção
    min_face_size: int = 20           # medido no canvas de det_size; 20 = default do MTCNN
    margin_ratio: float = 0.25        # margem ao redor da caixa, proporcional ao rosto
    face_size: int = 160              # lado do recorte / da imagem inteira redimensionada
    full_image_fallback: bool = True  # sem rosto detectado -> usa a imagem inteira
    det_batch: int = 32               # imagens por chamada do MTCNN (como no treino)
    io_workers: int = 12              # threads de decode
    prefetch_batches: int = 4         # lotes carregados adiantado


# ----------------------------------------------------------------------------
# Decode de imagem
# ----------------------------------------------------------------------------

def _decode_with_pil(filename):
    try:
        with Image.open(filename) as im:
            im = im.convert("RGB")
            return np.array(im)
    except Exception:
        return None


def load_single_image(filename, det_size):
    """RGB original, canvas det_size x det_size (imagem reduzida no canto) e escala."""
    img = cv.imread(filename)
    if img is not None:
        img = cv.cvtColor(img, cv.COLOR_BGR2RGB)
    else:
        img = _decode_with_pil(filename)
        if img is None:
            return None

    h, w = img.shape[:2]

    scale = min(det_size / max(h, w), 1.0)
    if scale < 1.0:
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        small = cv.resize(img, (nw, nh), interpolation=cv.INTER_AREA)
    else:
        nh, nw = h, w
        small = img

    canvas = np.zeros((det_size, det_size, 3), dtype=np.uint8)
    canvas[:nh, :nw] = small
    return img, canvas, scale


def target_stream(targets, cfg: DetectionConfig):
    """Lê os alvos em lotes de cfg.det_batch, com decode em threads e pré-carga.

    targets: [(nome, caminho, subject_id, rótulo)]. Por lote: (n pedido, nomes,
    originais, canvases, escalas, subject_ids, rótulos, caminhos com falha).
    """
    q = queue.Queue(maxsize=cfg.prefetch_batches)
    loader = partial(load_single_image, det_size=cfg.det_size)

    def producer():
        try:
            with ThreadPoolExecutor(max_workers=cfg.io_workers) as executor:
                for start in range(0, len(targets), cfg.det_batch):
                    chunk = targets[start:start + cfg.det_batch]
                    loaded = list(executor.map(loader, [t[1] for t in chunk]))

                    names, originals, canvases, scales = [], [], [], []
                    subject_ids, labels, failed = [], [], []
                    for (name, local_path, subject_id, label), item in zip(chunk, loaded):
                        if item is None:
                            failed.append(local_path)
                            continue
                        original, canvas, scale = item
                        names.append(name)
                        originals.append(original)
                        canvases.append(canvas)
                        scales.append(scale)
                        subject_ids.append(subject_id)
                        labels.append(label)

                    q.put((len(chunk), names, originals, canvases, scales,
                           subject_ids, labels, failed))
        finally:
            q.put(None)

    threading.Thread(target=producer, daemon=True).start()

    while True:
        item = q.get()
        if item is None:
            break
        yield item


# ----------------------------------------------------------------------------
# Recorte / redimensionamento
# ----------------------------------------------------------------------------

def crop_and_resize(image_rgb, box, scale, size, margin_ratio):
    """Recorta o rosto (com margem) do RGB original e redimensiona para `size`."""
    h, w = image_rgb.shape[:2]

    x1, y1, x2, y2 = np.asarray(box, dtype=np.float32) / scale
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return None

    mx, my = bw * margin_ratio, bh * margin_ratio
    x1 = int(max(0, x1 - mx))
    y1 = int(max(0, y1 - my))
    x2 = int(min(w, x2 + mx))
    y2 = int(min(h, y2 + my))

    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    face = image_rgb[y1:y2, x1:x2]
    interp = cv.INTER_AREA if face.shape[0] > size[1] else cv.INTER_LINEAR
    return cv.resize(face, size, interpolation=interp)


def resize_full_image(image_rgb, size):
    """Imagem inteira redimensionada para `size` (modo full e fallback sem rosto)."""
    interp = cv.INTER_AREA if image_rgb.shape[0] > size[1] else cv.INTER_LINEAR
    return cv.resize(image_rgb, size, interpolation=interp)


def best_face(boxes, probs):
    """Caixa do rosto de maior probabilidade (None se não houver)."""
    if boxes is None or len(boxes) == 0:
        return None
    if probs is None:
        return boxes[0]

    probs = np.asarray(
        [-1.0 if p is None else float(p) for p in np.atleast_1d(probs)],
        dtype=np.float32,
    )
    idx = int(np.argmax(probs))
    if probs[idx] < 0:
        return None
    return boxes[idx]


def iter_images(targets, cfg: DetectionConfig, device, output_dir, name, tag, detect=True):
    """Lê cada imagem uma vez e gera, por lote:
        (nomes, recortes, imagens_inteiras, subject_ids, rótulos, detectado)
    recortes  : rosto do MTCNN (sem rosto: a imagem inteira, se full_image_fallback)
    inteiras  : imagem inteira redimensionada (entrada dos modelos "full")
    detectado : bool por imagem; None se detect=False (sem MTCNN; recortes = inteiras)
    Ao final grava <name>_no_face.txt e <name>_failed_decode.txt em output_dir.
    """
    size = (cfg.face_size, cfg.face_size)
    output_dir = Path(output_dir)
    no_face, failed_decode = [], []
    mtcnn = MTCNN(keep_all=True, min_face_size=cfg.min_face_size, device=device) if detect else None

    # Detecção determinística: com cudnn.benchmark o cuDNN pode escolher
    # algoritmos diferentes a cada execução, deslocando as caixas em frações de
    # pixel e mudando o recorte de algumas imagens entre execuções.
    prev_flags = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    desc = f"[{tag}] {'Detectando rostos' if detect else 'Carregando imagens'}"
    pbar = tqdm(total=len(targets), desc=desc, ncols=100, unit="img")
    try:
        for (n_requested, names, originals, canvases, scales,
             subject_ids, labels, failed) in target_stream(targets, cfg):
            failed_decode.extend(failed)
            if not names:
                pbar.update(n_requested)
                continue

            if not detect:
                fulls = [resize_full_image(img, size) for img in originals]
                yield names, fulls, fulls, subject_ids, labels, [None] * len(names)
                pbar.update(n_requested)
                continue

            boxes_batch, probs_batch = mtcnn.detect(np.stack(canvases))
            out = ([], [], [], [], [], [])
            for i, img_name in enumerate(names):
                box = best_face(
                    boxes_batch[i] if boxes_batch is not None else None,
                    probs_batch[i] if probs_batch is not None else None,
                )
                face = None
                if box is not None:
                    face = crop_and_resize(originals[i], box, scales[i], size=size,
                                           margin_ratio=cfg.margin_ratio)
                detected = face is not None
                if not detected:
                    no_face.append(img_name)
                    if not cfg.full_image_fallback:
                        continue
                    face = resize_full_image(originals[i], size)
                full = face if not detected else resize_full_image(originals[i], size)
                for lst, v in zip(out, (img_name, face, full, subject_ids[i], labels[i],
                                        detected)):
                    lst.append(v)
            if out[0]:
                yield out
            pbar.update(n_requested)
    finally:
        pbar.close()
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = prev_flags

    output_dir.mkdir(parents=True, exist_ok=True)
    if detect:
        action = "usada a imagem inteira" if cfg.full_image_fallback else "descartadas"
        print(f"[{tag}] imagens sem rosto detectado (MTCNN): {len(no_face)} ({action})")
        if no_face:
            (output_dir / f"{name}_no_face.txt").write_text("\n".join(no_face), encoding="utf-8")
    print(f"[{tag}] imagens com falha de decode (cv.imread + PIL): {len(failed_decode)}")
    if failed_decode:
        (output_dir / f"{name}_failed_decode.txt").write_text("\n".join(failed_decode),
                                                             encoding="utf-8")


# ----------------------------------------------------------------------------
# FaceNet
# ----------------------------------------------------------------------------

def load_facenet(checkpoint_path, input_mode=None):
    """InceptionResnetV1 com os pesos do fine-tuning (chave 'model_state_dict'),
    em modo eval, na CPU. Carregamento estrito: camada faltando ou sobrando gera
    erro. input_mode: exige que o fine-tuning tenha sido feito nesse modo de
    entrada (checkpoints sem a chave são do modo "face")."""
    model = InceptionResnetV1(pretrained=None, classify=False)
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
    trained_mode = checkpoint.get("input_mode", "face")
    if input_mode is not None and trained_mode != input_mode:
        raise ValueError(f"{checkpoint_path} foi fine-tunado com entrada '{trained_mode}', "
                         f"mas a vetorização usa '{input_mode}'.")
    state_dict = {
        k: v for k, v in checkpoint["model_state_dict"].items()
        if not k.startswith("logits.")  # cabeça de classificação do VGGFace2, não usada
    }
    model.load_state_dict(state_dict, strict=True)
    return model.eval()


def facenet_preprocess(x_uint8_nchw):
    """(B,3,H,W) RGB em [0,255] -> entrada do FaceNet: 160x160, (x-127.5)/128."""
    x = x_uint8_nchw.float()
    if x.shape[-2:] != (FACENET_INPUT_SIZE, FACENET_INPUT_SIZE):
        x = torch.nn.functional.interpolate(
            x,
            size=(FACENET_INPUT_SIZE, FACENET_INPUT_SIZE),
            mode="bilinear",
            align_corners=False,
        )
    return (x - 127.5) / 128.0


class FaceNetEmbedder:
    """Vetor [deep 512 | grade? | histograma?], cada bloco com norma L2 = 1.

    grade     : média + desvio-padrão dos 3 canais de `grid_space` por célula de
                uma grade grid_size x grid_size -> 6 * grid_size² valores
    histograma: histograma normalizado dos 3 canais de `hist_space` -> 3 * hist_bins
    grid_space / hist_space = None desligam o descritor.
    """

    def __init__(self, checkpoint_path, device, input_mode, grid_size=4, grid_space=None,
                 hist_bins=256, hist_space=None):
        self.device = device
        self.half = device == "cuda"
        self.bins = int(hist_bins)
        self.grid_space = _check_color_space(grid_space) if grid_space else None
        self.hist_space = _check_color_space(hist_space) if hist_space else None

        self.block_sizes = [512]
        if self.grid_space:
            self.block_sizes.append(6 * int(grid_size) ** 2)
        if self.hist_space:
            self.block_sizes.append(3 * self.bins)

        self.model = load_facenet(checkpoint_path, input_mode).to(device)
        if self.half:
            self.model = self.model.half()
        self.color_pool = torch.nn.AdaptiveAvgPool2d(int(grid_size)).to(device)

    @property
    def dim(self):
        return sum(self.block_sizes)

    @torch.inference_mode()
    def embeddings(self, faces_uint8):
        """faces_uint8: (B,H,W,3) RGB uint8 -> (B, dim) float32 numpy."""
        x_raw = torch.from_numpy(faces_uint8).to(self.device, non_blocking=True)
        x_raw = x_raw.permute(0, 3, 1, 2)  # (B,3,H,W) uint8 RGB

        # Descritores de cor (float32), antes do half da rede
        x01 = x_raw.float() / 255.0
        blocks = []
        if self.grid_space:
            blocks.append(_color_grid_stats(x01, self.color_pool, self.grid_space))
        if self.hist_space:
            blocks.append(compute_color_hist(x01, self.bins, self.hist_space))

        x_face = facenet_preprocess(x_raw)
        if self.half:
            x_face = x_face.half()
        deep_feat = self.model(x_face).float()  # (B, 512)

        combined = _l2_normalize_blocks(
            torch.cat([deep_feat, *blocks], dim=1), self.block_sizes
        )
        return combined.cpu().numpy()


# ----------------------------------------------------------------------------
# Cor: RGB -> CIELAB (D65) e descritores, em torch puro
# ----------------------------------------------------------------------------

def _rgb_to_linear(c):
    """sRGB (0-1) -> RGB linear."""
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_rgb_to_xyz(rgb_linear):
    """RGB linear (B,3,H,W) -> XYZ (D65), matriz sRGB padrão."""
    r, g, b = rgb_linear[:, 0], rgb_linear[:, 1], rgb_linear[:, 2]
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    return torch.stack([x, y, z], dim=1)


def _xyz_to_lab(xyz):
    """XYZ -> CIE Lab, referência de branco D65."""
    white = torch.tensor(
        [0.95047, 1.0, 1.08883], device=xyz.device, dtype=xyz.dtype
    ).view(1, 3, 1, 1)
    xyz_n = (xyz / white).clamp(min=1e-8)

    delta = 6.0 / 29.0

    def f(t):
        return torch.where(
            t > delta ** 3, t ** (1.0 / 3.0), t / (3 * delta ** 2) + 4.0 / 29.0
        )

    fx, fy, fz = f(xyz_n[:, 0]), f(xyz_n[:, 1]), f(xyz_n[:, 2])
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return torch.stack([L, a, b], dim=1)  # (B, 3, H, W)


def rgb_to_lab(x_rgb01):
    """x_rgb01: (B,3,H,W) float em [0,1] -> Lab (B,3,H,W)."""
    return _xyz_to_lab(_linear_rgb_to_xyz(_rgb_to_linear(x_rgb01.clamp(0, 1))))


def _check_color_space(space):
    space = str(space).lower()
    if space not in COLOR_SPACES:
        raise ValueError(f"Espaço de cor desconhecido: {space!r}. Opções: {COLOR_SPACES}")
    return space


def convert_color(x_rgb01, space):
    """x_rgb01: (B,3,H,W) RGB float em [0,1] -> (B,3,H,W) no espaço pedido.

    lab : L* [0,100], a*/b* ~[-128,127] (D65)
    rgb : sRGB [0,1]
    """
    x = x_rgb01.float().clamp(0, 1)
    if _check_color_space(space) == "lab":
        return rgb_to_lab(x)
    return x


def compute_color_hist(x_rgb01, bins, space):
    """Histogramas normalizados (frequência relativa) dos 3 canais de `space`.

    Mesma convenção de bins do torch.histc: [min, max] dividido em `bins`
    intervalos iguais, com o valor max caindo no último bin.
    x_rgb01: (B,3,H,W) float em [0,1] -> (B, 3*bins).
    """
    img = convert_color(x_rgb01, space)
    b, c = img.shape[:2]
    ranges = torch.tensor(CHANNEL_RANGES[space], device=img.device, dtype=img.dtype)
    lo = ranges[:, 0].view(1, c, 1)
    hi = ranges[:, 1].view(1, c, 1)

    values = img.reshape(b, c, -1)
    idx = ((values - lo) * (bins / (hi - lo))).floor().long().clamp_(0, bins - 1)

    hist = torch.zeros(b, c, bins, device=img.device, dtype=img.dtype)
    hist.scatter_add_(2, idx, torch.ones_like(values))
    hist = hist / hist.sum(dim=2, keepdim=True).clamp(min=1e-8)
    return hist.reshape(b, c * bins)


def _color_grid_stats(x_rgb01, grid_pool, space):
    """Média e desvio padrão dos 3 canais de `space` por célula do grid.

    x_rgb01: (B,3,H,W) float em [0,1]; grid_pool: AdaptiveAvgPool2d(grid).
    Retorna (B, 6*grid*grid).
    """
    img = convert_color(x_rgb01, space)
    mean = grid_pool(img)
    var = (grid_pool(img ** 2) - mean ** 2).clamp(min=1e-6)
    return torch.cat([mean, var.sqrt()], dim=1).flatten(1)


def _l2_normalize_blocks(vec, block_sizes):
    """Normaliza cada bloco do vetor concatenado para norma L2 unitária."""
    blocks = torch.split(vec, block_sizes, dim=1)
    return torch.cat(
        [blk / blk.norm(dim=1, keepdim=True).clamp(min=1e-12) for blk in blocks],
        dim=1,
    )
