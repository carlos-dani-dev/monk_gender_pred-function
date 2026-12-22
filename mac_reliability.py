"""Núcleo comum dos scripts de rotulação + confiabilidade (MST e gênero).

Autossuficiente: depende só de best_macs/ (MACs, FaceNets fine-tunados e
manifest.csv) e de pacotes do pip. O recorte, a vetorização e os descritores
CIELAB ficam em preprocess.py (cópia fiel do pipeline de treino).

Cada script de dataset (predict_<dataset>_monk_gender.py) só lista as imagens e
os metadados; o resto fica aqui, igual para todos os datasets e para os dois
atributos:

Modelos: os melhores de cada atributo, lidos de best_macs/manifest.csv, que
também traz os parâmetros de pré-processamento de cada um (modo de entrada,
recorte, grade e histograma CIELAB).
  monk  : MAC de 10 classes (softmax), entrada "face" (recorte MTCNN; sem rosto,
          a imagem inteira, como no treino no STW).
  gender: MAC binário (1 logit, sigmoid = P(Male)), entrada "full" (imagem
          inteira redimensionada, como no treino no FairFace). Tratado como um
          classificador de 2 classes: probabilidades [P(Female), P(Male)].
  Cada imagem é lida uma única vez; o recorte e a imagem inteira saem da mesma
  leitura (preprocess.iter_images).

Confiabilidade (MAAD-Face, Terhörst et al., IEEE TIFS 2021, Seção III-B):
  m passes estocásticos do MAC, cada um com um padrão de dropout diferente;
      rel(x) = (1 − α)/m · Σ_i x_i  −  α/m² · Σ_i Σ_j |x_i − x_j|,   α = 0.5
  fórmula "exata" (os dois atributos): x_i = P(ĉ) no passe i;
  fórmula "ordinal±1" (só monk, escala ordinal): x_i = P(ĉ−1) + P(ĉ) + P(ĉ+1).
  *_reliability_norm: rel levada de [rel_min, 1 − α] para [0, 1] (linear e
  crescente; não muda a ordem). Com 2 classes, um "chute" (x = 0.5 em todos os
  passes) já vale ≈ 0.56: não compare a escala de um atributo com a do outro.
  ĉ é a predição determinística (eval); nos passes estocásticos só os Dropout
  ficam em train (BatchNorm em eval); dropout p = 0.2 (o do treino). A semente é
  reiniciada antes de cada modelo.

Métricas (as MESMAS para os dois atributos; nenhuma usa rótulo, mesmo que o
dataset tenha rótulo de algum atributo — não há acurácia):
  por (atributo, fórmula de confiabilidade, grupo, subconjunto):
    n, prob_pred_mean (prob. determinística da classe/janela predita),
    mc_agreement_mean (fração dos m passes cuja classe fica na classe/janela
    predita), subject_consistency (fração das fotos de cada pessoa que concorda
    com a predição majoritária dela; NaN se o dataset não identifica pessoas),
    rel_mean (bruta), rel_norm_mean/std/p10/p25/p50/p75/p90;
  distribuição das predições: fração de imagens prevista em cada classe (e a
  confiabilidade média das imagens previstas nela).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from preprocess import DetectionConfig, FaceNetEmbedder, INPUT_MODES, iter_images

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # raiz do projeto
BEST = ROOT / "best_macs"
MANIFEST = BEST / "manifest.csv"
NO_LABEL = -1                                        # imagem sem rótulo do dataset

# prefixo das colunas, classes (índice = saída do MAC) e se a escala é ordinal
ATTRIBUTES = {
    "monk": dict(prefix="mst", ordinal=True,
                 classes=json.loads((BEST / "monk_label_classes.json").read_text())),
    "gender": dict(prefix="gender", ordinal=False, classes=["Female", "Male"]),
}
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
METRIC_COLS = ["n", "prob_pred_mean", "mc_agreement_mean", "subject_consistency", "rel_mean",
               "rel_norm_mean", "rel_norm_std", *[f"rel_norm_p{int(q * 100)}" for q in QUANTILES]]
# parâmetros de leitura/recorte que precisam ser iguais entre os modelos "face"
DETECTION_KEYS = ("face_size", "det_size", "min_face_size", "margin_ratio", "full_image_fallback")


def add_common_args(p):
    p.add_argument("--mc-passes", type=int, default=100, help="m do paper.")
    p.add_argument("--alpha", type=float, default=0.5, help="α do paper.")
    p.add_argument("--seed", type=int, default=0, help="Semente dos padrões de dropout.")
    p.add_argument("--max-images", type=int, default=None, help="Amostra para teste rápido.")
    p.add_argument("--save-mc", action="store_true",
                   help="Grava as probabilidades dos m passes dos dois modelos (.npz).")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return p


def new_parser(description):
    return argparse.ArgumentParser(description=description,
                                   formatter_class=argparse.ArgumentDefaultsHelpFormatter)


def resolve_input_path(path):
    """Caminho de dados: absoluto; senão relativo ao diretório atual e, se não
    existir lá, à raiz do projeto (pasta que contém best_macs/)."""
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return path.resolve() if path.exists() else (ROOT / path).resolve()


def subsample(targets, max_images):
    """Amostra aleatória fixa (semente 0) de max_images alvos, na ordem original."""
    if not max_images or max_images >= len(targets):
        return targets
    rng = np.random.default_rng(0)
    return [targets[i] for i in sorted(rng.choice(len(targets), max_images, replace=False))]


def scores(attr):
    """[(nome da fórmula, prefixo das colunas)] de confiabilidade do atributo."""
    a = ATTRIBUTES[attr]
    out = [("exata", f"{a['prefix']}_")]
    if a["ordinal"]:
        out.append(("ordinal±1", f"{a['prefix']}_ord1_"))
    return out


# ----------------------------------------------------------------------------
# MAC (arquitetura idêntica à do treino: Monk/train_mac.py)
# ----------------------------------------------------------------------------

class Subnet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes if num_classes > 2 else 1)
        )

    def forward(self, x):
        return self.net(x)


class MultitaskModelPyTorch(nn.Module):
    def __init__(self, embedding_dim, num_classes_per_attr):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(embedding_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.2)
        )
        self.branches = nn.ModuleList([
            Subnet(num_classes) for num_classes in num_classes_per_attr
        ])

    def forward(self, x):
        shared_x = self.shared(x)
        return [branch(shared_x) for branch in self.branches]


# ----------------------------------------------------------------------------
# Modelos
# ----------------------------------------------------------------------------

def _resolve(path, base):
    """Caminho do manifest: absoluto, ou relativo a `base`."""
    path = Path(path)
    return path if path.is_absolute() else base / path


def _space(value):
    """Espaço de cor do manifest; vazio/NaN = descritor desligado."""
    return None if pd.isna(value) or str(value).strip() == "" else str(value).strip().lower()


def model_spec(attribute):
    """MAC, FaceNet e parâmetros de pré-processamento do atributo (manifest).

    mac_file e facenet_checkpoint: relativos a best_macs/ (ou absolutos).
    """
    row = pd.read_csv(MANIFEST).set_index("attribute").loc[attribute]
    mac = _resolve(row["mac_file"], BEST)
    facenet = _resolve(row["facenet_checkpoint"], BEST)
    for kind, p in (("MAC", mac), ("FaceNet", facenet)):
        if not p.is_file():
            raise FileNotFoundError(f"{attribute}: {kind} não encontrado: {p} "
                                    f"(veja best_macs/manifest.csv e o README)")
    mode = str(row["input_mode"]).strip()
    if mode not in INPUT_MODES:
        raise ValueError(f"{attribute}: input_mode {mode!r} inválido (use {INPUT_MODES})")
    return dict(attribute=attribute, mac=mac, facenet=facenet, input_mode=mode,
                variation=row.get("variation", ""), embedding_dim=int(row["embedding_dim"]),
                grid_size=int(row["grid_size"]), grid_space=_space(row["grid_space"]),
                hist_bins=int(row["hist_bins"]), hist_space=_space(row["hist_space"]),
                detection=dict(face_size=int(row["face_size"]), det_size=int(row["det_size"]),
                               min_face_size=int(row["min_face_size"]),
                               margin_ratio=float(row["margin_ratio"]),
                               full_image_fallback=str(row["full_image_fallback"]).strip()
                               .lower() in ("true", "1", "yes")))


def detection_config(specs):
    """Parâmetros de leitura/recorte, iguais para todos os modelos (uma leitura por imagem)."""
    face = [s for s in specs.values() if s["input_mode"] == "face"]
    ref = (face or list(specs.values()))[0]["detection"]
    for s in specs.values():
        keys = DETECTION_KEYS if s["input_mode"] == "face" else ("face_size",)
        diff = [k for k in keys if s["detection"][k] != ref[k]]
        if diff:
            raise ValueError(f"{s['attribute']}: parâmetros de recorte diferentes dos outros "
                             f"modelos ({', '.join(diff)}); não suportado numa única leitura.")
    return DetectionConfig(**ref)


def load_embedder(spec, device):
    emb = FaceNetEmbedder(spec["facenet"], device, spec["input_mode"],
                          grid_size=spec["grid_size"], grid_space=spec["grid_space"],
                          hist_bins=spec["hist_bins"], hist_space=spec["hist_space"])
    if emb.dim != spec["embedding_dim"]:
        raise ValueError(f"{spec['attribute']}: os parâmetros do manifest geram {emb.dim} "
                         f"dims, mas embedding_dim = {spec['embedding_dim']}")
    return emb


def load_mac(spec, device, dim):
    state = torch.load(spec["mac"], map_location=device, weights_only=True)
    n_out = state["branches.0.net.8.weight"].shape[0]
    model = MultitaskModelPyTorch(state["shared.0.weight"].shape[1],
                                  [n_out if n_out > 1 else 2]).to(device)
    model.load_state_dict(state)
    if dim != model.shared[0].in_features:
        raise ValueError(f"{spec['attribute']}: vetor com {dim} dims, MAC espera "
                         f"{model.shared[0].in_features}")
    n_classes = len(ATTRIBUTES[spec["attribute"]]["classes"])
    if max(n_out, 2) != n_classes:
        raise ValueError(f"{spec['attribute']}: MAC com {n_out} saídas para {n_classes} classes")
    return model.eval()


def class_probs(logits):
    """(N, K) probabilidades por classe; 1 logit (binário) -> [1 − σ, σ]."""
    if logits.shape[1] == 1:
        p = torch.sigmoid(logits[:, 0])
        return torch.stack([1 - p, p], dim=1)
    return torch.softmax(logits, dim=-1)


# ----------------------------------------------------------------------------
# Confiabilidade
# ----------------------------------------------------------------------------

def enable_mc_dropout(model):
    """eval() em tudo (BatchNorm com estatísticas do treino) e train() só nos Dropout."""
    model.eval()
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.train()


def mc_passes(model, X, m, seed):
    """Probabilidades determinísticas (N, K) e dos m passes com dropout (m, N, K)."""
    with torch.inference_mode():
        model.eval()
        det = class_probs(model(X)[0].float())
        enable_mc_dropout(model)
        torch.manual_seed(seed)
        mc = torch.stack([class_probs(model(X)[0].float()) for _ in range(m)])
        model.eval()
    return det, mc


def reliability(x, alpha):
    """x: (N, m) -> rel, (1/m) Σ x_i, (1/m²) Σ_i Σ_j |x_i − x_j|; cada um (N,)."""
    m = x.shape[1]
    mean = x.mean(dim=1)
    # Σ_{i,j} |x_i − x_j| = 2 Σ_k (2k − m + 1) x_(k), com x ordenado (k = 0..m−1)
    xs, _ = torch.sort(x, dim=1)
    k = torch.arange(m, device=x.device, dtype=x.dtype)
    pair = 2.0 * (xs * (2 * k - m + 1)).sum(dim=1) / m ** 2
    return (1 - alpha) * mean - alpha * pair, mean, pair


def reliability_bounds(alpha, m):
    """Limites exatos de rel para x_i ∈ [0, 1].

    Máximo: todos os x_i = 1 -> 1 − α. Mínimo: rel é côncava em x (média linear
    − α · soma convexa), logo está num vértice do hipercubo: k passes com x = 1 e
    m − k com x = 0, em que média = k/m e (1/m²)ΣΣ|x_i − x_j| = 2k(m − k)/m².
    """
    k = np.arange(m + 1)
    vertex = (1 - alpha) * k / m - alpha * 2 * k * (m - k) / m ** 2
    return float(vertex.min()), 1.0 - alpha


def normalize(rel, alpha, m):
    lo, hi = reliability_bounds(alpha, m)
    return ((rel - lo) / (hi - lo)).clamp(0.0, 1.0)


def score_columns(prefix, det, mc, window, alpha):
    """Colunas de uma fórmula: x_i = Σ das probabilidades dentro de `window` (N, K)."""
    m = mc.shape[0]
    x = (mc * window[None]).sum(dim=2).T                         # (N, m)
    rel, mean, pair = reliability(x, alpha)
    in_window = window.gather(1, mc.argmax(dim=2).T)             # (N, m): classe do passe ∈ janela
    return {f"{prefix}prob_pred": (det * window).sum(dim=1),
            f"{prefix}reliability": rel,
            f"{prefix}reliability_norm": normalize(rel, alpha, m),
            f"{prefix}mc_mean_pred": mean,                       # (1/m) Σ x_i
            f"{prefix}mc_pairwise_absdiff": pair,                # (1/m²) Σ Σ |x_i − x_j|
            f"{prefix}mc_std_pred": x.std(dim=1),
            f"{prefix}mc_agreement": in_window.float().mean(dim=1)}


def predict(attr, model, X, args):
    """Predição, probabilidades e confiabilidade(s) do atributo, por imagem."""
    a = ATTRIBUTES[attr]
    classes = np.asarray(a["classes"])
    det, mc = mc_passes(model, X, args.mc_passes, args.seed)
    pred = det.argmax(dim=1)                                     # ĉ
    k = torch.arange(det.shape[1], device=det.device)
    windows = {"exata": (k[None] == pred[:, None]).float(),
               "ordinal±1": ((k[None] - pred[:, None]).abs() <= 1).float()}
    p = a["prefix"]
    cols = {f"{p}_pred": classes[pred.cpu().numpy()],
            f"{p}_pred_mc": classes[mc.mean(dim=0).argmax(dim=1).cpu().numpy()]}
    for name, prefix in scores(attr):
        cols.update(score_columns(prefix, det, mc, windows[name], args.alpha))
    cols.update({f"{p}_prob_{c}": det[:, i] for i, c in enumerate(classes)})
    return {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in cols.items()}, mc


# ----------------------------------------------------------------------------
# Execução
# ----------------------------------------------------------------------------

def resolve_device(choice):
    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        print("CUDA indisponível, usando CPU.")
        return "cpu"
    return choice


def run_models(targets, dataset_name, args, tag):
    """targets: [(nome, caminho, subject_id, rótulo do dataset)].

    Retorna (DataFrame por imagem com image, subject, face_detected, label e as
    colunas dos dois atributos; {atributo: probabilidades MC}).
    face_detected é NaN se nenhum modelo usar o recorte do rosto (sem MTCNN).
    """
    device = resolve_device(args.device)
    specs = {a: model_spec(a) for a in ATTRIBUTES}
    cfg = detection_config(specs)
    embedders = {}
    for a, s in specs.items():
        print(f"[{tag}] {a}: MAC {s['mac'].name}\n[{tag}] {a}: FaceNet {s['facenet'].name} | "
              f"entrada={s['input_mode']}, grade={s['grid_space']}, "
              f"histograma={s['hist_space']}")
        embedders[a] = load_embedder(s, device)
    detect = any(s["input_mode"] == "face" for s in specs.values())

    names, subjects, labels, detected = [], [], [], []
    feats = {a: [] for a in specs}
    for crop_names, faces, fulls, sids, labs, det in iter_images(
            targets, cfg, device, args.output_dir, dataset_name, tag, detect=detect):
        images = {"face": np.stack(faces), "full": np.stack(fulls)}
        for a, s in specs.items():
            feats[a].append(embedders[a].embeddings(images[s["input_mode"]]))
        names += list(crop_names)
        subjects += list(sids)
        labels += list(labs)
        detected += [np.nan if d is None else bool(d) for d in det]
    del embedders
    if not names:
        raise SystemExit(f"[{tag}] nenhuma imagem pôde ser lida.")
    X = {a: torch.from_numpy(np.concatenate(v)).float().to(device) for a, v in feats.items()}
    n_det = sum(d is True for d in detected)
    print(f"[{tag}] {len(names)} imagens"
          + (f"; {n_det} com rosto detectado" if detect else "") + "; "
          + ", ".join(f"{a}: {x.shape[1]} dims" for a, x in X.items()))

    cols, mcs = {}, {}
    for a, s in specs.items():
        c, mcs[a] = predict(a, load_mac(s, device, X[a].shape[1]), X[a], args)
        cols.update(c)
    print(f"[{tag}] {args.mc_passes} passes estocásticos por modelo (α = {args.alpha}).")
    df = pd.DataFrame({"image": names, "subject": subjects, "face_detected": detected,
                       "label": labels, **cols})
    return df, mcs


def add_subject_consistency(df, has_subjects):
    """Predição majoritária de cada pessoa e se a foto concorda com ela (sem rótulo).
    Empate -> a primeira classe na ordem do atributo."""
    for attr, a in ATTRIBUTES.items():
        p = a["prefix"]
        if not has_subjects:
            df[f"{p}_subject_majority"] = np.nan
            df[f"{p}_agrees_subject_majority"] = np.nan
            continue
        order = {c: i for i, c in enumerate(a["classes"])}
        majority = df.groupby("subject")[f"{p}_pred"].agg(
            lambda s: max(s.unique(), key=lambda c: ((s == c).sum(), -order[c])))
        df[f"{p}_subject_majority"] = df["subject"].map(majority)
        df[f"{p}_agrees_subject_majority"] = df[f"{p}_pred"] == df[f"{p}_subject_majority"]
    return df


def ordered_columns(df, first):
    """Metadados, depois, por atributo: predição e confiabilidade(s) normalizada(s); o resto."""
    main = list(first)
    for attr, a in ATTRIBUTES.items():
        main += [f"{a['prefix']}_pred"] + [f"{s}reliability_norm" for _, s in scores(attr)]
    return df[main + [c for c in df.columns if c not in main]]


# ----------------------------------------------------------------------------
# Resumos
# ----------------------------------------------------------------------------

def metrics(d, attr, score_prefix):
    if d.empty:
        return {"n": 0}
    p = ATTRIBUTES[attr]["prefix"]
    r = d[f"{score_prefix}reliability_norm"]
    agree = d[f"{p}_agrees_subject_majority"].astype(float)
    return {"n": len(d),
            "prob_pred_mean": float(d[f"{score_prefix}prob_pred"].mean()),
            "mc_agreement_mean": float(d[f"{score_prefix}mc_agreement"].mean()),
            "subject_consistency": float(agree.mean()) if agree.notna().any() else np.nan,
            "rel_mean": float(d[f"{score_prefix}reliability"].mean()),
            "rel_norm_mean": float(r.mean()), "rel_norm_std": float(r.std()),
            **{f"rel_norm_p{int(q * 100)}": float(r.quantile(q)) for q in QUANTILES}}


def iter_groups(df, subsets, group_cols, has_subjects):
    """(grupo, subconjunto, linhas) — iguais para todos os atributos."""
    for name, mask in subsets:
        yield "subset", name, df[mask]
    for col in group_cols:
        for val, sub in df.groupby(col, sort=True):
            yield col, str(val), sub
    if has_subjects:
        for s, sub in df.groupby("subject", sort=False):
            yield "subject", str(s), sub


def summarize(df, subsets, group_cols, has_subjects):
    """(resumo por atributo/fórmula/grupo, distribuição das predições)."""
    rows, dist = [], []
    for attr, a in ATTRIBUTES.items():
        p = a["prefix"]
        for rel_name, sp in scores(attr):
            def add(group, subset, d):
                rows.append({"attribute": attr, "reliability": rel_name, "group": group,
                             "subset": subset, **metrics(d, attr, sp)})
            for group, subset, d in iter_groups(df, subsets, group_cols, has_subjects):
                add(group, subset, d)
            q = pd.qcut(df[f"{sp}reliability_norm"].rank(method="first"), 4,
                        labels=["Q1 (baixa)", "Q2", "Q3", "Q4 (alta)"])
            for lab, d in df.groupby(q, observed=True):
                add("rel_quartile", str(lab), d)

        for group, subset, d in iter_groups(df, subsets, group_cols, has_subjects):
            counts = d[f"{p}_pred"].value_counts()
            rel = d.groupby(f"{p}_pred")[f"{p}_reliability_norm"].mean()
            for c in a["classes"]:
                dist.append({"attribute": attr, "group": group, "subset": subset,
                             "predicted_class": c, "n": int(counts.get(c, 0)),
                             "pct": float(counts.get(c, 0) / len(d)) if len(d) else np.nan,
                             "rel_norm_mean": float(rel.get(c, np.nan))})
    summary = pd.DataFrame(rows)
    summary = summary[["attribute", "reliability", "group", "subset", *METRIC_COLS]]
    return summary, pd.DataFrame(dist)


def save_outputs(df, summary, dist, mcs, args, stem):
    out = args.output_dir
    df.to_csv(out / f"{stem}_predictions.csv", index=False, float_format="%.6f")
    summary.insert(2, "alpha", args.alpha)
    summary.insert(3, "mc_passes", args.mc_passes)
    summary.to_csv(out / f"{stem}_summary.csv", index=False, float_format="%.4f")
    dist.to_csv(out / f"{stem}_pred_distribution.csv", index=False, float_format="%.4f")
    if args.save_mc:
        np.savez_compressed(out / f"{stem}_mc_probs.npz", image=df["image"].to_numpy(),
                            **{a: m.cpu().numpy().astype(np.float16) for a, m in mcs.items()})
    return out / f"{stem}_predictions.csv"


def print_report(df, summary, dist, args, has_subjects, main_subset):
    pd.set_option("display.width", 200)
    lo, hi = reliability_bounds(args.alpha, args.mc_passes)
    print(f"\nrel bruta ∈ [{lo:.4f}, {hi:.4f}] -> normalizada para [0, 1]")
    cols = ["attribute", "reliability", "subset", "n", "prob_pred_mean", "mc_agreement_mean",
            "subject_consistency", "rel_norm_mean", "rel_norm_std", "rel_norm_p10",
            "rel_norm_p50", "rel_norm_p90"]
    for group, title in (("subset", "subconjuntos"), ("rel_quartile", "quartis de confiabilidade")):
        print(f"\n== {title} ==")
        print(summary[summary["group"] == group][cols].to_string(index=False, float_format="%.4f"))
    print(f"\n== distribuição das predições ({main_subset}) ==")
    d = dist[(dist["group"] == "subset") & (dist["subset"] == main_subset)]
    for attr in ATTRIBUTES:
        t = d[d["attribute"] == attr]
        print(f"{attr:>6}: " + "  ".join(f"{c}={pct:.3f}" for c, pct in
                                         zip(t["predicted_class"], t["pct"])))
    if has_subjects:
        print()
        for attr, a in ATTRIBUTES.items():
            for rel_name, sp in scores(attr):
                rho = df[[f"{sp}reliability_norm", f"{a['prefix']}_agrees_subject_majority"]] \
                    .astype(float).corr(method="spearman").iloc[0, 1]
                print(f"Spearman(confiabilidade {attr} {rel_name}, concorda com a maioria "
                      f"do indivíduo) = {rho:.3f}")
