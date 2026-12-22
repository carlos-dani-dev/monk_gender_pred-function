# ============================================================================
# CONFIGURAÇÃO — edite aqui (ou passe pela linha de comando, que tem prioridade)
# ============================================================================

# Pasta do dataset. As imagens são buscadas recursivamente em todas as subpastas.
# Caminho absoluto, ou relativo ao diretório atual / à raiz do projeto. Ex.:
#   DATASET_PATH = "datasets/FairFace/fairface-img-margin025-trainval/val"
DATASET_PATH = ""

# True se cada pasta que contém as imagens for UMA pessoa (ex.: subject_0/,
# subject_1/, ...). Ativa a consistência por indivíduo. False: cada imagem é
# tratada como uma pessoa diferente e a consistência fica vazia (NaN).
SUBJECT_FROM_FOLDER = False

# Pasta de saída. None -> Monk_Gender_pred-func/outputs/<nome da pasta do dataset>/
OUTPUT_DIR = None

# Extensões aceitas (vídeos e RAW ficam de fora).
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}

# A 1ª subpasta de cada imagem vira o grupo "folder" no resumo (ex.: train/val)
# se houver entre 2 e este número de subpastas distintas.
MAX_FOLDER_GROUPS = 50

# ============================================================================
# Rotula cada imagem de um dataset qualquer quanto ao tom de pele (MST) e ao
# gênero, com os melhores modelos de cada atributo (best_macs/manifest.csv), e
# calcula a confiabilidade de predição de cada modelo (MAAD-Face). Modelos,
# fórmulas e métricas: mac_reliability.py — as mesmas do predict_mste_monk_gender.py,
# iguais para os dois atributos e sem uso de rótulo (não há acurácia).
#
# Grupos do resumo: subconjuntos (todas, face_detected, no_face), 1ª subpasta
# ("folder", ver MAX_FOLDER_GROUPS), quartis de confiabilidade e, com
# SUBJECT_FROM_FOLDER, indivíduo.
#
# Saídas (em OUTPUT_DIR), com <nome> = nome da pasta do dataset:
#   <nome>_monk_gender_predictions.csv        uma linha por imagem
#   <nome>_monk_gender_summary.csv            métricas por atributo, fórmula e grupo
#   <nome>_monk_gender_pred_distribution.csv  fração prevista em cada classe, por grupo
#   <nome>_no_face.txt                        imagens sem rosto detectado (monk usou a imagem inteira)
#   <nome>_failed_decode.txt                  imagens que não puderam ser lidas (se houver)
#   <nome>_monk_gender_mc_probs.npz           (opcional, --save-mc)
#
# Uso (env conda "mac"), a partir da raiz MassivAttClassifier:
#   python Monk_Gender_pred-func/predict_dataset_monk_gender.py
#   python Monk_Gender_pred-func/predict_dataset_monk_gender.py --dataset-path <pasta> [--subject-from-folder]
#
# Atenção ao interpretar: imagens que os modelos viram no treino (STW para o
# monk; FairFace train para o gênero) terão predições otimistas.
# ============================================================================

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # módulos vizinhos, mesmo com python -P/-I
import mac_reliability as mr  # noqa: E402

TAG = "dataset-monk-gender"
SKIP_DIRS = {"__MACOSX"}


def list_targets(root, subject_from_folder, max_images):
    """[(nome relativo, caminho, subject_id, sem rótulo)], em ordem de caminho."""
    paths = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                   and not p.name.startswith(".")
                   and not SKIP_DIRS & set(p.relative_to(root).parts))
    targets = []
    for p in paths:
        rel = p.relative_to(root).as_posix()
        subject = p.parent.relative_to(root).as_posix() if subject_from_folder else rel
        targets.append((rel, str(p), subject, mr.NO_LABEL))
    print(f"[{TAG}] {len(targets)} imagens em {root}")
    return mr.subsample(targets, max_images)


def main():
    p = mr.new_parser("Rotula MST e gênero + confiabilidade (MAAD-Face) em um dataset qualquer.")
    p.add_argument("--dataset-path", default=DATASET_PATH,
                   help="Pasta das imagens (padrão: DATASET_PATH no topo do arquivo).")
    p.add_argument("--subject-from-folder", action=argparse.BooleanOptionalAction,
                   default=SUBJECT_FROM_FOLDER,
                   help="Cada pasta de imagens é uma pessoa (padrão: SUBJECT_FROM_FOLDER).")
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    args = mr.add_common_args(p).parse_args()

    if not args.dataset_path:
        raise SystemExit("Informe o caminho do dataset em DATASET_PATH (topo do arquivo) "
                         "ou com --dataset-path.")
    root = mr.resolve_input_path(args.dataset_path)
    if not root.is_dir():
        raise SystemExit(f"Pasta do dataset não encontrada: {root}")
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", root.name)
    args.output_dir = Path(args.output_dir) if args.output_dir else mr.HERE / "outputs" / name
    args.output_dir.mkdir(parents=True, exist_ok=True)
    has_subjects = bool(args.subject_from_folder)

    targets = list_targets(root, has_subjects, args.max_images)
    if not targets:
        raise SystemExit(f"Nenhuma imagem ({', '.join(sorted(IMAGE_EXTENSIONS))}) em {root}")

    df, mcs = mr.run_models(targets, name, args, TAG)
    df = df.drop(columns="label")
    if not has_subjects:
        df = df.drop(columns="subject")
    parts = df["image"].str.split("/")
    df.insert(1, "folder", [q[0] if len(q) > 1 else "." for q in parts])
    df = mr.add_subject_consistency(df, has_subjects)
    df = mr.ordered_columns(df, ["image", "folder", *(["subject"] if has_subjects else []),
                                 "face_detected"])

    subsets = [("todas", df.index == df.index)]
    if df["face_detected"].notna().all():
        det = df["face_detected"].astype(bool)
        subsets += [("face_detected", det), ("no_face (imagem inteira no monk)", ~det)]
    n_folders = df["folder"].nunique()
    groups = ["folder"] if 2 <= n_folders <= MAX_FOLDER_GROUPS else []
    summary, dist = mr.summarize(df, subsets, groups, has_subjects)
    out_csv = mr.save_outputs(df, summary, dist, mcs, args, f"{name}_monk_gender")
    mr.print_report(df, summary, dist, args, has_subjects, main_subset="todas")
    print(f"[{TAG}] gravado: {out_csv}")


if __name__ == "__main__":
    main()
