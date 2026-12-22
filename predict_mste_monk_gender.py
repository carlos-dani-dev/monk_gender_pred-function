"""Rotula cada imagem do MST-E quanto ao tom de pele (MST) e ao gênero, com os
melhores modelos de cada atributo (best_macs/manifest.csv), e calcula a
confiabilidade de predição de cada modelo (MAAD-Face). Modelos, fórmulas e
métricas: mac_reliability.py; pré-processamento: preprocess.py.

As métricas são as mesmas para os dois atributos e nenhuma usa rótulo (não há
acurácia), embora o MST-E traga o MST de cada pessoa (gravado só como metadado,
coluna mst_true). O MST-E identifica as pessoas (19), então a consistência por
indivíduo é calculada para os dois atributos.

Grupos do resumo: subconjuntos (mste, mste-g = golden, face_detected, no_face),
pose, iluminação, quartis de confiabilidade e indivíduo.

Saídas (--output-dir, padrão Monk_Gender_pred-func/outputs/):
  mste_monk_gender_predictions.csv        uma linha por imagem
  mste_monk_gender_summary.csv            métricas por atributo, fórmula e grupo
  mste_monk_gender_pred_distribution.csv  fração prevista em cada classe, por grupo
  mste_no_face.txt                        imagens sem rosto detectado (monk usou a imagem inteira)
  mste_monk_gender_mc_probs.npz           (opcional, --save-mc)

MST-E: só avaliação (a licença proíbe treinar modelos). Vídeos (.mp4) e RAW
(.dng) são ignorados; as golden (MSTE-G, 1 por indivíduo) são marcadas.

Uso (env conda "mac"), a partir da raiz MassivAttClassifier:
  python Monk_Gender_pred-func/predict_mste_monk_gender.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # módulos vizinhos, mesmo com python -P/-I
import mac_reliability as mr  # noqa: E402

DEFAULT_MSTE = mr.ROOT / "datasets" / "mst-e_data" / "mst-e_data"
TAG = "mste-monk-gender"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}  # vídeos (.mp4) e RAW (.dng) ficam de fora


def mste_targets(root, max_images=None):
    """Imagens do MST-E pelo CSV oficial (mesma lista do Monk/mac_on_mste.py).

    Retorna ([(nome, caminho, subject, MST)], conjunto das golden). As golden
    (1 por indivíduo) entram mesmo se faltarem no CSV de detalhes e são sempre
    mantidas na amostra de --max-images.
    """
    root = Path(root)
    details = pd.read_csv(root / "mst-e_image_details.csv")
    details["image_ID"] = details["image_ID"].astype(str).str.strip()
    details = details.drop_duplicates(["subject_name", "image_ID"])  # o CSV tem linhas repetidas
    subject_mst = details.groupby("subject_name")["MST"].first().astype(int).to_dict()

    targets, skipped = [], 0
    for r in details.itertuples(index=False):
        path = root / r.subject_name / r.image_ID
        if Path(r.image_ID).suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
            skipped += 1
            continue
        name = f"{r.subject_name}/{r.image_ID}"
        targets.append((name, str(path), r.subject_name, subject_mst[r.subject_name]))

    golden_csv = pd.read_csv(root / "golden_and_adversarial_mst-e_image_ids.csv")
    golden, known = set(), {t[0] for t in targets}
    for r in golden_csv.itertuples(index=False):
        name = f"{r.subject}/{str(r.golden_image_id).strip()}"
        path = root / name
        if not path.is_file():
            print(f"[{TAG}] AVISO: imagem golden não encontrada: {path}")
            continue
        golden.add(name)
        if name not in known:
            targets.append((name, str(path), r.subject, subject_mst[r.subject]))

    if max_images:
        sampled = mr.subsample([t for t in targets if t[0] not in golden], max_images)
        targets = sampled + [t for t in targets if t[0] in golden]
    print(f"[{TAG}] {len(targets)} imagens ({skipped} vídeos/RAW/ausentes ignorados); "
          f"{len(golden)} golden (MSTE-G).")
    return targets, golden


def main():
    p = mr.new_parser(__doc__.split("\n")[0])
    p.add_argument("--mste-root", type=Path, default=DEFAULT_MSTE)
    p.add_argument("--output-dir", type=Path, default=mr.HERE / "outputs")
    args = mr.add_common_args(p).parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    args.mste_root = mr.resolve_input_path(args.mste_root)
    targets, golden = mste_targets(args.mste_root, args.max_images)
    details = pd.read_csv(args.mste_root / "mst-e_image_details.csv")
    details["image_ID"] = details["image_ID"].astype(str).str.strip()
    details = details.drop_duplicates(["subject_name", "image_ID"])
    details["name"] = details["subject_name"] + "/" + details["image_ID"]
    details = details.set_index("name")[["pose", "lighting", "mask"]]

    df, mcs = mr.run_models(targets, "mste", args, TAG)
    df = df.rename(columns={"label": "mst_true"})      # metadado do dataset; não entra nas métricas
    df["golden"] = df["image"].isin(golden)
    df = df.join(details, on="image")
    df = mr.add_subject_consistency(df, has_subjects=True)
    df = mr.ordered_columns(df, ["image", "subject", "golden", "face_detected", "pose",
                                 "lighting", "mask", "mst_true"])

    subsets = [("mste", df.index == df.index), ("mste-g", df["golden"])]
    if df["face_detected"].notna().all():
        det = df["face_detected"].astype(bool)
        subsets += [("face_detected", det), ("no_face (imagem inteira no monk)", ~det)]
    summary, dist = mr.summarize(df, subsets, ["pose", "lighting"], has_subjects=True)
    out_csv = mr.save_outputs(df, summary, dist, mcs, args, "mste_monk_gender")
    mr.print_report(df, summary, dist, args, has_subjects=True, main_subset="mste")
    print(f"[{TAG}] gravado: {out_csv}")


if __name__ == "__main__":
    main()
