# Rotulação de tom de pele (MST) e gênero com confiabilidade de predição

Rotula cada imagem de um dataset quanto ao **tom de pele na escala Monk (MST 1–10)**
e ao **gênero (Female/Male)**, com os melhores modelos de cada atributo, e calcula
para cada predição a **confiabilidade** proposta no MAAD-Face (Terhörst et al.,
IEEE TIFS 2021, Seção III-B).

Os scripts não usam rótulos e não reportam acurácia: o objetivo é rotular e dizer
o quanto cada rótulo é confiável. As métricas são as mesmas para os dois atributos.

| Arquivo | Para quê |
|---|---|
| `predict_dataset_monk_gender.py` | **Qualquer dataset**: uma pasta de imagens (busca recursiva) |
| `predict_mste_monk_gender.py` | MST-E, usando os metadados oficiais (pose, iluminação, imagens *golden*) |
| `mac_reliability.py` | Núcleo comum: modelos, confiabilidade, métricas e relatórios |
| `preprocess.py` | Leitura, recorte do rosto (MTCNN), FaceNet e descritores CIELAB: cópia fiel do pipeline de treino |

---

## 1. Estrutura esperada

O código é autossuficiente: além dos pacotes do `pip`, precisa só da pasta
`best_macs/` ao lado desta. A estrutura é:

```
<raiz>/
├── best_macs/
│   ├── manifest.csv                                   modelos e parâmetros de pré-processamento de cada atributo
│   ├── monk_label_classes.json                        rótulo MST de cada saída do MAC
│   ├── monk_mac_..._fold3.pth                         MAC do MST          (~5 MB)
│   ├── monk_facenet_ft_aug_nophoto_ep50_fold3.pt      FaceNet do MST      (112 MB)
│   ├── gender_mac_..._fold0.pth                       MAC do gênero       (~3 MB)
│   └── gender_facenet_gsup_ep30_k4_full_fold0.pt      FaceNet do gênero   (112 MB)
├── Monk_Gender_pred-func/                             esta pasta
└── datasets/                                          seus dados (não versionados)
```

**Os dois checkpoints do FaceNet (112 MB cada) passam do limite de 100 MB por
arquivo do GitHub.** Eles precisam ir por Git LFS ou ser obtidos à parte (por
exemplo, como anexo de uma *Release*) e colocados em `best_macs/`. Se ficarem em
outro lugar, ajuste a coluna `facenet_checkpoint` do manifest, que aceita
caminhos absolutos ou relativos a `best_macs/`.

## 2. Instalação

Python 3.10+ (testado com 3.11). GPU NVIDIA recomendada; a CPU funciona, só que
mais devagar.

```bash
# 1) PyTorch para a sua máquina (https://pytorch.org/get-started/locally/). Ex.: CUDA 12.1
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 2) facenet-pytorch SEM dependências: a versão 2.6.0 declara exigir torch<2.3 e
#    numpy<2 e, sem --no-deps, rebaixaria o PyTorch instalado acima
pip install facenet-pytorch==2.6.0 --no-deps

# 3) O resto
pip install -r Monk_Gender_pred-func/requirements.txt
```

## 3. Execução

Os exemplos partem da raiz (a pasta que contém `best_macs/`). Caminhos de dados
relativos são procurados primeiro no diretório atual e depois na raiz.

### Qualquer dataset

Edite o bloco de configuração **no topo** de `predict_dataset_monk_gender.py`:

```python
DATASET_PATH = "datasets/FairFace/fairface-img-margin025-trainval/val"  # absoluto ou relativo à raiz
SUBJECT_FROM_FOLDER = False   # True se cada pasta de imagens for UMA pessoa
OUTPUT_DIR = None             # None -> Monk_Gender_pred-func/outputs/<nome da pasta>/
```

e rode:

```bash
python Monk_Gender_pred-func/predict_dataset_monk_gender.py
```

ou passe tudo pela linha de comando, que tem prioridade sobre o bloco:

```bash
python Monk_Gender_pred-func/predict_dataset_monk_gender.py \
    --dataset-path datasets/meu_dataset --subject-from-folder
```

- As imagens (`jpg, jpeg, png, bmp, webp, gif, tif, tiff`) são buscadas em todas
  as subpastas. Arquivos ocultos e pastas `__MACOSX` são ignorados.
- **`SUBJECT_FROM_FOLDER`**: use `True` (ou `--subject-from-folder`) quando cada
  pasta contiver as fotos de uma única pessoa (ex.: `subject_0/`, `subject_1/`).
  Isso ativa a consistência por indivíduo. Com `False`, cada imagem conta como uma
  pessoa diferente.
- A primeira subpasta de cada imagem vira um grupo do resumo (ex.: `train/` e
  `val/`) quando há entre 2 e `MAX_FOLDER_GROUPS` (50) subpastas.

### MST-E

```bash
python Monk_Gender_pred-func/predict_mste_monk_gender.py --mste-root datasets/mst-e_data/mst-e_data
```

Usa o CSV oficial do MST-E (vídeos `.mp4` e RAW `.dng` ficam de fora), marca as
imagens *golden* e agrupa por pose e iluminação. O MST do dataset é gravado na
coluna `mst_true` apenas como metadado; ele não entra em nenhuma métrica.

### Opções

| Opção | Padrão | Descrição |
|---|---|---|
| `--mc-passes` | 100 | *m*: número de passes estocásticos (dropout ativo) por modelo |
| `--alpha` | 0.5 | α da fórmula de confiabilidade |
| `--seed` | 0 | semente dos padrões de dropout |
| `--max-images` | todas | amostra aleatória fixa, para testes rápidos |
| `--save-mc` | desligado | grava as probabilidades dos *m* passes (`.npz`) |
| `--device` | auto | `auto`, `cuda` ou `cpu` |
| `--output-dir` | `outputs/<dataset>/` | pasta de saída |

Tempo de referência (RTX 2080 Ti): ~1,5 min para as 1.487 imagens do MST-E.

## 4. Modelos

| Atributo | Entrada | Vetor (blocos com norma L2 = 1) | MAC |
|---|---|---|---|
| MST | recorte do rosto (MTCNN, margem 0,25, 160×160); sem rosto detectado, a imagem inteira | FaceNet fine-tunado no STW (512) + grade L\*a\*b\* (96) + histograma L\*a\*b\* (768) = 1376 | 10 classes (softmax) |
| Gênero | imagem inteira redimensionada (160×160) | FaceNet fine-tunado no FairFace (512) + grade L\*a\*b\* (96) = 608 | binário: σ = P(Male) |

Cada imagem é lida uma única vez: o recorte e a imagem inteira saem da mesma
leitura. Tudo o que define cada modelo está em `best_macs/manifest.csv`, uma
linha por atributo (`monk`, `gender`):

| Coluna | Significado |
|---|---|
| `mac_file`, `facenet_checkpoint` | arquivos do MAC e do FaceNet (relativos a `best_macs/` ou absolutos) |
| `input_mode` | `face` (recorte do rosto) ou `full` (imagem inteira) |
| `face_size` | lado do recorte / da imagem redimensionada (160) |
| `det_size`, `min_face_size`, `margin_ratio`, `full_image_fallback` | detecção (MTCNN num canvas de 480 px, rosto mínimo de 20 px), margem do recorte e uso da imagem inteira sem rosto |
| `grid_size`, `grid_space` | grade de cor: média e desvio por célula (4×4) no espaço indicado; vazio desliga |
| `hist_bins`, `hist_space` | histograma de cor por canal (256 bins); vazio desliga |
| `embedding_dim` | dimensão esperada do vetor (conferida na carga) |
| `variation`, `finetune`, `fold`, `source_mac`, `source_facenet` | só informativas: de qual experimento os arquivos vieram |

Os parâmetros precisam ser os do treino do modelo: o MAC só funciona com vetores
iguais aos que viu no treino. O `preprocess.py` é uma cópia fiel do pipeline de
treino (a origem de cada função está no cabeçalho do arquivo). Altere-o apenas
se o pipeline de treino mudar, e revalide.

Desempenho de referência (avaliado à parte, com rótulos):

| Modelo | Conjunto | Resultado |
|---|---|---|
| MST | MST-E (1.487 imagens) | Acc 0,328 · OOAcc (±1 tom) 0,739 · wOOAcc 0,683 |
| Gênero | FairFace val oficial (10.954 imagens, não vistas no treino) | Acc 0,919 · bAcc 0,919 · pior raça 0,862 |

## 5. Confiabilidade

Para cada imagem e cada modelo, o MAC roda *m* = 100 vezes com dropout ativo,
cada vez com um padrão diferente:

$$\mathrm{rel}(x) = \frac{1-\alpha}{m}\sum_i x_i \;-\; \frac{\alpha}{m^2}\sum_i\sum_j |x_i - x_j|, \qquad \alpha = 0{,}5$$

O primeiro termo é a confiança média; o segundo penaliza a variação entre os passes.

| Fórmula | Atributo | x<sub>i</sub> no passe *i* | Colunas |
|---|---|---|---|
| exata | MST e gênero | probabilidade da classe predita ĉ | `mst_reliability*`, `gender_reliability*` |
| ordinal±1 | só MST | P(ĉ−1) + P(ĉ) + P(ĉ+1): confiança de que o tom está a no máximo 1 de ĉ | `mst_ord1_reliability*` |

- **ĉ** é a predição normal do modelo, sem dropout. Nos passes estocásticos só os
  Dropout ficam ativos; as BatchNorm continuam com as estatísticas do treino. O
  dropout é p = 0,2, o mesmo do treino.
- **`*_reliability_norm`** leva o valor bruto de [rel<sub>min</sub>, 1 − α] para
  [0, 1]. Com α = 0,5 e *m* = 100, a faixa bruta é [−0,0625; 0,5]. A conversão é
  linear e crescente: não muda a ordem entre as imagens.
- **Não compare a escala entre os atributos.** No gênero, que tem 2 classes, um
  "chute" (x = 0,5 em todos os passes) já vale ≈ 0,56 normalizado.
- A confiabilidade serve para **ordenar e filtrar** imagens, não como
  probabilidade de acerto. No MST-E, as 10% mais confiáveis pela fórmula
  ordinal±1 têm OOAcc de 0,97, contra 0,74 no total.

## 6. Saídas

Com `<stem>` = `<nome do dataset>_monk_gender`:

| Arquivo | Conteúdo |
|---|---|
| `<stem>_predictions.csv` | uma linha por imagem |
| `<stem>_summary.csv` | métricas por atributo, fórmula de confiabilidade, grupo e subconjunto |
| `<stem>_pred_distribution.csv` | fração de imagens prevista em cada classe, por grupo, e a confiabilidade média delas |
| `<nome>_no_face.txt` | imagens sem rosto detectado (o MST usou a imagem inteira) |
| `<stem>_mc_probs.npz` | com `--save-mc`: probabilidades dos *m* passes |

Principais colunas de `<stem>_predictions.csv` (`<a>` = `mst` ou `gender`):

| Coluna | Significado |
|---|---|
| `image`, `folder`, `subject`, `face_detected` | identificação e metadados |
| `<a>_pred` | classe predita (MST 1–10; Female/Male) |
| `<a>_reliability_norm` | confiabilidade em [0, 1] (`mst_ord1_reliability_norm`: versão ordinal±1) |
| `<a>_reliability` | confiabilidade bruta (escala do paper) |
| `<a>_prob_pred` | probabilidade da classe predita, sem dropout |
| `<a>_mc_mean_pred`, `<a>_mc_pairwise_absdiff` | os dois termos da fórmula: (1/m)Σx<sub>i</sub> e (1/m²)ΣΣ\|x<sub>i</sub>−x<sub>j</sub>\| |
| `<a>_mc_std_pred` | desvio-padrão de x<sub>i</sub> entre os passes |
| `<a>_mc_agreement` | fração dos passes cuja classe fica na classe (ou janela ±1) predita |
| `<a>_pred_mc` | classe pela média dos passes |
| `<a>_prob_<classe>` | probabilidade de cada classe, sem dropout |
| `<a>_subject_majority`, `<a>_agrees_subject_majority` | predição mais comum da pessoa e se a imagem concorda com ela (só com indivíduos identificados) |

Métricas do `<stem>_summary.csv` (iguais para os dois atributos):
- `n`;
- `prob_pred_mean`, `mc_agreement_mean`;
- `subject_consistency`: fração das fotos de cada pessoa que concorda com a
  predição mais comum dela; NaN se o dataset não identifica pessoas;
- `rel_mean`: média da confiabilidade bruta;
- `rel_norm_mean`, `rel_norm_std` e os percentis `rel_norm_p10` … `rel_norm_p90`.

Os grupos são: subconjuntos (todas, com rosto, sem rosto), subpasta, quartil de
confiabilidade e indivíduo.

## 7. Cuidados

- **Imagens vistas no treino** têm predições otimistas. O MST foi treinado no STW
  (que inclui imagens de CASIA-Face-Africa, CASIA-FaceV5, LFW, CelebA, Faces94/95,
  Brazilian Faces e 1.031 do FairFace train). O gênero foi treinado no FairFace
  train. Para o FairFace, use o split `val`.
- **Reprodutibilidade:**
  - Os padrões de dropout dependem de quais imagens estão na execução. Por isso a
    confiabilidade da mesma imagem varia cerca de 0,01 entre execuções com
    conjuntos diferentes; a ordem entre as imagens se mantém.
  - O recorte do MTCNN pode mudar em poucas imagens conforme a divisão em lotes.
- **MST-E**: a licença permite só avaliação (proibido treinar modelos). As saídas
  ficam em `outputs/`, que está no `.gitignore`.
