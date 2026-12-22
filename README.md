# Gestalt

Official implementation of Gestalt for histopathology image synthesis from spatial gene
expression.

## Installation

```bash
pip install -r requirements.txt
```

A CUDA GPU and a Hugging Face token are required. Configure the data and checkpoint paths:

```bash
export HF_TOKEN=...
export GESTALT_RAW=/path/to/raw
export SPATIALGENE_OUT=/path/to/tiles
export SPATIALGENE_CKPT=/path/to/checkpoints
```

`gestalt.data.tiles` and `gestalt.data.extract_fm` fall back to `GESTALT_OUT` when
`SPATIALGENE_OUT` is unset.

## Data preparation

Download the required cohorts:

```bash
python -m gestalt.data.download --cohort hest-lung
python -m gestalt.data.download --cohort hest-breast
python -m gestalt.data.download --cohort xenium
```

Prepare selected HEST samples:

```bash
python -m gestalt.data.preprocess_hest \
    --samples NCBI856,NCBI857,NCBI858 \
    --root "$GESTALT_RAW" \
    --out "$SPATIALGENE_OUT"
```

Prepare Xenium C1, C2, and P1 at native 40x resolution:

```bash
python -m gestalt.data.tiles \
    --slides C1 C2 \
    --layout overlap \
    --target-umpp 0.25 \
    --root "$GESTALT_RAW"

python -m gestalt.data.tiles \
    --slides P1 \
    --layout overlap \
    --target-umpp 0.25 \
    --root "$GESTALT_RAW" \
    --coords-parquet /path/to/Xenium_Prime_Human_Skin_FFPE_cells.parquet
```

For the single-cell protocol:

```bash
python -m gestalt.data.tiles \
    --slides C1 C2 P1 \
    --layout singlecell \
    --target-umpp 0.25 \
    --root "$GESTALT_RAW"
```

UNI2-h embeddings are extracted during tiling. To use another foundation model:

```bash
python -m gestalt.data.extract_fm --slides C1 C2 P1 --fm conch
```

Supported values of `--fm` are `uni2h`, `uni_v1`, `conch`, and `virchow2`.

### GeneFlow protocol correspondence

For the C1/C2/P1 comparison, we follow GeneFlow's released seeded 80/20
training/validation split. The corresponding implementation is pinned to the
exact GeneFlow revision used for comparison:
[rectified_main.py, lines 279--285](https://github.com/wangmengbo/GeneFlow/blob/54dfee881845dc39d63d7269db1f801b733a77c6/rectified/rectified_main.py#L279-L285).
Our implementation is in [`gestalt/tile256/dataset.py`](gestalt/tile256/dataset.py);
`--split-seed 0` fixes membership across runs, while `--seed` and
`--train-seed` control mapper and adapter randomness, respectively.

## Train the mapper

```bash
LUNG=NCBI856,NCBI857,NCBI858,NCBI859,NCBI860,NCBI861,NCBI864,NCBI865,NCBI866,NCBI867,NCBI870,NCBI873,NCBI875,NCBI880,NCBI881,NCBI882

python -m gestalt.tile256.train_mapper \
    --samples "$LUNG" \
    --test-sample NCBI875 \
    --fm uni2h \
    --pairbias-k 8 \
    --split-seed 0 \
    --seed 42 \
    --snapshot-every 4
```

## Adapt the decoder

```bash
python -m gestalt.tile256.lora \
    --samples "$LUNG" \
    --test-sample NCBI875 \
    --fm uni2h \
    --rank 32 \
    --alpha 64 \
    --steps 8000 \
    --save-every 8000 \
    --split-seed 0 \
    --train-seed 42
```

## Benchmark

```bash
python -m gestalt.tile256.benchmark \
    --full-sample \
    --samples "$LUNG" \
    --test-sample NCBI875 \
    --sample NCBI875 \
    --fm uni2h \
    --pairbias-k 8 \
    --split-seed 0 \
    --seed 42 \
    --sampling-seed 42 \
    --seed-check \
    --mapper-ckpt "$SPATIALGENE_CKPT/<mapper>.pt" \
    --pixcell-lora "$SPATIALGENE_CKPT/<adapter>/step_8000"
```

For the reported three-seed evaluation, use seeds `7`, `42`, and `13`. Keep
`--split-seed 0` fixed and use the run seed for the other seed arguments.

## 1024px region synthesis

```bash
python -m gestalt.region1024.train \
    --samples C1 \
    --out "$SPATIALGENE_OUT" \
    --ckpt "$SPATIALGENE_CKPT" \
    --readout-decay 50 \
    --train-overlap-stride 2 \
    --test-overlap-stride 1

python -m gestalt.region1024.benchmark \
    --ckpt-path "$SPATIALGENE_CKPT/<1024-mapper>.pt" \
    --sample C1 \
    --out "$SPATIALGENE_OUT" \
    --pixcell-lora "$SPATIALGENE_CKPT/<pixcell-1024-adapter>/step_8000" \
    --train-overlap-stride 2 \
    --test-overlap-stride 1 \
    --guidance 1.5
```

## License

See [LICENSE](LICENSE).
