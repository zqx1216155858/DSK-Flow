# DSK-Flow

Unpaired all-in-one image restoration for haze, rain, and snow. Powered by Stability AI.

## Install

Use Python 3.9 and a CUDA GPU. Run the commands from this directory.
The example uses PyTorch 2.8 with CUDA 12.9.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
```

The first run downloads SD-Turbo. To use a local copy, add
`--backbone /path/to/sd-turbo` to either command. Training also downloads
the pretrained VGG and CLIP weights.

## Train

Put degraded images in `data/train_A` and clean images in `data/train_B`.
The folders are sampled independently. Each image must be at least 128 × 128.

```bash
python train.py --data data --output runs/dskflow
```

Training runs for 100,000 steps and saves a checkpoint every 10,000 steps.
Use `--steps` and `--save-every` to change these values.
The duplicate-parameter warning in PyTorch 2.8 is expected. The optimizer
retains the original LoRA parameter order and repetitions.

## Test

Download the [WeatherBench checkpoint](https://github.com/zqx1216155858/DSK-Flow/releases/tag/v1.0.0)
and extract the archive in the repository root to create `weights/DSK-Flow.pkl`.
Use a fresh output directory for each run. The input can be one image or a folder.

```bash
python infer.py --input example.jpg --output results/example
python infer.py --input data/test_A --output results/weatherbench --reference data/test_B
```

The optional reference folder must contain clean images with matching filename
stems and dimensions. To reproduce **20.67 dB** mean RGB PSNR, process all 600
WeatherBench images (`001`–`600`) together in one run.

To test your own checkpoint, add `--weights runs/dskflow/DSK-Flow-100000.pkl`.
