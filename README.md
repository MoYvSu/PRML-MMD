# Multimodal YOLO11

This project performs object detection using RGB, infrared, and depth images. Data, model, and output paths are relative to the project root.

## Environment Setup

Choose the default CPU installation or the optional NVIDIA GPU installation. The examples pin PyTorch 2.8.0 and torchvision 0.23.0, which support Python 3.9.

### Create a Virtual Environment

Run the following commands in Windows PowerShell:

```powershell
cd D:\FLProjects\MMD_baseline
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

The execution policy change applies only to the current PowerShell session. If `.venv` already exists and is active, skip creating it again.

### Default: CPU Installation

No NVIDIA GPU is required. Install PyTorch explicitly from the CPU package index:

```powershell
python -m pip install torch==2.8.0+cpu torchvision==0.23.0+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

Set the shared device in `multimodal_config.py` for training, validation, and testing:

```python
DEVICE = "cpu"
```

CPU training is slow. For an initial check, use `epochs=1`, `batch=1`, `imgsz=640`, and `workers=0`.

### Optional: NVIDIA GPU Installation

A supported NVIDIA GPU and compatible driver are required. Check the GPU model and the CUDA version supported by the driver:

```powershell
nvidia-smi
```

The following example uses CUDA 12.6. The `CUDA Version` reported by `nvidia-smi` indicates the highest CUDA version supported by the driver and should be 12.6 or later for this example. The GPU model must also be supported by this PyTorch/CUDA combination.

```powershell
python -m pip install torch==2.8.0+cu126 torchvision==0.23.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e .
```

If the CPU versions above are already installed, the GPU installation command replaces them. Recreating the virtual environment is unnecessary. A separate CUDA Toolkit installation is usually unnecessary.

For other GPUs or drivers, consult the [PyTorch installation guide](https://pytorch.org/get-started/locally/) and [previous version instructions](https://pytorch.org/get-started/previous-versions/). Choose compatible PyTorch, torchvision, Python, and CUDA versions together; changing only the CUDA index suffix may select an unsupported combination.

After installation, you can check the installed version and GPU availability:

```powershell
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

The GPU example should report `2.8.0+cu126`, `12.6`, and `True`. The CPU example should report `2.8.0+cpu`, `None`, and `False`.

Once the GPU is available, set `DEVICE = "0"` in `multimodal_config.py` for the first GPU. This is the current default; CPU installations must change it to `"cpu"`.

`pip install -e .` installs this project and its remaining dependencies so training uses the local modified `ultralytics` source. It does not automatically select CUDA-enabled PyTorch based on your GPU, so install the desired PyTorch version first.

## Data Layout

```text
data/
|-- Train2000/
|   |-- visible/
|   |-- infrared/
|   |-- depth/
|   `-- labels/
`-- Test1000/
    |-- visible/
    |-- infrared/
    `-- depth/
```

Images from all three modalities must have identical filenames, including extensions. Labels must share the same filename stem and use the `.txt` extension. Training and testing index files in `visible`; the loader replaces `visible` with `infrared` and `depth` to locate matching images.

Depth images are loaded as one channel and converted to `uint8` when required. Visible, infrared, and depth contribute 3, 3, and 1 channels respectively, producing a seven-channel input.

## Dataset Configuration

The configuration file is `ultralytics/cfg/datasets/multimodal.yaml`:

```yaml
path: .
train: data/Train2000/visible/
val: data/Test1000/visible/
test:
channels: 7
```

Run scripts from the project root. Place `Train2000` and `Test1000` directly under the project's `data` directory.

## Training

The three-modal training entry point is `train_yolo_3modal.py`:

```bash
python train_yolo_3modal.py
```

Before training, the script reads only the labeled `train` source and creates a deterministic 70/30 training-validation split. It writes path lists and a derived YAML file under `ultralytics/cfg/datasets/splits/`; it does not generate, copy, or move images. The configured `val` source remains available as the unlabeled test source.

The current settings use 50 epochs, an image size of 1024, a batch size of 16, and one data-loading worker. Plot generation is disabled, so training batch previews, label plots, PR/F1 curves, and confusion matrices are not written. Results are saved to:

```text
runs/rgbdt/rgbdt-50epoch/
```

The best weights are saved to:

```text
runs/rgbdt/rgbdt-50epoch/weights/best.pt
```

The model configuration is `ultralytics/cfg/models/multimodal/rgbdt-fusion-yolo11.yaml`. Its first layer, `ThreeModalFusion`, extracts features from each modality and combines them using channel and spatial attention.

`multimodal_config.py` defines the shared device, experiment name, checkpoint path, and absolute output paths. Training refuses an existing experiment directory to prevent overwriting results or silently selecting a numbered directory. Change `RUN_NAME` for a new experiment; testing will then use that experiment's checkpoint automatically. The repository provides only the three-modal training and testing entry points.

The corrected spatial attention layer outputs three modality weights. Checkpoints created with the previous implementation are incompatible with the corrected layer; retrain the model before validation or testing.

## Testing

The test entry point is `test_yolo.py`:

```bash
python test_yolo.py
```

The script reads `data/Test1000/visible/`, pairs the infrared and depth images, saves predictions in YOLO format with confidence scores, and archives the prediction label directory under:

```text
runs/detect/test/rgbdt-test1000/
```

Testing uses the dataset configuration's `test` path, falling back to `val` when `test` is empty. Configure the device and output name in `multimodal_config.py`. Repeated predictions use automatically numbered output directories, and label archives are created in the actual prediction directory. Predictions are streamed to avoid retaining all seven-channel test images in memory. The unlabeled test set is supported, and visualization images are not saved.

## Data Checks

`dataset_tools/check_overlap.py` checks whether files in the `visible`, `infrared`, `depth`, and `labels` directories under `data/Test1000/` correspond to each other.

Other `dataset_tools` scripts also use paths under the project's `data` directory. Scripts that move, delete, or swap files modify the data directly; back up the data before using them.

## Notes

- Training and testing require RGB, infrared, and depth images.
- All three modalities must be spatially aligned and use matching filename stems.
- The dataset and prediction loaders select seven-channel processing when the dataset or model declares seven input channels.
- Training and prediction share the same modality reader. Depth inputs must be single-channel images, and all three images must have identical spatial dimensions.
- Geometric augmentation applies the same transform to each three-channel modality to preserve alignment and avoid OpenCV channel limits.
- Prediction accepts visible image files, directories (including subdirectories), image list files, or lists of paths. Read failures raise errors rather than silently omitting samples.
- Prediction filenames must have unique stems across the selected inputs because exported labels share one directory. Duplicate stems are rejected to prevent overwriting predictions.
- Existing disk caches are checked for seven-channel `uint8` data. Invalid caches are regenerated; delete caches manually after changing source images, since same-format caches are not checked for source freshness.
- Run scripts from the project root on both Windows and Linux to resolve relative paths correctly.

## PRML Pretrained Baseline

This training entry point uses the multimodal YOLO11 model from
[Hongyao-Chen/MMD_baseline](https://github.com/Hongyao-Chen/MMD_baseline) at commit
`120b08d`. Use the dataset layout and environment setup above, and place the
[COCO-pretrained YOLO11n weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt)
at the project root as `yolo11n.pt`.

```bash
python train_prml_baseline.py --split-only
python train_prml_baseline.py --epochs 50
```

The entry point uses 1,600 training and 400 validation samples from `Train2000`.
It keeps recognizable capture groups together based on filename prefixes and
uses the training labels to balance class and image-format coverage. The
generated manifests live in `data/splits/grouped_80_20_s20261120/`.
Training uses 1024-pixel input, batch size 8, and mixed precision. Logs and
checkpoints are saved in `runs/baseline_pretrained_1024_e50/` when using the
default run name. Pass `--name` to start a separate run.
