<img src="docs/title.svg" alt="Segmenteer" height="42">

Segmenteer generates tissue annotations from whole-slide images (WSIs). It supports classical image processing and pretrained segmentation models, including native upstream implementations. The default output is a bit-packed binary mask (NPZ); predictions can also be exported as GeoJSON or ASAP XML.

## Installation

Install [uv](https://docs.astral.sh/uv/) and Git, then from a source checkout:

```bash
uv sync --extra all
```

The project uses Python 3.12 and its committed `uv.lock`. Use `uv sync --locked --extra all` to require the exact lock. On Linux x86-64 the main environment selects the CUDA ONNX Runtime wheel; on macOS ARM64 it selects the CPU wheel. For native methods requiring additional dependencies, Segmenteer prepares the compatible isolated runtime on first use (see Model downloads). System libraries and internet access are required for initial preparation.

Use `uv run --no-sync segmenteer ...` after synchronization, or activate `.venv` and use `segmenteer ...` directly. If migrating an environment that already contains both ONNX wheels, create a fresh `.venv` rather than reusing it.

For Docker, build from the repository root (Linux x86-64, BuildKit):

```sh
docker build --platform linux/amd64 --tag segmenteer:latest .
```

By default, the image contains the dependencies and model assets for offline use. Model assets can also be stored in a mounted cache. The initial build requires internet access to upstream package indexes, repositories and model downloads; no institutional registry is required. GPU inference requires a compatible NVIDIA driver and NVIDIA Container Toolkit. The CUDA base is 12.8.2, PyTorch is 2.7.1+cu128, TorchVision is 0.22.1+cu128 and TensorFlow is locked to 2.21.0 (minimum 2.21.0). CUDA 13 libraries are isolated for the locked ONNX Runtime provider used by CX-TissueSeg and CPG. The build performs import checks, not end-to-end GPU inference.

```sh
docker run --rm segmenteer:latest doctor --imports-only
docker run --rm --gpus all segmenteer:latest doctor --gpu
```

Validate GPU inference, evaluation and reporting before using an image for a benchmark. Record the image digest for reproducibility.

## Generate predictions

1. Gather the slides in a directory or in a `dataset.csv` with a `path` column containing slide paths accessible to the process.
2. Select a method and run the inference command. Native implementations are recommended for benchmarking the upstream algorithms; use the method-specific resolution and parameters instead of substituting a legacy adapter.

```sh
segmenteer inference slidesegmenter-native \
    --dataset "$DATASET_CSV" \
    --output-dir "$OUTPUT_DIR" \
    --mpp 8 --device cuda --benchmark --workers 1
```

Inside Docker, mount the input and output directories at paths used by the dataset CSV, e.g.:

```sh
docker run --rm --gpus all -v "$PWD/data:/data" \
    segmenteer:latest inference slidesegmenter-native \
    --dataset /data/dataset.csv --output-dir /data/experiment \
    --mpp 8 --device cuda --benchmark --workers 1
```

| Category | Methods |
|---|---|
| Native classical methods | hsv-virchow, fesi-rakhlin-native, entropy-masker-native, histomicstk-native, double-pass-native |
| Native deep-learning methods | atlaspatch-sam2-native, grandqc-native, hest-native, tissueqc-native, pathprofiler-native, bigpicture-native, slidesegmenter-native, nki-all-stains-native, cx-tissue-seg-native, icgi-nnunetv2-native, icgi-resenc-native |
| Other classical methods | li, otsu, yen, morphological, watershed, hsv-threshold, hsv-threshold-v2, fesi, fesi-basic, canny-foreground, background-subtractor |
| Other deep-learning methods | FastSAM, standalone adapters and TRIDENT adapters |

Run `segmenteer inference --help` for the complete list and options. Native methods retain their supported resolutions; e.g., AtlasPatch SAM2 native uses 1.25×. Use `--format mask` (default), `--format geojson` or `--format xml`. Native vector exports are polygonized from the native mask without additional area filtering. Use masks for quantitative evaluation because vector export can change boundary representation. Use separate experiment directories for different output formats.

Each method configuration has its own prediction folder. Standard inference produces predictions only; add `--benchmark` to collect computational measurements in a separate archive:

```text
experiment/
├── predictions/
│   ├── slidesegmenter-native__cfg=.../
│   │   ├── configuration.yaml
│   │   ├── slide_001.npz
│   │   └── slide_002.npz
│   └── grandqc-native__cfg=.../
│       └── ...
└── compute_measurements/
    ├── slidesegmenter-native__cfg=....npz
    └── grandqc-native__cfg=....npz
```

Prediction NPZs contain the bit-packed mask and essential geometry/input/configuration identity only. `compute_measurements/` contains one uncompressed, pickle-free NPZ per configuration. It includes per-slide timings (initialization, loading, preprocessing, algorithm, postprocessing, conversion, encoding, serialization, commit and end-to-end), raw observed phase spans, process CPU time, sampled process-tree RAM/VRAM, PyTorch allocator peaks, available slide dimensions and resolution/reader information, output size, and complete error messages with tracebacks. CPU/GPU/MIG identity, allocator, package versions, software provenance, SLURM allocation and measurement policy are stored once per execution session. Missing numeric observations are NaN; unavailable fields are not fabricated. CPU time measures the parent process; memory sampling covers the inference call and its child processes where supported. `--profiling detailed` adds internal accelerator synchronization for diagnostic phase timings; the default `standard` avoids unnecessary synchronization.

Read an archive directly with NumPy (`allow_pickle=False`), or use `segmenteer.benchmark.compute_measurements.read_measurements(path)` for session metadata and raw attempt records. Each actual inference attempt is retained, including failed attempts and retries; `latest_records(experiment)` returns the latest attempt per slide. Reused predictions do not create new timing observations. Predictions are atomically saved per slide; measurements are checkpointed every 25 attempts or 60 seconds at attempt boundaries and on termination. Abrupt termination may lose unflushed measurements; benchmark resume recomputes predictions lacking matching measurements. Standard mask inference can resume without the compute archive. Vector exports without measurements are regenerated on rerun rather than presumed valid without identity metadata. Run one process per configuration. Whole-image SlideSegmenter can exceed GPU memory on large slides.

## View predictions

The optional browser viewer can display WSIs and prediction overlays:

```bash
segmenteer app --output outputs/tissue-masks --data /path/to/slides
```

Open `http://127.0.0.1:8765` in your browser. Install the `app` dependency group if needed. Use `--host 0.0.0.0` and publish the port for container access:

```sh
docker run --rm -p 8765:8765 -v "$PWD/data:/data" \
    segmenteer:latest segmenteer app --output /data/predictions \
    --data /data/slides --host 0.0.0.0
```

## Model downloads

Local installation does not download all model weights. Most models download missing assets on demand; native methods requiring a pinned checkout, isolated runtime or special asset preparation are prepared on first use through the inference CLI. These preparations are outside the measured inference run. The local cache defaults to `models/` and can be overridden with `SEGMENTEER_MODELS_DIR`.

To prepare one method or all supported reference methods before going offline:

```bash
uv run --no-sync segmenteer prepare slidesegmenter-native
uv run --no-sync segmenteer prepare
```

The TRIDENT HEST, GrandQC, PathProfiler and SlideSegmenter adapters use prepared local checkpoints. The two TRIDENT SlideSegmenter adapters share the native SlideSegmenter model assets. For `trident-cpg`, supply the original `cpg.onnx` in `$SEGMENTEER_MODELS_DIR/cpg/` (or `models/cpg/` for local installations); no public download is configured.

Use `--accelerator cpu` on a CPU-only host. Native GrandQC, TissueQC, EntropyMasker and NKI require separate environments; they are created by preparation rather than by `uv sync` itself. For explicitly supplied custom assets or `--set auto_download=false`, prepare the needed environment beforehand. Asset identity is verified; ICGI records the digest of its first official download because no independent checksum is supplied. Native methods that ship weights in their upstream Python package retain those package-relative weights.

Docker runs the same `uv sync --locked --extra all` and prepares model assets by default. Locked third-party packages and isolated native environments are installed before application source is copied. BuildKit also caches downloaded model assets. Keep the builder cache between builds. Prepared assets are stored under `/weights` (including `/weights/torch` and `/weights/huggingface`); application code stays in `/app`. Container inference is offline by default.

### External model cache

To build without downloading the separately managed checkpoints into the image, use the same Dockerfile:

```bash
docker build --platform linux/amd64 --build-arg EMBED_MODELS=0 -t segmenteer:latest .
```

Prepare a persistent, writable host cache once on an internet-connected Linux host. The container uses the installed native environments; only missing assets and required source checkouts are prepared.

```bash
mkdir -p "$HOME/segmenteer-weights"
docker run --rm \
    -v "$HOME/segmenteer-weights:/weights" \
    -e SEGMENTEER_OFFLINE=0 -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
    segmenteer:latest prepare --accelerator cuda --assets-only
```

Alternatively, use an existing compatible prepared cache at `/weights`. Individual adapters validate their own required assets. Upstream packages that distribute checkpoint files as package data retain them in the image. The cache must include required upstream source checkouts as well as weights; a directory containing only arbitrary checkpoint files is not sufficient for every method.

For offline inference, mount the prepared cache read-only:

```bash
docker run --rm --gpus all \
    -v "$HOME/segmenteer-weights:/weights:ro" \
    -v "$PWD/data:/data:ro" -v "$PWD/results:/results" \
    segmenteer:latest inference hest-native --image /data/slide.tif --target-magnification 5 --device cuda --output-dir /results
```

For Pyxis, add the host cache mount to `--container-mounts`, with `/weights` as the container destination. For individual external checkpoints, use the method-specific path options below.

### Local checkpoint paths

The model cache defaults to `models/` locally and `/weights` in Docker. Set `SEGMENTEER_MODELS_DIR` before running the local CLI to select another prepared cache. In Docker, mount a complete prepared cache at `/weights`, or mount individual external checkpoint files at separate paths without hiding the embedded models.

For methods with a single checkpoint, use `--checkpoint` (alias `--checkpoint-path`). Native methods retain their official checkpoint validation. Multi-file models use `--model-dir` where supported; SlideSegmenter requires its complete release directory, including settings and asset identity, and ICGI requires the nnU-Net model directory. Method-specific options are also available through `--set`.

```bash
uv run --no-sync segmenteer inference hest-native --image slide.tif --checkpoint /path/to/deeplabv3_seg_v4.ckpt --device cuda
uv run --no-sync segmenteer inference slidesegmenter-native --image slide.tif --model-dir /path/to/rtlucassen-original --device cuda --mpp 8
uv run --no-sync segmenteer inference trident-cpg --image slide.tif --checkpoint /path/to/cpg.onnx --device cuda
```

CPG also accepts `CPG_MODEL_PATH` or the default `models/cpg/cpg.onnx` locally (`/weights/cpg/cpg.onnx` in Docker). To embed the original CPG model in the image, place the authorized checkpoint at `models/cpg/cpg.onnx` in the build context before building. Other local cache files are excluded from the build context. CPG has no configured public download; the file must be supplied by the user. An explicitly supplied CPG checkpoint is identified by its SHA-256 in the method configuration.

The native BigPicture API uses a package-relative `fcnn_c.keras`; an explicit checkpoint must match that published model byte-for-byte. The default embedded image retains upstream package assets. For local models requiring separate native environments or source checkouts, prepare the required runtime before selecting an external checkpoint.

Local CX-TissueSeg and CPG CUDA execution also require compatible CUDA 13/cuDNN libraries for the locked ONNX wheel; Docker supplies them separately.

## Evaluation and reporting

The same installed CLI provides path-based evaluation and reporting locally and in Docker. Evaluate a prediction experiment against a directory of classified GeoJSON or ASAP XML annotations:

```bash
segmenteer evaluate /path/to/experiment /path/to/ground-truth
segmenteer report /path/to/experiment-evaluation /path/to/metadata.xlsx \
    --compute-measurements /path/to/experiment/compute_measurements
```

For local execution use the same commands with `uv run --no-sync` if the environment is not activated. The metadata workbook/CSV and compute measurement directory are optional. Evaluation reads only predictions and reference annotations; reporting joins computational measurements by configuration, slide and prediction identity. Accuracy reporting works without them. Evaluation defaults to 5 MPP and 100 µm NSD tolerance. Use `--mpp`, `--nsd-tolerance-um`, `--dataset`, `--workers`, `--memory-mb` or `--output-dir` as needed. The memory budget controls raster work, not total process RSS. Reference files are matched by slide stem or `_gt` suffix; tissue and hole labels default to `tissue` and `hole`. Unknown groups and ambiguous references fail validation. ASAP XML splines are treated as linear rings. The evaluator repairs validatable geometry using the existing reference policy and uses real WSI calibration.

Scores are stored as compact archives; unchanged predictions and reference content can be reused. To migrate compatible previous measurements, use `--reuse-from /path/to/old/evaluations` (optionally `--migrate-only`). Changed annotation content triggers recomputation for affected slides. Reporting produces coverage, CSVs, vector PDFs and LaTeX tables, with a default 95% common-coverage threshold for manuscript output. The overall accuracy tables present all eligible methods and a separate top-ten subset on the same matched cohort, with one selected configuration per method, resolution settings in the method label, and coverage reported separately in CSV. TRIDENT implementations carry a superscript (T) in the manuscript tables. Use `--mode figures|manuscript|full` and `--output-dir` to customize reporting. Flat mask archives are also supported. A changed evaluation protocol or prediction identity may require reevaluation. Benchmark datasets are not bundled.

## Slurm

Three explicit SLURM/Pyxis jobs are provided in `slurm/scripts/`. They contain the container image, resource requests, bind mounts, and paths for the Tissue with Issues public validation and Radboudumc test datasets. Edit those paths and the `#SBATCH` settings for your cluster before submitting. The institutional image is a deployment example, not a dependency of the source Docker build. The dataset CSVs, annotations and metadata workbooks must already exist at the paths in the scripts; they are not bundled with the repository.

The jobs use the dataset configurations published in [Tissues with Issues](https://huggingface.co/datasets/computational-pathology-group/tissues-with-issues):

```python
from datasets import load_dataset

repo = "computational-pathology-group/tissues-with-issues"
validation = load_dataset(repo, "public-datasets", split="validation")
test = load_dataset(repo, "radboudumc-dataset", split="test")
```

The local experiment directories are `twi-public-datasets` (validation) and `twi-radboudumc-dataset` (test). These names do not constrain the CLI, which accepts arbitrary experiment paths. Each directory contains:

```text
predictions/
compute_measurements/
evaluation/
reports/
```

The inference job writes to the dataset experiment root. Evaluation reads its `predictions/` directory and the original XML annotations, and writes to `evaluation/`. Reporting reads `evaluation/` and `compute_measurements/`, and writes to `reports/`. Evaluation protocol directories and report timestamps distinguish settings and report runs. The jobs consume local CSV manifests and do not download WSIs through Hugging Face.

In the inference script, uncomment the method/configuration lines you intend to run. The two SlideSegmenter 8 MPP commands are enabled as examples. Test on a small CSV first. Whole-image neural inference can exceed the available GPU memory. HEST and TissueQC hole policies are explicit; alternative policies are separate commented configurations. Evaluation and reporting each contain one command per dataset. Comment out a dataset you do not need.

```bash
sbatch slurm/scripts/segmenteer-inference.sh
# After inference completes:
sbatch slurm/scripts/segmenteer-evaluate.sh
# After evaluation completes:
sbatch slurm/scripts/segmenteer-report.sh
```

All three jobs use the same image tag and matching experiment directories. Evaluation uses the original annotations (no intermediate conversion job). Requesting one GPU does not guarantee a full GPU rather than a MIG partition.

## References and citation

Segmenteer uses the models and frameworks listed below. Please open an issue to request an attribution correction.

| method | url | license | doi/paper      |
|--------|-----|---------|----------|
| CPG    |     |         |          |
| AtlasPatch | [AtlasAnalyticsLab/AtlasPatch](https://github.com/AtlasAnalyticsLab/AtlasPatch/) | [CC BY-NC-SA](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en) | [10.48550/arXiv.2602.03998](https://doi.org/10.48550/arXiv.2602.03998) |
| GrandQC | [cpath-ukk/grandqc](https://github.com/cpath-ukk/grandqc/) | [CC BY-NC-SA](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en) | [10.1038/s41467-024-54769-y](https://doi.org/10.1038/s41467-024-54769-y) |
| HEST | [mahmoodlab/hest](https://github.com/mahmoodlab/hest) | [CC BY-NC-SA](https://creativecommons.org/licenses/by-nc-sa/4.0/deed.en) | [10.48550/arXiv.2406.16192](https://doi.org/10.48550/arXiv.2406.16192) |
| PathProfiler | [MaryamHaghighat/PathProfiler](https://github.com/MaryamHaghighat/PathProfiler) | [GNU GPLv3](https://www.gnu.org/licenses/gpl-3.0.en.html) | [10.1038/s41598-022-08351-5](https://doi.org/10.1038/s41598-022-08351-5) |
| SlideSegmenter | [RTLucassen/slidesegmenter](https://github.com/RTLucassen/slidesegmenter) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.html) | [arXiv.2401.13511](https://doi.org/10.48550/arXiv.2401.13511) |
| TRIDENT | [mahmoodlab/Trident](https://github.com/mahmoodlab/Trident) | [CC BY-NC-ND](https://creativecommons.org/licenses/by-nc-nd/4.0/deed.en) | [10.48550/arXiv.2502.06750](https://doi.org/10.48550/arXiv.2502.06750) |
| FastSAM | [ultralytics/assets](https://github.com/ultralytics/assets/releases#release-v8.4.0) | [AGPL-v3.0](https://www.gnu.org/licenses/agpl-3.0.txt) |  |
| NKI all-stains | [huggingface.co/NKI-AI/tissue-bg-all-stains](https://huggingface.co/NKI-AI/tissue-bg-all-stains) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.html) |  |
| Bigpicture | [imi-bigpicture/tissue-segmentation](https://github.com/imi-bigpicture/tissue-segmentation) | [MIT](https://mit-license.org/) | [10.7717/peerj.8242](https://doi.org/10.7717/peerj.8242) |
| HistomicsTK | [DigitalSlideArchive/HistomicsTK](https://github.com/DigitalSlideArchive/HistomicsTK) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.html) |  |
| icgi | [icgi/Reliable-and-Efficient-Tissue-Segmentation-in-Whole-Slide-Images](https://github.com/icgi/Reliable-and-Efficient-Tissue-Segmentation-in-Whole-Slide-Images) | [CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) | https://openreview.net/forum?id=3gsNUjFi1q |
| CxTissueSeg | https://huggingface.co/conflux-xyz/cx-tissue-seg | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.html) | | 
| FESI | [NKI-AI/dlup](https://github.com/NKI-AI/dlup/blob/52a65d06a4f636b94cb142d00ccfc2f98b6a966b/dlup/background.py) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.html) | [10.1007/978-3-662-46224-9_72](https://doi.org/10.1007/978-3-662-46224-9_72) |
| FESI Improved | [NKI-AI/dlup](https://github.com/NKI-AI/dlup/blob/52a65d06a4f636b94cb142d00ccfc2f98b6a966b/dlup/background.py) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.html) | [10.48550/arXiv.2006.06531](https://doi.org/10.48550/arXiv.2006.06531) |
| EntropyMasker | [CirculatoryHealth/EntropyMasker](https://github.com/CirculatoryHealth/EntropyMasker) | N/A (reimplementation) | [10.1101/2022.09.01.22279487](https://doi.org/10.1101/2022.09.01.22279487) |
| Canny | [icgi/automatic-tumour-segmentation-in-WSIs](https://github.com/icgi/automatic-tumour-segmentation-in-WSIs) | N/A (reimplementation) | [10.1038/s41698-026-01311-6](https://doi.org/10.1038/s41698-026-01311-6) |
| Li |  | N/A (reimplementation) | [10.5220/0011803500003414](https://doi.org/10.5220/0011803500003414) |
| Yen |  | N/A (reimplementation) | [10.1109/83.366472](https://doi.org/10.1109/83.366472)
| Watershed |  | N/A (reimplementation) | [10.1109/34.87344](https://doi.org/10.1109/34.87344) |
| Otsu |  | N/A (reimplementation) | [10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076) |
| HSV |  | N/A (reimplementation) | [10.48550/arXiv.2408.00738](https://doi.org/10.48550/arXiv.2408.00738)
| Double-pass | [aimas-upb/efficient-tissue-detection-wsi](https://github.com/aimas-upb/efficient-tissue-detection-wsi) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0.html) | [10.3390/cancers17172918](https://doi.org/10.3390/cancers17172918) |

See the `LICENSES` for license copies.
When publishing results, cite the original publications for the segmentation methods and models used and cite `segmenteer` as
```bibtex
@inproceedings{segmenteer,
  author = {...}
  // TODO. Awaiting arXiv publication.
}
```

# License
This repository is licensed APGLv3 as it depends on APGL code.
See the commit history for changes.
