# CoMPaSS Grade 11 Research: INT8 Quantized Matrix Multiplication on DGX Spark

[한국어](README.md) | **English** | [日本語](README.ja.md)

Measurement code and raw results used in the research project "Deploying Quantization-Based Low-Cost AI Accelerators in Developing Countries: Technical Trade-offs and Economic Analysis" (CoMPaSS intensive research program, Sejong Campus High School).

## Files
| Path | Contents |
|---|---|
| `run_dgx_benchmark.py` | Benchmark code. Measures FP32 (TF32 off), TF32, and INT8→INT32 (`torch._int_mm`) matrix multiplication with CUDA Events, 7 runs, stores the median |
| `run_all.sh` | Records the environment (nvidia-smi, PyTorch/CUDA versions, package list, run time), runs the benchmark, and saves the full output |
| `results/` | Raw results and logs from DGX Spark (GB10), measured 2026-10-26 19:52 KST |
| `capture/` | Terminal output captures of the actual run, capture notes, SHA-256 hashes, exit code |
| `make_report_figures.py` | Generates report Figures 1–5 directly from the JSON results |
| `data/cpu_results_20260812.json` | Copy of the CPU raw results used for comparison (original: grade2-club-individual-research) |
| `figures/` | Generated figures (`figures/en/`, `figures/ja/`: English/Japanese-label versions drawn from the same JSON) |
| `report/` | Final CoMPaSS research report as submitted on 2026-10-29 (Korean, unmodified). `report/en/` and `report/ja/` contain English and Japanese translations; the Korean submission is the original |

## Reproduce
```
docker run --gpus all --rm -v "$PWD":/workspace -w /workspace nvcr.io/nvidia/pytorch:25.09-py3 bash run_all.sh
python make_report_figures.py
```

## Environment
NVIDIA DGX Spark (GB10, compute capability 12.1), NGC PyTorch 25.09 (2.9.0a0+50eac811a6), CUDA 13.0, driver 580.173.02, seed 20260813+N.
The run was performed over remote access, and the terminal output was captured automatically (`capture/CAPTURE_NOTES.txt`).

## Key results (N=8192, ms)
| FP32 | TF32 | INT8 kernel | Input quantization | INT8 total | NMAE |
|---:|---:|---:|---:|---:|---:|
| 56.01 | 27.78 | 18.81 | 23.20 | 42.02 | 1.86% |

The INT8 kernel was 2.98× faster than FP32 and 1.48× faster than TF32, but including input quantization it was 1.33× vs FP32 and 0.66× vs TF32.

## Record keeping
- The raw files from the first DGX measurement in August 2026 were lost when the device was reset. Values that cannot be verified against raw files are not used; the measurement was repeated on October 26 with the same `run_dgx_benchmark.py`.
- `make_dgx_chart.py` from the August commits had numbers hard-coded in the plotting code, so it was removed and replaced with `make_report_figures.py`, which reads the JSON.

## Follow-up experiment
A follow-up experiment (2026-12-10) comparing optimized INT8 paths (PyTorch, ONNX Runtime) on the same CPU with the same inputs is in [grade2-club-individual-research/followup_20261210](https://github.com/legon0724/grade2-club-individual-research/tree/main/followup_20261210).
