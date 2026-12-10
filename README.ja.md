# CoMPaSS 高校2年探究：DGX SparkにおけるINT8量子化行列積の測定

[한국어](README.md) | [English](README.en.md) | **日本語**

探究「量子化に基づく低コストAIアクセラレータの開発途上国への普及戦略：技術的トレードオフと経済性分析」（世宗キャンパス高校 CoMPaSS集中探究）で使用した測定コードと生データ。

## ファイル
| パス | 内容 |
|---|---|
| `run_dgx_benchmark.py` | 測定コード。FP32（TF32無効）、TF32、INT8→INT32（`torch._int_mm`）の行列積をCUDA Eventで7回測定し、中央値を保存 |
| `run_all.sh` | 環境（nvidia-smi、PyTorch/CUDAのバージョン、パッケージ一覧、実行時刻）を記録した後に測定を実行し、全出力を保存 |
| `results/` | 2026-10-26 19:52（KST）DGX Spark（GB10）での測定生データとログ |
| `capture/` | 実行時のターミナル出力キャプチャ、キャプチャ方法のメモ、SHA-256ハッシュ、終了コード |
| `make_report_figures.py` | 報告書の図1〜5をJSONから直接生成 |
| `data/cpu_results_20260812.json` | 比較用CPU測定生データのコピー（原本：grade2-club-individual-research） |
| `figures/` | 生成した図（`figures/en/`、`figures/ja/`は同じJSONから描いた英語・日本語ラベル版） |
| `report/` | 2026年10月29日に提出したCoMPaSS集中探究結果報告書（最終版）PDF（韓国語、提出版のまま）。`report/en/`、`report/ja/`は英語・日本語の翻訳版（原本は韓国語の提出版） |

## 再現方法
```
docker run --gpus all --rm -v "$PWD":/workspace -w /workspace nvcr.io/nvidia/pytorch:25.09-py3 bash run_all.sh
python make_report_figures.py
```

## 測定環境
NVIDIA DGX Spark（GB10、compute capability 12.1）、NGC PyTorch 25.09（2.9.0a0+50eac811a6）、CUDA 13.0、ドライバ 580.173.02、シード 20260813+N。
実行はリモート接続で行い、ターミナル出力は自動キャプチャで保存した（`capture/CAPTURE_NOTES.txt`）。

## 主な結果（N=8192、ms）
| FP32 | TF32 | INT8カーネル | 入力量子化 | INT8合計 | NMAE |
|---:|---:|---:|---:|---:|---:|
| 56.01 | 27.78 | 18.81 | 23.20 | 42.02 | 1.86% |

INT8カーネルはFP32より2.98倍、TF32より1.48倍速かったが、入力量子化を含めるとFP32比1.33倍、TF32比0.66倍であった。

## 記録の整理
- 2026年8月の1回目の測定の生データは、装置の初期化により残らなかった。生データで検証できない値は使わないこととし、同じ`run_dgx_benchmark.py`で10月26日に再測定した。
- 8月のコミットの`make_dgx_chart.py`は数値をコードに直接書き込んだグラフコードだったため削除し、JSONを読み込む`make_report_figures.py`に置き換えた。

## 追加実験
同じCPU・同じ入力で最適化されたINT8経路（PyTorch、ONNX Runtime）を比較した追加実験（2026-12-10）は[grade2-club-individual-research/followup_20261210](https://github.com/legon0724/grade2-club-individual-research/tree/main/followup_20261210)にある。
