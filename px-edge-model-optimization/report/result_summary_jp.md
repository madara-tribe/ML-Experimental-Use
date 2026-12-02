# PX System 検出モデル高速化 実験結果サマリ

Pattern-C（IRカメラ・夜間運用）完了時点でのYOLO11 / RT-DETR 推論高速化実験のまとめ。

## 1. 概要

- **対象モデル**: YOLO11n（LLVIP赤外線画像でファインチューニング）、RT-DETRv2-R18vd（同）
- **スコープ**: 本ドキュメントは**推論レイテンシの比較のみ**を扱う。精度（mAP）はPattern-C要件を別途満たしていることを確認済みのため、本サマリでは扱わない。
- **計測条件**: ONNX Runtime（GPU/CPU）、PyTorch（GPU, torch.compile）。詳細な生データは各モデルフォルダの`doc/*.csv`を参照。

---

## 2. 試した技術と結果

### 2.1 YOLO11n

| 技術 | Backend | Mean(ms) | p50(ms) | p95(ms) | Speedup | 備考 |
|---|---|---|---|---|---|---|
| Baseline | ORT_FP32 (GPU) | 6.62 | 5.87 | 10.51 | 1.00× | 基準値 |
| ORT_Optimized | ORT_FP32 (GPU) | 6.70 | 5.89 | 8.92 | 0.99× | グラフ最適化のみでは有意差なし |
| **FP16** | ORT_FP16 (GPU) | **6.00** | 5.43 | 7.80 | **1.10×** | 試した中で最速。精度劣化も軽微とされる（ガイド参照） |
| INT8 PTQ | ORT_INT8 (**CPU限定**) | 979.04 | 843.99 | 1659.33 | 0.007× | GPU FP32とは比較不可（CPU実行のため）。Pi5等CPU環境での参考値 |
| torch.compile | PyTorch (GPU) | 6.65 | 6.40 | 8.08 | 1.00× | このモデルサイズでは効果ほぼなし |

**所見**: 現状GPU推論ではFP16 ONNXが最も安定して効果あり（1.10×）。torch.compile・ORTグラフ最適化は小型モデル(YOLO11n)では誤差範囲。INT8はCPU限定計測のためGPUパスとは目的が異なる（Pi5等CPU環境向け）。

### 2.2 RT-DETRv2-R18vd

| 技術 | Backend | Mean(ms) | p50(ms) | p95(ms) | Speedup | 備考 |
|---|---|---|---|---|---|---|
| Baseline | ORT_FP32 (GPU) | 21.05 | 20.93 | 22.68 | 1.00× | 基準値 |
| ORT_Optimized | ORT_FP32 (GPU) | 20.50 | 20.33 | 21.61 | 1.03× | 軽微な改善 |
| FP16 | ORT_FP16 | — | — | — | N/A | **非対応**。後処理(postprocessor)のCastノードで型制約エラー |
| INT8 PTQ | ORT_INT8 (**CPU限定**) | 4697.34 | 4252.47 | 6078.36 | 0.004× | CPU限定計測。Attention層の精度劣化リスクあり（技術的注意点） |
| torch.compile | PyTorch (GPU) | 20.18 | 20.17 | 21.32 | 1.04× | 軽微な改善 |
| torch.compile + cuDNN SDPA | PyTorch (GPU) | 20.24 | 20.15 | 21.42 | 1.04× | cuDNN SDPA強制もbaseline比でほぼ横ばい |

**所見**: RT-DETRはTransformer構造の後処理がONNXのFP16変換を妨げるため、GPU推論での高速化効果はONNX最適化・torch.compile・cuDNN SDPAいずれも**1.0〜1.04×程度**に留まっている。現状GPU推論での大きな高速化は未達成であり、TensorRT移行（Jetson後）が本命。

---

## 3. 今後試す技術

ガイド（`doc/px_optimization_guide.pdf`）記載の評価マトリクスのうち、上記でまだ実測していない技術。PXロードマップのPhase区分に沿って整理。

### 3.1 YOLO11n

| Phase | 技術 | Pi5(CPU) | Jetson(GPU) | 未実施の理由 / 期待効果 |
|---|---|---|---|---|
| Phase 2 | OpenVINO | ◎ | △ | Pi5（ARM CPU）向け最適化として未検証。CPU推論改善に直結する見込み |
| Phase 2 | CPU NMS → GPU NMS化 | — | ○ | 現状の後処理(NMS)は`cv2.dnn.NMSBoxes`でCPU実行。`torchvision.ops.nms`へのGPU移行が未検証 |
| Phase 3 | TensorRT FP16 | × | ◎ | Jetson移行後に着手。最も高速化効果が見込める技術 |
| Phase 3 | CUDA Graphs | × | ◎ | バッチサイズ1固定推論のため適用条件は満たすが未検証 |
| Phase 4 | TensorRT INT8 | × | ◎ | Jetson移行後、キャリブレーションデータの準備が必要 |
| Phase 4 | 知識蒸留（RT-DETRv2→YOLO11n） | △ | △ | RT-DETRv2をTeacherとしたYOLO11n Studentの蒸留は未着手。長期的な精度向上策 |
| Phase 4 | Pruning | △ | △ | Jetson移行後の最終最適化段階で検討 |
| 任意 | INT4量子化 | — | △ | 未検証。TensorRT移行後に精度影響を含めて評価予定 |
| 任意 | Tritonカーネル | — | △ | IRカメラ前処理等の特定演算に将来活用の余地あり。優先度低 |

### 3.2 RT-DETRv2-R18vd

| Phase | 技術 | 未実施の理由 / 期待効果 |
|---|---|---|
| 継続検証 | Flash Attention（単独） | 今回のcuDNN SDPA検証では`enable_flash=False`で無効化して計測したため、Flash Attention単独での効果は未計測 |
| Phase 2 | OpenVINO | Dynamic axesの設定が必要なため未着手。RT-DETRのONNXは既にdynamic_axes対応済みなので着手コストは低い見込み |
| Phase 3 | TensorRT FP16 | Jetson移行後。ONNXのFP16非対応問題を回避できる本命技術（2-4×見込み） |
| Phase 4 | TensorRT INT8 | Jetson移行後。Attention層の精度劣化を検証しつつ適用 |
| Phase 4 | 知識蒸留（Teacher: RT-DETRv2） | RT-DETRv2をTeacherとした蒸留は未着手（YOLO11n側の項目と対） |
| Phase 4 | Pruning | 未着手。Transformer構造への適用効果は要検証 |
| 任意 | INT4量子化 | 未検証 |
| 任意 | Tritonカーネル | Attention演算の特化カーネル化。優先度低 |

---

## 4. まとめ

- GPU推論において、YOLO11nはFP16 ONNXで1.10×、RT-DETRv2は現状どの技術でも1.0〜1.04×程度に留まっている。
- 両モデルともPhase 1（FP16/ONNX/ORT最適化）は完了。Phase 2（OpenVINO, CPU側後処理のGPU化）が次の着手候補。
- 大きな高速化効果はPhase 3以降のTensorRT（Jetson移行後）に依存する見込みで、現行のGPU/CPU環境での最適化余地は限定的。
