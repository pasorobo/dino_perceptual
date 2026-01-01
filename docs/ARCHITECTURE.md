# DINO Perceptual Loss - アーキテクチャドキュメント

## 1. プロジェクト概要

**DINO Perceptual Loss** は、DINOv2/v3の自己教師あり学習によって得られた特徴量を用いて、画像の知覚的類似度を計算するPythonライブラリです。従来のVGGベースのLPIPS損失の代替として設計されており、人間の知覚判断データなしで同等の品質を達成します。

### 主な機能

| 機能 | 説明 |
|------|------|
| **DINOPerceptual** | LPIPS風の知覚損失関数（学習時の損失計算用） |
| **DINOModel** | 特徴抽出器（FDD: Frechet DINO Distance計算用） |

---

## 2. プロジェクト構造

```
dino_perceptual/
├── dino_perceptual/           # コアパッケージ
│   ├── __init__.py            # パッケージエントリポイント
│   └── perceptual.py          # メインモジュール（コアロジック）
│
├── examples/                   # 使用例・デモスクリプト
│   ├── usage_example.py       # 基本的な使用例
│   ├── compute_fdd.py         # FDD計算のデモ
│   ├── distortion_analysis.py # 歪み解析のデモ
│   ├── modal_inference.py     # Modal上でのGPU推論
│   ├── run_tests_modal.py     # Modal上でのテスト実行
│   ├── setup_data.py          # データセットのセットアップ
│   └── figures/               # 図表生成スクリプト
│       ├── fig_fdd.py
│       ├── fig_distortions.py
│       └── fig_pareto.py
│
├── tests/                      # テストスイート
│   ├── __init__.py
│   └── test_perceptual.py     # 包括的なユニットテスト
│
├── docs/                       # ドキュメント
│   ├── index.html             # ドキュメントサイト
│   └── fig_*.png/svg          # 生成された図表
│
├── pyproject.toml             # プロジェクト設定・依存関係
└── README.md                   # プロジェクト説明
```

---

## 3. コアモジュール詳細

### 3.1 クラス階層

```
nn.Module
    └── _DINOBase              # 共通基底クラス（前処理担当）
            ├── DINOModel      # 特徴抽出器
            └── DINOPerceptual # 知覚損失関数
```

### 3.2 `_DINOBase` クラス（基底クラス）

**ファイル位置**: `dino_perceptual/perceptual.py:58-110`

共有される機能を提供する基底クラス：

```python
class _DINOBase(nn.Module):
    def __init__(
        self,
        model_name: Optional[str] = None,  # HuggingFaceモデル名
        model_size: str = "B",              # モデルサイズ: S, B, L, H, G
        version: str = "v3",                # DINOバージョン: v2, v3
        target_size: int = 512,             # 入力画像の最大サイズ
        resize_to_square: bool = True,      # リサイズ方式
    ):
```

**主要な責務**:
- HuggingFaceからDINOモデルをロード
- ImageNet正規化パラメータの登録（mean/std）
- モデルパラメータのフリーズ（推論専用モード）
- 画像前処理（`_prep`メソッド）

**サポートされるモデル**:

| バージョン | サイズ | HuggingFace モデル ID |
|-----------|--------|----------------------|
| v3 | S | facebook/dinov3-vits16-pretrain-lvd1689m |
| v3 | B | facebook/dinov3-vitb16-pretrain-lvd1689m |
| v3 | L | facebook/dinov3-vitl16-pretrain-lvd1689m |
| v3 | H | facebook/dinov3-vith16plus-pretrain-lvd1689m |
| v3 | G | facebook/dinov3-vit7b16-pretrain-lvd1689m |
| v2 | S | facebook/dinov2-small |
| v2 | B | facebook/dinov2-base |
| v2 | L | facebook/dinov2-large |
| v2 | G | facebook/dinov2-giant |

### 3.3 `DINOModel` クラス（特徴抽出器）

**ファイル位置**: `dino_perceptual/perceptual.py:113-158`

FDD（Frechet DINO Distance）計算のためのCLSトークン特徴抽出器。

```python
class DINOModel(_DINOBase):
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Args:
            x: 画像テンソル (B, C, H, W)、値域 [-1, 1]

        Returns:
            features: CLSトークン特徴 (B, feature_dim)
            None: 互換性のためのプレースホルダー
        """
```

**特徴次元**: モデルサイズに依存
- Small: 384次元
- Base: 768次元
- Large: 1024次元
- Giant: 1536次元

### 3.4 `DINOPerceptual` クラス（知覚損失）

**ファイル位置**: `dino_perceptual/perceptual.py:161-248`

LPIPS風の知覚損失を計算するメインクラス。

```python
class DINOPerceptual(_DINOBase):
    def __init__(
        self,
        model_name: Optional[str] = None,
        model_size: str = "B",
        version: str = "v3",
        target_size: int = 512,
        layers: Union[str, Sequence[int]] = "all",  # 使用するレイヤー
        normalize: bool = True,                       # L2正規化
        resize_to_square: bool = True,
    ):

    def forward(
        self,
        pred: torch.Tensor,    # 予測画像
        target: torch.Tensor   # ターゲット画像
    ) -> torch.Tensor:         # 各画像のロス (B,)
```

**損失計算アルゴリズム**:
1. 予測画像とターゲット画像を前処理
2. DINOモデルで各レイヤーの隠れ状態を取得
3. 選択されたレイヤーについて：
   - トークン特徴をL2正規化（オプション）
   - 二乗差分を計算
   - トークン次元で平均
4. 全レイヤーの損失を平均して最終スコアを返す

---

## 4. データフロー

### 4.1 入力仕様

```
入力画像テンソル:
- 形状: (B, 3, H, W)
- 値域: [-1, 1]
- チャンネル順序: RGB
```

### 4.2 前処理パイプライン（`_prep`メソッド）

```
┌─────────────────┐
│  入力画像       │  (B, 3, H, W), [-1, 1]
│  [-1, 1]        │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  [0, 1]に変換   │  x = (x + 1) / 2
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  リサイズ/クロップ │  target_size に基づく
│  (オプション)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  ImageNet正規化  │  (x - mean) / std
│  mean=[0.485,   │  mean: [0.485, 0.456, 0.406]
│        0.456,   │  std:  [0.229, 0.224, 0.225]
│        0.406]   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  正規化済み画像  │  DINOモデルへ入力可能
└─────────────────┘
```

### 4.3 DINOPerceptual 処理フロー

```
┌─────────────────┐    ┌─────────────────┐
│  予測画像 (pred) │    │ ターゲット (target)│
└────────┬────────┘    └────────┬────────┘
         │                      │
         ▼                      ▼
    ┌─────────┐            ┌─────────┐
    │  _prep  │            │  _prep  │
    └────┬────┘            └────┬────┘
         │                      │
         ▼                      ▼
┌──────────────────────────────────────────┐
│              DINO ViT Model               │
│     (output_hidden_states=True)           │
├──────────────────────────────────────────┤
│  hidden_states[1] ──┬── hidden_states[1] │
│  hidden_states[2] ──┼── hidden_states[2] │
│        ...          │         ...         │
│  hidden_states[N] ──┴── hidden_states[N] │
└────────────────────┬─────────────────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  レイヤーごとに:       │
         │  1. L2正規化          │
         │  2. (fp - ft)^2 計算  │
         │  3. mean(dim=(1,2))   │
         └───────────┬───────────┘
                     │
                     ▼
         ┌───────────────────────┐
         │  全レイヤー平均       │
         │  → 最終損失 (B,)      │
         └───────────────────────┘
```

### 4.4 DINOModel 処理フロー（FDD用）

```
┌─────────────────┐
│  入力画像       │  (B, 3, H, W), [-1, 1]
└────────┬────────┘
         │
         ▼
    ┌─────────┐
    │  _prep  │  前処理
    └────┬────┘
         │
         ▼
┌─────────────────┐
│  DINO ViT Model │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  CLS Token抽出  │  last_hidden_state[:, 0, :]
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  特徴ベクトル   │  (B, feature_dim)
└─────────────────┘
```

---

## 5. FDD（Frechet DINO Distance）計算

FDDはFIDと同様のアルゴリズムで、Inceptionの代わりにDINO特徴を使用します。

### 5.1 アルゴリズム

```python
def compute_fdd(real_features, fake_features):
    # 1. 平均と共分散を計算
    μ₁ = mean(real_features)
    μ₂ = mean(fake_features)
    Σ₁ = cov(real_features)
    Σ₂ = cov(fake_features)

    # 2. Frechet距離を計算
    diff = μ₁ - μ₂
    covmean = sqrtm(Σ₁ @ Σ₂)

    FDD = diff @ diff + trace(Σ₁ + Σ₂ - 2 * covmean)
    return FDD
```

### 5.2 スコア解釈

| FDDスコア | 品質レベル |
|----------|-----------|
| < 1 | 優秀（Excellent） |
| 1 - 5 | 良好（Good） |
| > 5 | 不良（Poor） |

---

## 6. 使用例

### 6.1 基本的な損失計算

```python
import torch
from dino_perceptual import DINOPerceptual

# 初期化（DINOv3をデフォルトで使用）
loss_fn = DINOPerceptual(model_size="B").cuda().eval()
loss_fn = torch.compile(loss_fn, fullgraph=True)  # 高速化

# 損失計算
# 画像は [-1, 1] の範囲、形状 (B, 3, H, W)
loss = loss_fn(predicted_images, target_images).mean()
```

### 6.2 オートエンコーダ学習

```python
import torch
import torch.nn as nn
from dino_perceptual import DINOPerceptual

autoencoder = MyAutoencoder().cuda()
perceptual_loss = DINOPerceptual(model_size="B").cuda().eval()
optimizer = torch.optim.Adam(autoencoder.parameters())

for images in dataloader:
    reconstructed = autoencoder(images)

    l1_loss = nn.functional.l1_loss(reconstructed, images)
    dino_loss = perceptual_loss(reconstructed, images).mean()

    # DINO重み: 250-1000が推奨
    total_loss = l1_loss + 250.0 * dino_loss

    optimizer.zero_grad()
    total_loss.backward()
    optimizer.step()
```

### 6.3 FDD計算

```python
import numpy as np
import torch
from scipy import linalg
from dino_perceptual import DINOModel

extractor = DINOModel(model_size="B").cuda().eval()

with torch.no_grad():
    real_feats, _ = extractor(real_images)
    fake_feats, _ = extractor(generated_images)

# FDD計算
mu1, mu2 = real_feats.mean(0), fake_feats.mean(0)
sigma1 = np.cov(real_feats.cpu().numpy(), rowvar=False)
sigma2 = np.cov(fake_feats.cpu().numpy(), rowvar=False)

diff = mu1 - mu2
covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
fdd = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean.real)
```

---

## 7. 推奨設定

### 7.1 損失スケーリングガイド

| ピクセル損失タイプ | 推奨DINO重み (α) |
|-------------------|------------------|
| L1 / L2 | 250 - 500 |
| Charbonnier | 250 - 1000 |
| + SSIM損失 | 250（SSIMが構造を補完） |

**経験則**: α=250から開始し、知覚品質を優先する場合はα=1000まで増加（PSNRは~1dB低下）

### 7.2 パフォーマンス最適化

```python
# bfloat16 + torch.compile で最高性能
loss_fn = DINOPerceptual(model_size="B").cuda().bfloat16().eval()
loss_fn = torch.compile(loss_fn, fullgraph=True)
```

---

## 8. 依存関係

### 8.1 必須依存関係

```toml
[dependencies]
torch = ">=2.0.0"
transformers = ">=4.30.0"
```

### 8.2 オプション依存関係

```toml
[dev]
pytest = ">=7.0"
ruff = ">=0.1.0"

[examples]
matplotlib = ">=3.5.0"
pillow = ">=9.0.0"
lpips = ">=0.1.4"
scipy  # FDD計算用
```

---

## 9. テスト構造

テストファイル: `tests/test_perceptual.py`

### テストクラス

| クラス | 説明 |
|--------|------|
| `TestDINOPerceptualImport` | インポート・バージョン確認 |
| `TestDINOPerceptualInit` | 初期化テスト |
| `TestDINOModelInit` | DINOModel初期化テスト |
| `TestDINOPerceptualForward` | 順伝播テスト（GPU必須） |
| `TestDINODistortionBehavior` | 歪みに対する損失の単調増加性 |
| `TestFDDComputation` | FDD計算の正確性 |
| `TestLossScaling` | 損失値の範囲・スケーリング |

### テスト実行

```bash
# ローカル（GPU必須）
pytest tests/ -v

# Modal上でGPU実行
modal run examples/run_tests_modal.py
```

---

## 10. 拡張ポイント

### カスタムモデルの使用

```python
# カスタムHuggingFaceモデルを直接指定
loss_fn = DINOPerceptual(
    model_name="your-org/custom-dino-model",
    target_size=256,
    layers=[3, 6, 9, 12],  # 特定レイヤーのみ使用
)
```

### レイヤー選択

```python
# すべてのレイヤーを使用（デフォルト）
loss_fn = DINOPerceptual(layers="all")

# 特定のレイヤーのみ使用（1-indexed）
loss_fn = DINOPerceptual(layers=[6, 9, 12])
```

---

## 11. ライセンス

MIT License

---

*ドキュメント生成日: 2026-01-01*
