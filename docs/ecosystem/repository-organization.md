# API と repository／branch の正本

## 2026-12-02 統合後の開発先

| 実装 | 開発先 | 照合用の版 |
| --- | --- | --- |
| JAX | MOASARC `main` の `python/moasarc` | pure_cpp の `imported/moasarc/python/moasarc` に同じソースを収録 |
| C++ | pure_cpp `main` | `imported/SOURCES.md` に依存元のコミットを記録 |
| LCBININT | `experiment/algebraic_boundary` | 両実装の検証に使った版は `eaace99a` |

MOASARC の `eco-system/integration` はこの統合時点で `main` と同じコミットを指す。
旧 Kepler/GP API は `compat/kepler-oracle`、LAPS/PSK は `compat/laps-hybrid` に
各開発線のツリーを収録した。C++ の既存の回帰用データは旧 Kepler/GP API に対応する。
エンジンごとの制約と実行方法はルートの [README](../../README.md) にある。

以下は 2026-09-09 の統合記録。

## 利用者向け API の層

通常の利用では、native パッケージを直接 import せず、次の流れだけを使う。

```text
Event / LightCurveData
  -> MicrolensModel
  -> BayesModel
  -> model.predict(...) / model.compile(...) / model.nuts(...)
  -> LightCurvePrediction / HMCResult
```

| 層 | 正本 | 役割 |
| --- | --- | --- |
| 観測・物理 | `Event`, `LightCurveData`, `MicrolensModel`, `LimbDarkening` | 観測値、lens/source、高次効果、source profile |
| ベイズモデル | `BayesModel`, `Prior`, `StellarModel` | 物理パラメータ、photometry、likelihood、prior |
| 数値設定 | `Numerics`, `Engine` | engine 選択、許容誤差、batch/prepared/legacy |
| 実行結果 | `LightCurvePrediction`, `CompiledTarget`, `HMCResult` | 予測、診断、posterior、sampler 結果 |
| 高度な固定計画 | `EvaluationPlan`, `PreparationReport`, `compile_m1_curve`, `NativeM1Batch` | 固定 mask、値/JVP、native provenance の検査。通常利用では不要 |

`MicrolensModel` が物理座標と高次効果を所有し、`BayesModel` がそのモデルを
明示的に受け取る。`Numerics` は dataset ごとに解決され、compile 後に
予測・尤度・HMCで同じ adapter と設定を共有する。変更したい場合は、既存の
prepared model を書き換えず新しい model を構築する。

## engine 境界と所有権

```text
MOASARC: physical parameters -> x, y, rho, q, separation(t), Jacobian
  -> autodiff-vbm: VBM contour／point finite calculation
  -> lcbinint: algebraic／inverse-ray calculation and native workspace
```

MOASARC が所有するのは高次効果、finite mask、engine 選択、precision budget、
fallback、batch 編成、diagnostics である。低レベル engine は渡された geometry と
固定された数値方針を実行する。engine の native module を通常 API に漏らさない。

`engine="auto"` は uniform source なら VBM、limb darkening があれば LCBININT を
選び、compile 時に固定する。明示的な `engine="vbm"` では、LD対応版
autodiff-vbmを使う場合に linear limb darkening (`d=0`) も選択できる。
`execution="prepared"` は LCBININT では route plan、
VBM では `jit_only` であり、どちらも通常の `auto`／`batch` の数値 target を変更しない。

## 2026-09-09 の統合 branch

| repo | 統合用 branch | 現在の用途 |
| --- | --- | --- |
| MOASARC | `eco-system/integration` | 公開 API、geometry bridge、engine adapter |
| LCBININT | `eco-system/integration` | planned／algebraic batch、native FFI、workspace |
| autodiff-vbm | `eco-system/integration` | 固定 mask VBM contract、値/Jacobian FFI |
| GAPMOE | `eco-system/integration` | Galactic prior/provider 契約 |
| VBMicrolensing fork | `eco-system/e03-state-isolation` | autodiff-vbm が固定する native provenance |

統合 checkout の現在の HEAD は各 repository の branch で確認する。元の
`/rogue1_8/nunota/{moasarc,lcbinint,autodiff-vbm,gapmoe}` はユーザーの作業用で、
dirty 状態を含めて自動整理しない。

## 2026-09-09 の cleanup

clean かつ統合 branch から到達可能だった一時 task worktree／branch を削除した。

- MOASARC: E00, E01, E05, E06
- LCBININT: E02
- autodiff-vbm: E03
- GAPMOE: E06
- 重複していた LCBININT の Claude alias 2本
- 統合済み autodiff-vbm の旧 review/study alias 2本

未統合の LCBININT E04 (`eco-system/04-algebraic-batch`)、dirty な元 checkout、
remote 追跡 branch、`main`、`legacy-pre-hmc-refresh`、既存の研究用 worktree は保持した。
リモート branch の削除や push は行わない。

今後の task は `tasks/E##/<repo>` に一時 worktree を作り、統合後に
「clean・統合 branch の祖先・worktree 不要」を確認してから削除する。
