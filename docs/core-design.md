# moasarc 中核部分 実装設計案

moasarc の「中核」= *結合 HMC パイプライン* の実装設計案。

### 参照する実装（訂正版）

HMC 機構の基準は **MB21333 の現行チャンピオン driver**：

```
/rogue1_8/nunota/hmc_repro/events/MB21333/scripts/MB21333_lom_gapmoe_source_magnified_sho_HMC_vbm.py
引き継ぎ: scratchpad の HANDOFF.md（2026-09-04）
```

- この driver の増光率エンジンは `--magnification-backend` で切り替え式：
  `jax_contour`（microlux JAX 輪郭積分）/ `vbm_ffi`（native VBMicrolensing FFI）/
  **`autodiff_vbm`**。`_vbm` サフィックス・`AUTODIFF_VBM_SRC` 環境変数・
  `vbm_tol=vbm_retol=0.003` 既定が示すとおり、**現行の本番系は
  `autodiff_vbm` / native VBM を増光率エンジンに使っている**。つまり
  **moasarc が使うエンジンと同じ**。旧 `microlux` 一択の
  `MB21333_finite_source_sharedgp_testHMC.py` / `..._common_latent_matern32_static_HMC.py`
  は前世代であり、基準にしない。
- driver 内の `microlux` import（`earth_orbital_parallax_offsets_jit`,
  `circular_orbital_motion_3d`, `to_lowmass`, `elliptic_lom_projected`, parallax table）は
  **増光率ではなく軌道運動学**（parallax オフセット、LOM の s(t)/α(t)、low-mass↔重心
  座標変換）。moasarc ではこれは (i) エンジン側の解析 parallax/orbital/Kepler サポート
  （autodiff_vbm）または (ii) moasarc の `obs` / `parameterization` 層が担う。
  **moasarc は microlux に依存しない。**
- `lom_magnifications`（driver L1282）で `autodiff_vbm` / `vbm_ffi` パスは
  `finite_mask`（`vbm_branch_mode="fixed"` で contour インデックスから構築）を
  そのまま `binary_mag_from_trajectory` に渡す。これが `assign_fixed_contour_masks`
  相当で、moasarc の `Engine` 層 (`_VbmCurve.finite_mask` / `_LcbinintCurve`) に
  **直接対応**する（置き換えではなく同じ設計）。

### PB24160 から採るのは 2 点だけ

(a) バンド依存 limb darkening → `lcbinint`、
(b) source color 解の多重性（IH / JH / VI / VH）は解ごとに別 `BayesModel`。
PB24160 の emcee/gapmoe 実装自体は洗練されておらず、参照実装としては使わない。

### 唯一の意図的な差分：flux / k 事前分布

HANDOFF.md §5 の方針：source flux `fs_ref` と band 比率 `log(fs_i/fs_ref)` →
flat-in-log improper（scale, Jeffreys）；baseline / total flux → flat-in-linear
improper（location, ゼロ点加法不定・`f_b` 負可）；`k` も**デフォルトでは
improper**（`Flat()`、下記 §5.4 で訂正・再検討済み——箱はオプトイン）。
fiducial モデルは座標変換（`ctx.centre` / `scales`）と初期化にのみ使い、
事前の中心には使わない（循環回避）。現 driver の`flux_original_log_density`
（Normal σ=2/1/5）を差し替える形。

---

## 1. 参照実装の構造と moasarc の対応

MB21333 の `manual_reparam` は 1 本の関数の中で

1. `manual_z ~ N(0, I)` を引く
2. `coordinates = coordinate0 + scales * manual_z`（アフィン白色化）
3. `coordinates` から物理量（θ, flux, GP hyper）を復元
4. `numpyro.factor("...prior_correction", original_log_density - base_log_density)`
   で「本当に置きたい事前分布」と「N(0,I) ベース測度」の差を足し込む

を全部手でやっている。moasarc はこれを 3 つの明示レイヤに分解する：

| MB21333 | moasarc |
|---|---|
| `coordinate0`, `manual_coordinate_scales`, `expand_theta_coordinates` | `ParameterizationPlan`（`parameterization.py` の block 群） |
| `*_original_log_density` の合計 − ベース測度 | `CompiledTarget._build_log_density`：各 `parameter.prior.jax_log_prob` + `logdet` |
| `lom_magnifications` の `autodiff_vbm` パス + `finite_mask`（`vbm_branch_mode="fixed"`） | `Engine` 層に直接対応（`_VbmCurve` = autodiff_vbm / `_LcbinintCurve` = lcbinint、`finite_mask` は同名同義） |
| `microlux` の軌道運動学（parallax オフセット / LOM s(t),α(t) / to_lowmass） | エンジンの解析 parallax・orbital サポート、または moasarc `obs`/`parameterization` |
| `compute_fisher_transform` / `load_or_compute_fisher` | **未実装（本設計で追加）** |
| shared-GP residual transform | **未実装（本設計で追加）** |
| `build_model` の NUTS 実行・parallax pilot | `hmc.NUTS.run()` |

つまり moasarc 側は「parameterization は library が所有」「prior は 1 次元の
`jax_log_prob` として物理空間で定義」「座標変換の Jacobian はちょうど 1 回だけ足す」
という原則で MB21333 の手作業を再表現する。骨格（block, `CompiledTarget`,
`hmc.NUTS`）は既にある。**足りないのは GP 残差項・Fisher 白色化・有限源エンジンの
硬化・k prior の箱付きフラット化の 4 点**。

---

## 2. 座標系（parameterization）

### 2.1 光度曲線パラメータ

MB21333 `PARAM_NAMES = [d_t0, d_logtE, d_u0, d_logq, d_logs, d_logrho, d_alpha]`
（`THETA_INIT` まわりの摂動座標、`tE_u0` チャートでは `d_u0` は `tE*u0` の摂動）。

moasarc 対応：

- `t0` → `_IdentityBlock`（location）
- `s` → 宣言された prior の型で `_LogBlock` / `_IdentityBlock` を自動選択（Flat/Normal
  時に GAPMOE 有効なら強制 log、`_scalar_block(force_log=...)`）
- `alpha` → `_IdentityBlock` または周期を意識するなら `_LBLogPolarBlock` 相当
- `tE`, `u0`, `rho`, `q`（と参照ソースフラックス）→ **`_TEHubBlock`（tE-hub、必須）**。
  `tE` と `u0`/`rho`/`q` が同時にサンプルされていれば無条件で発動し、Gould の
  t_eff/t_star 不変量（`tE*u0`, `tE*rho`, `tE*q`, `log(tE*Fs_ref)`）をサンプラー座標に
  据えて古典的な tE/u0/rho/q 退化を Fisher whitening の前段で解消する。各コンパニオンは
  宣言された prior の**型のみ**で 4 種のモードに自動分岐する：
  - `linear`（`Flat`/`Normal`、符号あり）：`combo = tE*X` を座標にする。
  - `log`（`LogFlat`、正値）：`combo = log(tE*X)`。GAPMOE 有効時は `rho`/`q` をこの
    モードへ強制（参照フラックスは常にこのモード、`_SourceFluxRatioBlock` 系の
    log-only 制約と整合）。`u0`（符号あり）は強制対象外。
  - `linear_bounded`（`Uniform(lower,upper)`）：座標は sigmoid 引数を
    `-log(tE)+shift` でシアーするだけで、宣言された箱を厳密に保つ（tE が動いても
    ハードカットは発生しない）。
  - `log_bounded`（`LogUniform(lower,upper)`）：同じシアー付き sigmoid を
    `log(X)` に対して適用。
  Jacobian はアローヘッド行列の余因子展開で厳密導出（`tE` 行が `z_logtE` 列にしか
  非ゼロを持たないため、行列式は `log(tE) + Σ_i`（各コンパニオン単独の対角項）に
  分解できる）。事前分布そのものは一切変更しない——変わるのはサンプラー座標と
  その厳密な Jacobian 補正のみ。実装は `parameterization.py` の `_TEHubBlock` /
  `_HubFluxRatioBlock`（フラックス参照が hub 経由になったデータセットの
  log-ratio 座標）。テストは `tests/test_hmc_core.py` の `test_te_hub_*`。
- parallax は既存の `direct` / `lb_logpolar` / `lb_conditional` チャートをそのまま使う。

`coordinate0` は `_prior_initial` + 各項の `suggest_initial_values`（profile solve →
Fs/Fb、point-source amp）で作る。これは既存 `CompiledTarget.__init__` の流れ。

### 2.2 flux チャート（ここが差分の中心）

MB21333 `flux_coordinate_names`：
```
log_Fs_<ref>, log_Fs_ratio_<i> (i≠ref), baseline_z_<i> (全 ds), log_k_<i> (全 ds)
```
（moasarc 側のパラメータ名は `k_<i>`／`phi_<i>` — §5.4/§5.6 で訂正した通り、線形空間の
`k` に直接 `LogFlat`/`LogUniform` などの prior を付ける設計に変わったため、
`log_` 接頭辞は付かない。）

moasarc も同じ並び。block 構成：

- `log_Fs_<ref>` + `log_Fs_ratio_<i>` → `_SourceFluxRatioBlock`
  （基準 log flux + log 比、exact Jacobian = Σ log Fs）。既存。
- baseline / blend → **`baseline_z` ではなく blend `Fb_<i>` を直接 location 座標にする**。
  `_IdentityBlock`（Jacobian 0）。MB21333 は `baseline = median + sigma*z` と
  データ駆動で中心化していたが、これは *初期化と座標スケール* のためだけに使い、
  **事前分布には入れない**（下記 §3）。moasarc では
  `flux_init` の `baseline_stats`（median, sigma）を `manual_coordinate_scales`
  相当の「座標スケール」として保持し、`_AffineBlock(loc=median_i - Fs_i0, scale=sigma_i)`
  で `Fb` を表現すれば、白色化された座標のスケールは MB21333 と同じままで
  事前分布だけ improper flat にできる。
- `k` → `k_<i>`（線形空間の誤差スケール）に直接 prior を付ける。既定は
  `LogFlat()`（`_LogBlock` に自動ディスパッチ）で、`log_k_<i>` のような
  独自座標も `_PhotometricNoise.error` 側の手動 `exp()` も不要になった
  （§5.4/§5.6 で訂正）。

### 2.3 差分の要点

MB21333 の `flux_original_log_density` は
`Normal(coordinate0, flux_logfs_prior_scale)` 等で座標に弱情報事前を入れていた。
moasarc ではこれを **全部 `Flat` / `LogFlat` に置換**：

| 量 | MB21333 | moasarc |
|---|---|---|
| `log_Fs_ref` | `Normal(·, flux_logfs_prior_scale=2)` | `LogFlat`（物理空間 `Fs_ref`、`-log Fs` が log Jacobian と相殺 → 座標上 flat） |
| `log_Fs_ratio_i` | `Normal(·, flux_logratio_prior_scale=1)` | `_SourceFluxRatioBlock` の unit Jacobian のみ → 絶対 log flux が全バンド flat-in-log |
| `Fb_i` / baseline | `Normal(·, flux_baseline_prior_scale=5)` | `Flat`（location、shift 不変、difference photometry で負も許容） |
| `k_i`（旧 `log_k_i`） | `Uniform(log k_min, log k_max)`, `0<k_min<1<k_max` 必須 | `LogFlat()`（improper, 線形空間の `k_i` に直接）が既定。データセットごとに `model.photometry.k(dataset, prior)`／`fix=` でオプトイン（§5.4/§5.6で訂正） |

現状の `BayesModel.likelihood("gaussian")` は `Fs_*→LogFlat`, `Fb_*→Flat` まで一致。
（**訂正・§5.4 参照**：当初は HANDOFF §5 に倣い `log_k_*` を
`Uniform(log 0.2, log 5.0)` の箱付きにしていたが、GP との縮退はGPの
amplitude 側の弱情報事前だけで proper 化されると判明したため、**箱はデフォルトを
外し、`k_*` も `LogFlat()` にした**（**さらに§5.6で訂正**：`log_k_*` という
座標そのものを廃止し、線形空間の `k_*` に直接 `LogFlat`/`LogUniform` prior を
付ける設計に変更。`Flat()` on `log_k` と `LogFlat()` on `k` は変数変換で
数学的に同一の密度を誘導するため、デフォルト挙動は変わらない）。箱は
`model.photometry.k(dataset, moasarc.dist.LogUniform(...))` で
明示的にオプトインするデータセット依存のチューニングとして残す。）
それ以外は「MB21333 の弱情報 Normal を持ち込まない」ことをテストで固定するだけ。

---

## 3. baseline_stats を事前分布に混ぜないこと（重要な落とし穴）

`follow_the_plan_not_shortcuts` のメモにある通り、「サンプリング領域」と「事前分布」を
混同しない。MB21333 の `baseline_z` 正規化は:

- **良い使い方**：座標の初期値 (`coordinate0`) と白色化スケール (`scales`) を
  データから決める → NUTS の warmup が速い。
- **やってはいけない**：その `Normal(median, sigma)` を尤度に足す → データを 2 度使う
  &（意図に反して）情報事前になる。

moasarc の実装では `flux_init.baseline_stats` は
`build_parameterization(...)` に渡って `_AffineBlock` の `loc`/`scale` になるだけ。
`CompiledTarget._build_log_density` が足すのは `parameter.prior.jax_log_prob`
（= `Flat` → 0）と block の `logdet` のみ。ここを分離しておく。

---

## 4. magnification エンジン層

### 4.1 バックエンドの役割分担

| | `autodiff_vbm` | `lcbinint` |
|---|---|---|
| source | uniform disk のみ | linear limb darkening |
| finite source | ESPL テーブル + hexadecapole | inverse-ray（Cartesian/polar） |
| 微分 | 解析ヤコビアン（parallax/orbital/Kepler 含む） | JAX FFI、GSL バックエンド |
| 精度 | float64 / CPU | float64 / GSL |
| moasarc | `Engine("vbm")` / `_VbmCurve` | `Engine("lcbinint")` / `_LcbinintCurve` |

`Engine("auto")`：limb darkening 指定があれば `lcbinint`、なければ `vbm`。
赤外線（PRIME H/J）は limb darkening 係数がバンドごとに異なるので `lcbinint` を選ぶ。

### 4.2 有限源ブランチの凍結（NUTS の必須要件）

MB21333 `assign_fixed_contour_masks` / autodiff-vbm `finite_mask`：
**エポックごとに point/finite の分岐をパラメータに依存させない**。
分岐がパラメータ依存だと HMC 軌道に不連続が入り発散する。

moasarc：`Numerics(finite_source="finite")` のとき
`_VbmCurve.finite_mask` を初期パラメータで一度計算して固定する（既にこの設計）。
`lcbinint` 側は `assign_fixed_contour_masks` 相当を `_LcbinintCurve` で呼び、
`nbin`（輪郭分割数）もエポック固定にする。

### 4.3 tol は厳しく（`hmc_repro` の PB24160 デバッグ知見）

MB21333 チャンピオン driver の `lom_magnifications` 既定は
`vbm_tol=vbm_retol=0.003`（native VBM / autodiff_vbm 向け）。`hmc_repro` の
デバッグ知見（`tol=0.03` が早期打ち切りで logp を −7.3・勾配を 3–11× 破壊、
`tol=0.003` で NUTS が回る）と整合する。輪郭積分の早期打ち切りが勾配を壊す性質は
`lcbinint` の inverse-ray / 輪郭分割 (`nbin`) にも同種の注意が要る。

moasarc：`Numerics` に `contour_tol` / `contour_reltol` を持たせ、
**HMC 用のデフォルトを `tol=3e-3`（VBM 既定より 1 桁厳しい）** にする。
`Engine.curve` から `vbm.Tol` / `vbm.RelTol`、`lcbinint.Options` に伝播。
ドキュメントに「HMC では緩い tol は勾配を壊す」と明記。

### 4.4 行ごとのヤコビアン破綻検出

autodiff-vbm は `grad_tol`（エポックごとのヤコビアン誤差予算、超えたら NaN 行）を
持つ。moasarc は `GradientCheck` / `check_gradients` でこれを拾い、
`CompiledTarget` の `jnp.where(isfinite, total, -inf)` で NaN を安全に落とす。
warmup 前に `check_gradients` を必須で 1 回走らせる。

### 4.5 軌道運動（LOM）：parallax + theta_star + GAPMOE を前提とした物理チャート（circular / kepler とも実装済み）

MB21333 driver の `lom_magnifications`（driver L1282）は軌道運動学
（`microlux.circular_orbital_motion_3d` / `elliptic_lom_projected` で
`s(t)`, `α(t)` を一括計算）と増光率計算を分離しつつ、**時刻ごとに変わる
分離度ベクトルをそのまま 1 回のバッチ呼び出し**（native FFI の
`binary_mag_from_trajectory`、または `jax.vmap`/`lax.map`）に渡す。
「moasarc が運動学を持ち、低レベルエンジンは瞬時増光率だけ」という分割が
オーバーヘッドを生まないのは、このバッチ呼び出しの形が静的レンズと
1 回も変わらないから（`sep` がスカラーのブロードキャストか時刻依存配列かの
違いだけ）。

同じ設計は **すでに `autodiff_vbm` 自体に内蔵されている**：
`AutodiffVBM.BinaryLightCurve`（静的）/ `BinaryLightCurveOrbital`（circular
LOM）/ `BinaryLightCurveKepler`（full Kepler）はいずれも同じ
`_binary_curve` / `binary_mag_from_trajectory` カーネルを呼ぶだけで、
orbital 版は `circular_trajectory` / `kepler_trajectory`
（`autodiff_vbm/_orbital.py`）が `sep(t)`/`y1(t)`/`y2(t)` を軌道要素から
1回のバッチ計算で作ってから同じカーネルに渡す。つまり「moasarc が独自に
運動学レイヤーを書く」必要はなく、**依存先のエンジンにすでにある解析
orbital/Kepler パスへ配線するだけ**で済む（parallax はまだ未対応のまま
`pai1=pai2=0` 固定でバイパス——`_require_coordinates` は座標が要るが
`pai1/pai2=0` で物理的に無効化されるのでダミー座標を 1 回設定するだけ）。

**設計思想（ユーザーの明示的な指示）：LOM を入れるなら全部物理的にやる。**
MB21333 driver の実チャート（L760-1000）は `w1,w2,w3`
（VBM の `gamma1,gamma2,gamma3`）を独立事前分布として直接サンプルしない。
軌道速度の**大きさ**は `theta_star, rho, piEN, piEE, s`（+ 光度からの
質量スケール）から決まるケプラー的必然量であり、自由パラメータではない。
自由なのは軌道**方向**を表す 2 次元の非制約座標 `(q1,q2)` だけ。
したがって moasarc でも「LOM を有効にする」ことは「parallax + theta_star
（GAPMOE 由来の質量スケール）を同時に有効にする」ことを常に前提とする —
バラの運動学的レートを直接サンプルする設計は採用しない。

**単位に関する重要な補足：** `ds` は投影分離度ではなく **D_S（source
distance, kpc）**——GAPMOE/銀河系モデル由来の量。`pi_rel[mas] =
1/D_L[kpc] - 1/D_S[kpc]` と `piE * thetaE = pi_rel` の関係から
`orbital_scale := 1/(D_L*thetaE) = piE + 1/(ds*thetaE)` が導かれ、
`rate_squared = orbital_scale**3 * ml * k_Gauss^2 / s**3` はそのまま
ケプラーの第三法則 `omega^2 = k^2 M / a^3` になる（`k_Gauss^2 =
2.959122082855911e-4 AU^3/(Msun day^2)`、`thetaE = kappa*M*piE` の
`kappa = 8.1429 mas/Msun`）。

moasarc 側の対応：
- `MicrolensModel.__post_init__`（`physics.py`）が
  `orbital_motion != "static"` のとき `parallax=True` を必須とする
  （`ValueError`）。`"static"|"circular"|"kepler"` の 3 モードとも
  サポート済み。
- `BayesModel._validate_configuration()`（`model.py`）が
  `orbital_motion != "static"` のとき「`theta_star` 関係
  （`@model.theta_star`）と `model.galactic_prior(provider)` の両方が
  登録されていること」もコンパイル時に強制する——LOM は常に
  parallax + theta_star + GAPMOE の三点セットが揃わないと使えない、
  という思想をそのまま検証ロジックにした。
- circular で宣言する物理パラメータは `piEN, piEE, theta_star, q1, q2, ds`
  （+ 既存の `t0,tE,u0,alpha,s,q,rho`）。kepler ではさらに `e1, e2`
  （軌道面内離心率ベクトルの非制約サンプラー座標）を追加する。
  全部「普通の」`model.prior()`/`model.theta_star()` 宣言で済み、
  **新しい `parameterization.py` の `_Block` は不要**（`_TEHubBlock` の
  ような明示的ヤコビアン機構を組む必要がない、既存の汎用スカラー
  ブロック経由でそのまま宣言できるため）。`LightCurveLikelihood.
  required_parameters` が `orbital_motion` に応じてこれらの名前を
  自動で要求する（`lightcurve.py`）。
- VBM が要求する circular の `w1,w2,w3`（`gamma1,gamma2,gamma3`）、および
  kepler の `w1,w2,w3,szs,ar` は**独立パラメータとしては一切宣言され
  ない**——`_VbmCurve.magnification()`（`engines.py`）の評価時に
  `_lom_rates_from_q_chart()` / `_lom_kepler_rates_from_q_chart()` が
  都度計算する純粋な導出値。circular は `omega0=sqrt(rate_squared)`、
  `x=-q1/omega0, y=q2/omega0`、
  `w3=omega0*sech(y)*sech(x)/sqrt(cosh(x))`（実装は log-cosh 経由で
  数値安定化）——**`w3` が恒等的に正**なので、独立 `w1/w2/w3` 事前分布
  設計で実際に再現された `w1=w3=0` 縮退分岐の NaN 勾配
  （HMC 初期対数密度が非有限になるクラッシュ）が構造的に起こらない。
  kepler は MB21333 の `_kepler_natural5` を移植：circular チャートの
  基準時刻での瞬時状態 `(r0, v0_circ, GM)` を土台に、非制約座標
  `(e1,e2)` を離心率ベクトルへ写像し、楕円軌道の瞬時速度から
  `(w1,w2,w3,szs,ar)` を閉形式で計算する（`ar=(1+e1)/(1-e1^2-e2^2)`、
  時間積分なし）。`e1=e2=0` は恒等的に circular チャートへ帰着する
  （テストで数値検証済み、
  `test_vbm_kepler_orbital_motion_reduces_to_circular_at_zero_eccentricity`）。
- 離心率ベクトルへの写像自体も MB21333 の `--kepler-e-prior` 3 モードを
  すべて移植した：`MicrolensModel.eccentricity_chart`（`"thermal"|
  "uniform_e"|"direct"`、デフォルト `"thermal"`）で選択する
  （`engines._kepler_squash_evec`）。`"thermal"`：等方分布 `p(e)=2e`
  （原点で滑らかに線形）。`"uniform_e"`：`p(e)=1`（`p(e1,e2)~1/e`、
  原点にわずかな cusp）。`"direct"`：写像なし——宣言した `e1,e2` の
  サンプラー座標が物理的な離心率ベクトルそのもの（MB21333 の旧
  `--kepler-e-prior rayleigh` に相当。ユーザー自身の `model.prior("e1",
  Normal(0, sigma))` 等がそのまま離心率の事前分布になる）。どのモードも
  原点は厳密に `e_vec=0`（circular）へ写るので、`orbital_motion="kepler"`
  はモードに関わらず `e1=e2=0` で circular に一致する。MB21333 の
  `"rayleigh"` モードに付随するソフトな `|e_vec|<1` 天井ペナルティ
  （`kepler_e_ceiling_log_penalty`）は意図的に未移植——`e1,e2` 両方の
  同時関数であり `model.prior()` の 1 パラメータ 1 事前分布という
  declarative な枠組みでは表現できないため（必要なら `sigma` を十分
  小さく選ぶなど、ペナルティなしで済む prior を選ぶ想定）。
- **既知の特異点（`e2=0.0` 厳密値）:** `eccentricity_chart` のモードに
  関わらず、物理的な離心率ベクトルの `e2` 成分がちょうど `0.0`（`e1` は
  任意）になる点は、勾配が NaN になる真の座標特異点。理由：
  `_lom_kepler_rates_from_q_chart` の
  `v0 = speed*(one_plus_e1*t_hat - e2*r_hat)` では `e2` は基準時刻
  `t_ref` における動径方向速度の係数そのもの——`e2=0` は `t_ref` が
  近点／遠点通過の瞬間であることの物理的な必要十分条件であり、そこでは
  離心近点角が厳密に `0` か `π` になる。VBM 側の Kepler 軌道計算
  （`autodiff_vbm/_orbital.py: kepler_trajectory`）はこれを
  `arccos` で再計算しており、その引数がちょうど `±1` に乗るため
  微分が発散し、連鎖律で `0×∞=NaN` になる（`e2=1e-6` 等の微小非零値
  では通常通り有限）。MB21333 driver 自身の `_kepler_v0` も同一の式
  構造を持つため、これは moasarc の移植バグではなく driver 由来の
  物理的特異点であり、`uniform_e`/root-e の写像式を直しても解消しない。
  HMC の連続サンプリングが `e2=0.0` を厳密に踏む確率は測度ゼロなので
  通常運用への実害はないが、**`e1,e2`（`"direct"` モードでは物理的な
  離心率ベクトル自体）を手動で初期化・`model.fixed()` する際に `e2=0.0`
  ちょうどを選ばないこと**。
- `_VbmCurve` は `parallax=True` のとき `Event.sky`（`SkyCoord`）から
  VBM の `"hr:mn:sc deg:pr:sc"` 座標文字列を組み立てて
  `SetObjectCoordinates` に渡し、`t0_par_fixed=1, t0_par=t_ref`
  （固定基準時刻、MB21333 の本番運用と同じ）を設定する。`MicrolensModel.
  curves()` が `Event.sky` を抽出してエンジンへ橋渡しする。
- `lcbinint` エンジンは軌道運動・parallax とも未対応のまま
  （`_require_static_binary_single` に `allow_orbital_motion=True,
  allow_parallax=True` を渡すのは `_VbmCurve` のみ）。
- GAPMOE の具体的な銀河系密度・質量モデル自体（Besançon 風のモデル等）は
  引き続きユーザー側の責任——moasarc は `model.galactic_prior(provider)`
  という汎用プラグイン点を提供するだけで、具体モデルは作らない。

---

## 5. 残差 GP 層（common latent）

現状 `BayesModel.likelihood("gp")` は `NotImplementedError`。ここを実装する。

### 5.1 構造（現行 driver の source-magnified SHO-GP + common-latent の系譜）

- tinygp `kernels.quasisep`（Matern32 / Matern52 / StableSHO）+ `QuasisepSolver`
- **1 本の GP** を全データセットを連結・時刻ソートした共通時間軸上に張る
- residual transform：
  ```
  D_i(t)   = Fs_i                      (source-magnified GP を使わない場合)
           = Fs_i * A_i(t)             (source-magnified の場合)
  residual = (flux_i - mu_i) / D_i
  white_i  = k_i * ferr_i / D_i
  logL     = gp.log_probability(residual[sort_order]; diag=white^2)
             - Σ_i Σ_t log D_i(t)      ← flux-space からの Jacobian
  ```
- kernel hyper：`log_amp`, `log_tau`（Matern）または `log_period`, `log_Q`（SHO）を
  座標に追加。事前分布は弱情報で可（flux/k とは別問題、ここは MB21333 のまま）。

### 5.2 activity_tau（赤外線・小サンプルで効く）

MB21333 `gp_tau_activity`：
```
sigma_ref  = k_i * median(ferr_i)
amp_ratio  = gp_amp^2 / (gp_amp^2 + sigma_ref^2)
activity   = 0.05 + 0.95 * amp_ratio
log_tau の有効レンジを activity で収縮
```
GP 振幅が白色誤差に対して小さいとき（PRIME_H n=486, PRIME_J n=68 のような
小・低 S/N データ）、`log_tau` が事前レンジ内をランダムウォークして発散するのを防ぐ。
moasarc では `_ResidualGPTerm.gp_log_tau_bounds(values)` として実装。

### 5.3 moasarc API 形

```python
model.likelihood("gp", kernel="matern32", common_latent=True, source_magnified=False)
```
内部で `_ResidualGPTerm`（`hmc_compatible=True`,
`required_parameters = LC params + Fs_* + k_* + gp hypers`）を登録。
`log_density(values)` が上記 logL を返す。`profile` との違いは Fs/Fb を
解析消去しないこと（GP があると weighted LSQ が閉じない）。

### 5.4 k はデフォルト improper、箱はオプトイン（HANDOFF §5 からの訂正）

HANDOFF §5 / MB21333 は `k` を箱 `[k_min, k_max]`（`Uniform(log k_min, log k_max)`,
`0<k_min<1<k_max`）に固定していた。moasarc も当初これを踏襲したが、以下の再検討を
経て**デフォルトを外し、`log_k_<ds>` も flux 同様 `Flat()`（improper）にした**：

1. **GP なしの場合**：純粋なガウス尤度で `k` に関する対数尤度は
   `-N log(k) - (1/(2k^2)) Σ(rᵢ/σᵢ)^2` の形になり、`k→0`・`k→∞` どちらでも
   `-∞` に発散する単峰関数。MLE は `k^2 = (1/N)Σ(rᵢ/σᵢ)^2` で一意に定まる
   （分散推定と同じ形）。つまり**尤度自体が `k` を締め上げるので、箱が
   なくても事後は proper** になる。
2. **GP ありの場合**：`k` と GP amplitude（`gp_log_amp`）の間に縮退方向が
   あっても、`gp_log_amp` には既に弱情報 `Normal` 事前が乗っている
   （§5.3・`gp.py` の `_kernel_priors`）。退化方向に沿って積分すると
   実質動くのは `gp_log_amp` 側であり、そこに乗っている proper な事前
   （たとえ弱くても）を可逆な再パラメータ化で引き戻せば、`k` 側が
   improper でも**同時事後は proper**になる（ガウス積分の平行移動不変性で
   有限に収束することが確認できる）。
   - ただし「事後が proper」と「NUTS がそこを効率よく探索できる」は別の話：
     弱情報 Normal は退化方向にかなり広い谷を残しうるので、実運用で
     divergence が増えるようなら、その時に初めて `k_bounds` で箱を絞る
     （= サンプラー幾何のための実務的チューニングであって、propriety の
     保険ではない、という位置づけに訂正）。

実装（**§5.6 でさらに訂正**、以下は現行の設計）：
`model.photometry(reference=...)` はデータセットの束を確定させるだけで、
`k`/`jitter` 用のキーワードは持たない。個々のデータセットの誤差モデルは
`model.photometry` に生えた per-dataset の名前空間メソッドで宣言的に構成する：

```python
model.photometry(reference="I")
model.photometry.k("H", moasarc.dist.LogUniform(0.2, 5.0))
model.photometry.jitter("H", moasarc.dist.LogUniform(0.2, 5.0))
model.photometry.jitter("I", fix=1.5)
```

- `model.photometry.k(dataset, prior=None, *, fix=None)` — 何も呼ばなければ
  全データセットが既定で `k_<ds> ~ LogFlat()`（improper）を持つ。`prior=` で
  そのデータセットだけ別の prior（`LogUniform` で箱を付けるなど）に差し替え、
  `fix=value`（`value>0`）で `model.fixed(f"k_{ds}", value)` に固定する。
  `fix=1.0` は旧 `k=False`（誤差スケールなし）と数学的・数値的に同一。
  `k` は常に「有効」——off という特別な状態はなく、サンプルされているか
  固定されているかの二択のみ。
- `model.photometry.jitter(dataset, prior=None, *, fix=None)` — こちらは
  データセットごとに完全にオプトイン。一度も呼ばれていないデータセットには
  `phi_<ds>` パラメータ自体が存在せず、加法的フロアの計算も一切走らない
  （§5.5）。呼ばれた場合の既定 prior は `Uniform(0, pi/2)`、`fix=value`
  （`0<=value<pi/2`）で固定も可能。

### 5.5 任意の追加ノイズ次元：`phi_<ds>`（乗法的 k と加法的フロアの混合角）

`model.photometry.jitter(dataset, ...)` を呼んだデータセットだけ**オプトイン**
（呼ばなければ既定で無効、既存挙動に一切影響しない）。`k` の prior・固定値
（§5.4）とは完全に独立な次元。動機：
`k` だけでは表現できない加法的な誤差フロア（jitter / excess noise）を追加したい。

素朴に `sigma_eff,i^2 = k^2 sigma_i^2 + S^2` として `S`（加法項）を直接
サンプルすると `k` と `S` が強く相関する。これを避けるため、各データセット
固有の代表誤差スケール `sigma_star = geomean_i(effective_flux_err_i)` で
無次元化し、`A = k*sigma_star`（乗法的寄与）と `S`（加法的寄与）を極座標
`phi = arctan(S/A) ∈ (0, pi/2)` に変換する。`phi` に「乗法的か加法的かの
先験的な区別はない」という意味で `Uniform(0, pi/2)` を置くと、これは
`r = tan(phi) = S/(k*sigma_star)` に対する **Half-Cauchy(1)** 事前分布と
数学的に同値（変数変換：`dr = sec^2(phi) dphi` ⇒ `p(r) = (2/pi)/(1+r^2)`）。
`phi` を有界区間上のフラット事前として直接サンプルするのは、Half-Cauchy を
NUTS でサンプルする際の裾の重さ・`r=0` 境界の悪条件を避ける標準的なテクニック
でもある（`r` を直接置くより `phi` の方が幾何的に扱いやすい）。

実装：

```
sigma_eff,i = k * sqrt(sigma_i^2 + (sigma_star * tan(phi))^2)
```

`phi=0` で厳密に今日の `k*sigma_i` に一致する（後方互換の境界確認済み）。
`k` 側の設定（§5.4、on/off・箱の有無いずれも）は変更しない——`phi` は k とは
独立な、データセットごとに独立な新しい次元として追加する
（`phi_I`, `phi_H`, ... が互いに無関係に効く。
複数バンド間で jitter の大きさを共有する必要が出てきた場合は、将来
`shared=True` のような明示的なオプトインを別途検討する）。
`sigma_star` は `model.photometry()` 呼び出し時に実データの
`effective_flux_err`（`LightCurveData.k`/`emin` 適用後の固定値、jitter とは
無関係な既存の固定リノーマライズ）から一度だけ計算する。

実装：`photometry.py` の `_default_phi_prior()` / `_PhotometricNoise.jitter_priors`
（データセット名 → prior のマッピング）/ `sigma_star` フィールド、
`model.py` の `_PhotometryNamespace.jitter()`。
既存 `_scalar_block`（`Uniform` の汎用ディスパッチ）がそのまま `phi_<ds>` を
処理するため、新しい `_Block` サブクラスは不要。テストは
`tests/test_hmc_core.py` の `test_jitter_*`。

### 5.6 `k` を線形空間で直接サンプルする設計への訂正（§5.4 のさらなる訂正）

§5.4 の当初実装は `log_k_<ds>` という対数座標を用意し、`_PhotometricNoise.error`
側で手動 `exp()` していた。しかしこの `log()`/`exp()` の往復は不要と判明した：
`priors.py` の `LogUniform(lower, upper)` は**線形空間**の境界を取り、
`optimizer_transform="log"` を持つため、`parameterization.py` の
`_scalar_block` ディスパッチで `_LogIntervalBlock` に落ちる——つまり decode
された値は最初から線形空間の `k` そのものになる（`LogFlat()` も同様に
`_LogBlock` へ落ち、線形空間で正）。したがって `k_<ds>` という**線形空間の
パラメータ名**に `LogFlat`/`LogUniform` prior を直接付ければ、`log_k_<ds>`
という独自座標も `error()` 内の手動 `exp()` も丸ごと不要になる。

さらに、`k` に関しては「サンプルする」か「固定する」かの二択に一本化した
（§5.4 の `k=True`/`k=False`/`k_bounds=` という 3 系統のキーワードは廃止）。
`fix=1.0` は旧 `k=False` と数値的に完全に等価であるため、`_PhotometricNoise`
に「off」という別状態を持たせる必要がなくなり、`disabled_datasets`
（profile 尤度専用の「常に scale=1」パス）だけを特別扱いすれば済む。

これに伴い、per-dataset の宣言的 API（`model.photometry.k(dataset, ...)`
`model.photometry.jitter(dataset, ...)`）を `model.py` の
`_PhotometryNamespace` として導入した。将来的に光源等級のような他の
per-dataset な設定（例：`model.photometry.SourceMagnitude(dataset, ...)`）も
同じ名前空間にメソッドを足すだけで拡張できる設計。

---

## 6. Fisher 白色化 / dense mass

MB21333 `compute_fisher_transform` / `load_or_compute_fisher`：

- LC/flux パラメータの Fisher 情報 `J^T C^-1 J`（`J` = model flux のパラメータ微分、
  `C` = 有効共分散）と、GP 尤度のクロスメトリックを合成
- その平方根で座標を白色化 → 勾配ノルムが劇的に下がり NUTS が回る
- pilot warmup（250/250）→ Fisher 再計算 → production warmup

moasarc 実装：

- `parameterization.py` に `compute_fisher_transform(target, position)` を追加
  （`jax.jacfwd` で `_fitted_flux` / curve のヤコビアン、`weight` から `C^-1`）
- `CompiledTarget` に「白色化後座標」を挿む `_WhitenBlock`（`_AffineBlock` の
  行列版、`scale` が下三角）を先頭に足す
- `hmc.NUTSConfig` は既に `pilot_warmup=250`, `pilot_samples=250`, `dense_mass=True`。
  `NUTS.run()` の parallax pilot の後に **Fisher pilot** を 1 段追加：
  pilot サンプルの中央値で Fisher を計算 → `_WhitenBlock` を更新 → production。
- PB24160 教訓：θ+flux+GP 全体の FD Hessian は LLVM OOM。**full Hessian は取らない**、
  ブロック対角（LC/flux ブロックと GP ブロックを別々に）+ クロス項のみ。

---

## 7. theta_star / galactic prior 層

既存 `_ThetaStarTerm`（conditional log-normal、`LogFlat` 測度が log 座標 Jacobian と
相殺）と `_GalacticPriorTerm` で概ね足りる。MB21333 / PB24160 との整合：

- `theta_star = exp(log_centre + z * log_sigma)`、`z ~ N(0,1)` は
  `_ThetaStarTerm` が `log(theta)` の Normal 密度として持っているので等価。
- 表面輝度関係 `log10(2θ*/mas) = a0 + a1 (V-I)0 − 0.2 I0` は
  `StellarModel.surface_brightness_relation`（既定 `a0=0.5014135, a1=0.41968496,
  intrinsic_ln_scatter=0.051`）。PB24160 の複数カラー解（IH / JH / VI / VH）は
  `source_photometry` コールバックの入力（どのバンド対を使うか）で表現し、
  moasarc 側は解ごとに別 `BayesModel` を組む（参照 `event/PB24160` の
  `chain_08_{IH,JH,VI,VH}_logthS` がまさにこれ）。
- galactic / GAPMOE flow prior は `model.galactic_prior(provider)` に
  正規化フロー provider を渡す形。`galactic_term_batch_recompile` のメモに従い
  provider 側で batch を 2 冪パディングすること。

---

## 8. NUTS 実行フロー（`hmc.NUTS.run()`）

既存の流れを維持し、Fisher pilot を挿入：

```
1. parallax pilot（必要時）
     direct → ring-like 判定 → fit_conditional_parallax → lb_conditional チャート採用
2. Fisher pilot（新規）
     pilot_warmup で粗く回す → 中央値で compute_fisher_transform → _WhitenBlock 更新
3. production
     num_warmup / num_samples / num_chains、target_accept=0.9、max_tree_depth=10、
     dense_mass=True、x64=True
4. divergence retry
     divergence_fraction > divergence_threshold(0.01) なら target_accept を上げて再試行、
     max_retries 回、最小 divergence の試行を採用
```

`--num-warmup 0` の NumPyro クラッシュ回避（`num_warmup>0` のときだけ `warmup()` を
呼ぶ）も移植。チャンク継続は `mcmc._warmup_state = last_state`。

---

## 9. 赤外線データ（PRIME H / J）固有の配慮

PB24160 から採るのはこの 2 点のみ：

1. **limb darkening がバンド依存** → `lcbinint` バックエンド、`LightCurveData` の
   `limb_darkening` をバンドごとに設定（`Engine("auto")` が LD 指定を見て `lcbinint`
   を選ぶ）。
2. **source color 解の多重性**（IH / JH / VI / VH）→ §7、解ごとに別 `BayesModel`・
   別ラン。`StellarModel.surface_brightness` の `source_photometry` コールバックで
   どのバンド対を使うかを切り替える。

付随して効くと思われる点（MB21333 の機構で自然にカバーされる）：per-dataset `k_i`
（H/J はゼロ点・系統誤差が I と異なる）、小サンプル（PRIME_J n≈68）では
`source_magnified=False` の共通 latent GP の方が安定。

---

## 10. 実装ステップ（フェーズ分け）

| Phase | 内容 | 触るファイル | 状態 |
|---|---|---|---|
| 0 | `likelihood("gaussian")` の `log_k_*` を `Flat()` → `Uniform(log 0.2, log 5.0)` に変更 + 挙動固定テスト（flux は `LogFlat`/`Flat` で座標上 flat、`_SourceFluxRatioBlock` の Jacobian、k は箱内フラット）。**その後 §5.4/§5.6 の訂正を経て、`log_k_*`（改名 `k_*`）は既定 `LogFlat()`・箱はデータセットごとに `model.photometry.k(dataset, moasarc.dist.LogUniform(...))` でオプトインする per-dataset 名前空間 API（`model.photometry.k()`/`.jitter()`）に再設計済み** | `photometry.py`, `model.py`, `tests/test_hmc_core.py` | ✅ 完了 |
| 1 | HMC 尤度に入る曲線の輪郭 tol を強制硬化：`Numerics.hardened_for_hmc()` / `Numerics.for_hmc()`（未設定の `tol`→`3e-3`、`reltol`→`1e-3`）を追加し、`likelihood()` 経路のみ `_hmc_numerics()` / `_likelihood_terms()` で適用。`predict`/作図は user の `Numerics` を素通し。**k バウンドは `Numerics` に足さない**（数値精度オブジェクトに prior 境界を混ぜない ＝ 「サンプリング領域 vs 事前」混同の回避、データセットごとの `model.photometry.k(dataset, prior)` に一本化）。残：`_LcbinintCurve` の `finite_source`/輪郭マスク固定は lcbinint API 未調査で未着手、`engines.py._import_backend` の worktree fallback バグは既知・未修正（PYTHONPATH で回避中） | `physics.py`, `model.py`, `tests/test_hmc_core.py` | 🟡 tol 硬化のみ完了 |
| 2 | `_TEHubBlock`（tE-hub、`tE*u0`/`tE*rho`/`tE*q`/`log(tE*Fs_ref)` 不変量、**必須**）+ `_HubFluxRatioBlock`（hub 経由フラックス参照の log-ratio 座標）を parameterization に追加。事前分布は無変更、Jacobian のみ厳密補正（アローヘッド行列の余因子展開）。境界付き companion（`Uniform`/`LogUniform`）もシアー付き sigmoid でハードカット無しに対応。GAPMOE 有効時は `rho`/`q` を強制 log ペアリング | `parameterization.py`, `target.py`, `tests/test_hmc_core.py` | ✅ 完了 |
| 3 | `_ResidualGPTerm`（common latent, tinygp quasisep, D 割り + `-Σ log D`）と `model.likelihood("gp", ...)` の実装。GP は Gaussian 尤度を **置換**（観測モデルそのもの）、`LightCurveLikelihood` を内部合成して曲線選択 / profile-solve 初期化 / mean 予測を再利用。kernel = `matern32`/`matern52`/`exp`/`sho`、GP hyper（`gp_log_amp`/`gp_log_scale`[/`gp_log_quality`]）は弱情報 `Normal`（§11）。`source_magnified`（既定 True、`D_i=Fs_i·A_i`）/`common_latent`（True のみ）/`jitter` オプション。連結時刻のソート順は build 時に静的計算（hot path に argsort なし・再コンパイル回避）。残：`activity_tau` 縮小は未実装（opt-in 予定） | `gp.py`（新規）, `model.py`, `tests/test_hmc_core.py` | 🟡 activity_tau 以外完了 |
| 4 | `compute_fisher_transform(target, position)`（jitted target の autodiff Hessian → 固有値フロア射影 → `chol(M^-1)` 下三角）+ `ParameterizationPlan.whitening`（`_WhitenBlock` 相当のプラン先頭線形前処理 `z = centre + L·w`、logdet = `Σ log|diag L|`、既定 None で挙動不変）+ `NUTS.run()` の Fisher pilot（`NUTSConfig.fisher_pilot=True`、pilot 中央値位置で Fisher 計算 → whitening 付きで production 再コンパイル、gradient 有限性を probe してから採用、失敗時 None にフォールバック）。full FD Hessian は取らない（PB24160 OOM 教訓） | `parameterization.py`, `hmc.py`, `target.py`, `model.py`, `tests/test_hmc_core.py` | 🟡 単一ブロック whitening 完了、LC/flux・GP のブロック対角分割は未実装（現状フル autodiff Hessian で足りている） |
| 5 | PB24160 PRIME H/J を使った E2E スモーク（`tests/test_pb24160_e2e.py`、`@pytest.mark.slow` で既定除外＝`addopts = -m 'not slow'`）。champion 中央値で幾何を固定、t0/tE/u0 に実 prior、1 チェーン warmup12/samples12 + Fisher pilot、`fisher-pilot` role の存在・サンプル有限性・発散率 < 0.5・t0 が champion ±0.5 を検証。H を 4:1 間引き＋`max_tree_depth=5` で ~30s。データ欠如時は skip（`PB24160_DATA` env で上書き可） | `tests/test_pb24160_e2e.py`（新規）, `pyproject.toml` | ✅ 完了（`-m slow` で ~30s パス） |

Phase 0–1 は既存挙動の固定と数値ガードなので低リスク。Phase 3–4 が本丸。

---

## 11. 未解決 / 要確認

- Fisher をブロック対角のどこで切るか（LC+flux / GP / theta_star の 3 ブロック案）
- k の箱レンジ（MB21333 の 0.2–5 を踏襲で良いか、赤外で広げるか）
- `source_magnified` GP をデフォルト ON/OFF どちらにするか（小データは OFF 推奨）
- GP hyper の事前分布だけは弱情報のままで良いか（flux/k と違い scale/location の
  綺麗な不変性議論が薄い。MB21333 準拠で当面 OK と判断）
