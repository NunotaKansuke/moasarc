# PSK-LAPS gamma 空間本番ラン：何を事後化したか、どうサンプルしたか

対象ラン: `runs/psk_gamma_production_20260723_final`
ドライバ: `benchmarks/run_roman_caustic_physical_psk_gamma_production.py`
完走結果: `log Z = -40578.996 ± 0.775`, posterior 4,536 点、importance ESS = 4,123

これは Roman caustic-physical GULLS fixture の **14 次元**推論である。前半の9次元は
光度曲線パラメータ、後半の5次元は「その瞬間の投影された軌道状態」を表す gamma
座標である。物理量 (`M_L, D_L, D_S, μ, a, e, i, Ω, ω, ν`) は直接サンプルせず、
最後にこの14次元と source の角半径 `thetaS` から導出する。

この文書では、特に混同しやすい二種類の「分布」を分けて記す。

* **target (`gamma_star`)**: 最終的に欲しい、光度曲線尤度・物理的な銀河/source
  項・座標 Jacobian を全部含む非規格化事後。
* **reference (`q0`)**: SMC を開始しやすくするためだけの近似分布。真値をアンカーに
  使う箇所があるが、最終 target の事前情報ではない。温度 `beta=1` で厳密に補正される。

## 1. サンプルした座標と物理量への写像

サンプル座標は以下の順序である。

| ブロック | 座標 | 備考 |
|---|---|---|
| 光度曲線 (9) | `t0, tE, u0, rho, q, s, alpha, piEN, piEE` | `q, s` は optimizer 内では `log q, log s` |
| 軌道 gamma (5) | `g1, g2, g3, lom_szs, lom_ar` | `gamma_1, gamma_2, gamma_3, r_s, a_s` |

`BinaryKeplerParamType` の `_lc_to_phys_kepler` が、上の14次元、`thetaS`、および
地球速度 `vEarth` を使って物理量へ写す。ここで `thetaE = thetaS/rho`、
`piE = hypot(piEN, piEE)` を用いる。`D_S` は15番目の自由パラメータではなく、
Kepler の関係式からこの写像の内部で解かれる。

以前の element-space PSK で使った

`(log_s, h, k, cos_i, mean_longitude)`

は今回の直接サンプル座標ではない。比較用には物理事後から
`h = sqrt(e) cos(omega)`, `k = sqrt(e) sin(omega)` として復元できる。

## 2. target 側の事前分布・制約

### 2.1 光度曲線座標の有限な支持域

以下は探索を有限にするための箱である。光度曲線尤度が十分鋭いため、実際の結果を
決めることを意図した情報的 prior ではない。

| 座標 | target での支持域 |
|---|---|
| `t0` | fixture truth ± 1 d |
| `tE` | Uniform(15, 45) d |
| `u0` | Uniform(0.005, 0.10) |
| `rho` | Uniform(0.0008, 0.008) |
| `q` | LogUniform(1e-4, 1e-2) |
| `s` | LogUniform(0.6, 1.4) |
| `alpha`, `piEN`, `piEE` | 各 Uniform(-0.5, 0.5) |

`q, s` を optimizer 座標で対数化していることによる変数変換は Model 側で一度だけ
計上される。pocoMC に二重の bounded transform は掛けていない。

### 2.2 gamma 軌道座標の箱は「科学的 prior」ではない

`g1,g2,g3 ∈ [-3,3]`, `lom_szs ∈ [-250,250]`, `lom_ar ∈ [-60,60]` の広い箱を
置いた。これは pocoMC の探索域を定義するだけで、物理的な軌道分布を主張するものではない。

実際の物理的制約は次で与わる。

1. `tE > 0` かつ `lom_ar > 0.5` の早期 guard。
2. `BinaryKeplerParamType` の gamma→物理量写像の可逆性・bound orbit 条件。
   不正な点は Jacobian が `-inf` となり target から除外される。
3. 銀河モデルの密度（レンズ・ソース距離、質量、相対運動、event rate を含む）。
4. 導出された半長軸に対する `p(a) ∝ 1/a`, `0.01 < a < 100 AU`。

従って「gamma 座標で平坦だから、物理軌道要素でも平坦」ではない。座標 Jacobian と
銀河モデルが物理的な重みを決める。

### 2.3 銀河・source の事前

実運用の `gapmoe.Model` を、このイベント固有の `(l,b)=(-0.409386,-1.20643)` の
genulens pre-run と CMD table から構築した。数値設定は integration samples = 32、
direction samples = 16、event-rate 有効である。

source の見かけ等級を固定観測値として条件付けるのではなく、下記のように潜在 `Fs` から
各 Sobol node ごとに生成する。その source 色・等級と同じ node の `thetaS` を、銀河の
**joint** source-photometry density に渡す。このため source/CMD の情報は target の一部で
あり、単なる後処理の換算ではない。

## 3. 光度曲線尤度、Fs/Fb、thetaS の周辺化

### 3.1 光度曲線尤度

データは Roman の `F146`, `F087`, `F213` の3バンド。`lcbinint` の有限源・年周視差・
Kepler 軌道運動モデルで各時刻の増光率を出し、Gaussian likelihood を用いる。

各バンドのモデル flux は概念的には

`F_model(t) = Fs * A(t; theta_LC) + Fb`

である。ここで `Fs, Fb` は MCMC の明示パラメータにせず、
`model.likelihood("gaussian", flux="marginalize")` によって線形 flux 条件付き分布として
解析的に周辺化する。尤度評価では各バンドについて fitted flux と、必要ならその
Student-t 条件付き分布の `mean, scale, df` が EvaluationContext に残る。

したがって `Fs` を真値に固定していないし、blend をゼロに固定してもいない。`Fb` は
尤度の線形解として周辺化され、`Fs` は次節の source 物理項にも伝播する。

### 3.2 flux から thetaS・等級へ

各 target 評価では、flux 条件付き分布と `thetaS` scatter を共有する、scramble 済みで
seed 固定の **16 点 Sobol** 積分を行う。

1. バンドごとの線形 flux 条件付き分布から Sobol node ごとの `Fs` を決める。
   条件付きにならないバンドは fitted `Fs` を node 全体に複写する。`Fb` も同様に保持する。
2. simulator の light-curve 正規化を source fraction で戻す。
   `F146` について
   `log(thetaS) = log(thetaS_fixture) + 0.5 log(Fs_F146 / source_fraction_F146)`。
3. 同じ node の3バンド `Fs` を catalog zero-point に変換して、潜在 source 等級
   `m_band = m_catalog_band - 2.5 log10(Fs_band/source_fraction_band)` を作る。
4. `log(thetaS)` に幅 `sigma_log(thetaS)=0.05` の正規 scatter を掛ける。
5. flux が非正または relation が未定義の node は捨てる。残った node ごとに銀河＋CMDの
   joint density を計算し、log-mean-exp で16 node を周辺化する。

重要なのは、`thetaS` と色を別々に引かないことだ。同じ `Fs` node から両方を作るので、
「ある thetaS には別の source colour を組み合わせる」という不整合が入らない。

この周辺化済み joint density が、光度曲線尤度とともに target に加わる。

### 3.3 thetaS の事後サンプルはどう得たか

最終 particle ごとに、上の16 node を再評価し、その joint log weight に比例して1 node を
抽選した。その node の `thetaS`, `Fs_*`, `Fb_*` を `posterior.npz` に保存している。
次に抽選済み `thetaS` を `_lc_to_phys_kepler` へ入れ、物理パラメータを得た。

よって `theta_star_samples` は「固定した thetaS」ではなく、flux/CMD/銀河条件付きの
`p(thetaS | 光度曲線座標, data)` からの1抽選である。現在の実装ではこの node 情報を
SMC 中に永続化しないため、完走後に一度再評価した（今回の遅い後処理の理由）。

## 4. Monte Carlo: q0 から target への LAPS-SMC

### 4.1 初期 reference q0

初期分布は14次元の積

`q0(y,z) = q_LC(y) * r_orbit(z)`

として作った。`y` は9個の光度曲線座標、`z` は5個の gamma 軌道座標である。

* **q_LC(y)**: fixture truth を中心に、`t0:0.05`, `tE:0.5`, `u0:0.004`,
  `rho:1e-4`, `log q:0.05`, `log s:0.02`, `alpha:0.02`, `piEN:0.03`, `piEE:0.03`
  の Gaussian jitter を4,096点生成し、自由度5の（対角）Student-t reference に fit。
* **r_orbit(z)**: H3 の orbit completion で2,048点を生成する。この初期 cloud のためだけ、
  truth の非軌道座標と truth `thetaS` をアンカーに使用した。`D_S` は 5--12 kpc の補助 prior
  から引いて軌道 completion を作る。この `D_S` prior と truth anchor は target には入らない。
* **screening**: 上の orbit draw を、実銀河密度が有限かで選別した。2,253点中653点を残し、
  その点群の各座標標準偏差の0.2倍を幅とする kernel mixture を `r_orbit` とした。

この q0 は良い開始点を作るための道具であり、科学的な結論を q0 に押し付けない。q0 の
近似が粗くても、後述の bridge で `beta=1` に到達すれば正しい target になる。

### 4.2 pocoMC に渡したもの

pocoMC の API 上の `prior` には **科学的 prior ではなく q0** を渡す。擬似 likelihood として

`log L_bridge(u) = log gamma_star(u) - log q0(u)`

を渡した。したがって中間分布は

`pi_beta(u) ∝ q0(u)^(1-beta) * gamma_star(u)^beta`,  `0 ≤ beta ≤ 1`

となる。

* `beta=0`: 初期 reference `q0`。
* beta を上げるたび: bridge factor で重みを更新し、粒子を resample/rejuvenate する。
* `beta=1`: `pi_1 ∝ gamma_star`。q0 も truth anchor も式から完全に消える。

今回の設定は `n_active=256`, `n_effective=512`, `n_total=4096`, `n_evidence=4096`,
`precondition=True`, seed `20260723`。pocoMC は active particle を MCMC で動かし、
precondition が有効なため途中粒子から normalizing flow を学習して座標を整形した上で
preconditioned MCMC move を行う。尤度評価は `vectorize=True` で48 workerへ送り、
各 worker は独立した lcbinint + gapmoe model を持つ。

実際には bridge-at-truth が `-40531.87` と大きく、q0 と target の乖離は無視できない。
そのため初期 beta は小さく、SMC が段階的に target 側へ移った。checkpoint は5 iteration
ごとに保存した。

### 4.3 q0 を引いても target を壊さない理由

`log gamma_star - log q0` を「尤度」と呼んでいるのは pocoMC の引数名に合わせた便宜上の表現。
通常の観測尤度ではない。pocoMC 内部で `q0 * exp(beta * (log gamma_star-log q0))` を作るため、
beta=1 では厳密に `gamma_star` が残る。reference の密度を target の prior と二重計上しては
いない。

## 5. 成果物と読む順序

| ファイル | 内容 |
|---|---|
| `posterior_raw.npz` | gamma 空間の座標、重み、bridge log density。後処理失敗時も残る |
| `posterior.npz` | raw に加え、条件付き抽選した `thetaS`, `Fs_*`, `Fb_*`、導出物理量 |
| `summary.json` | logZ、ESS、重み付き平均等 |
| `corner_lightcurve.png` | 14個の直接サンプル座標の corner plot |
| `corner_physical.png` | 導出された11物理パラメータの corner plot |

このランの「真値」は synthetic fixture の注入値であり、corner plot の青いガイド線である。
真値を使ったのはこの fixture 向け reference の開始設計であって、target の物理 prior を
真値中心にしたという意味ではない。

## 6. 既知の改善点

physical post-processing は、最終 sample について source node の重みを再計算している。
これは target 評価中に一度計算している情報だが、現状は worker から scalar log probability
しか返さず、node artifacts を持ち帰らない。最終粒子に node weight と flux draw を追従させる、
または後処理を worker pool へ並列再投入すれば、壁時計時間は削減できる。これは最終事後の
定義を変える改善ではない。
