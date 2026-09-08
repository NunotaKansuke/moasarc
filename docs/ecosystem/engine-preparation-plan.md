# エンジン固有のwarmup・ライトカーブ最適化 接続計画

2026-09-08初版、2026-09-09実装更新。準備は明示的な
`Numerics(execution="prepared")`（別名`"warmup"`）で起動し、通常の`auto`／`batch`
経路の数値ターゲットは変更しない。LCBININTの固定route実行器とMOASARCのcurve寿命を
接続し、値・幾何5列の初期一致を確認できない計画はインストールせず既存経路を保持する。

## 1. 結論と今の立ち位置

**初回の幾何所有・微分接続と軌道の準備経路まで実装したが、エンジン固有の準備最適化を
全部使えているわけではない。** 明示的な`prepared`で、LCBININTのstatic binary／constant
`s`に対する固定route・group実行、値と幾何5列JVPの受入、point-source native FFIを接続した。
さらに、変化する`s(t)`はfinite-sourceをnative trajectory dispatcherへ一括で渡し、point-only
行は既存point計画へ分けられるようにした。元repoの`LightCurve.warmup()`全機能、動的`s`の
固定route（point/hex/Cartesian/polar）の全array FFI、VBM固有の準備は未接続。exact-result
cacheは準備計画の代替ではなく、native route内の再利用として別に扱う。

ここでいうwarmupは**積分エンジンの事前準備**であり、NUTSのステップ幅／質量行列
適応ではない。JITコンパイル、native seedの初回充填、計算法の校正も分けて扱う。

| 最適化 | 現在のMOASARC接続 | 調査結果・残作業 |
| --- | --- | --- |
| 天体暦・観測点の事前計算、幾何JIT | 接続済み | MOASARC所有を維持 |
| ライトカーブをまとめてnativeへ渡す | 両engineで接続済み | Pythonから時刻ごとに呼んでいない |
| 同じadapter／JITを予測と尤度で共有 | 接続済み | engineの準備計画も同じ寿命で保持する |
| LCBININTのworker-local計算器 | 接続済み | 既存exact cacheを保持。prepared point forwardは`binary_mag0_cached`の連続warm-startを使用。critical-event経路は旧caustic/routerを通らない |
| LCBININTの同一幾何・値／Jacobian cache | 接続済み | 1 worker最大1,024件。入力変更では原則miss |
| LCBININTの時刻別route／解像度のwarmup | **明示preparedで接続** | static/constant `s`はpoint／hex／Cartesian／polarの固定routeを保持。`s(t)`のfinite-sourceはtrajectory dispatcherがepoch別に安全routeを選び、point-only行はpoint計画へ分離 |
| LCBININTのplanned JAX grouped execution | **初回版＋軌道経路を接続** | `lcbinint_jax.planned` がgroup化し、固定routeをJAX微分可能なcallableとして保持。dynamic finite-sourceはarray separationを受けるnative trajectory FFI、point groupはarray-native FFI（未ビルド時はJAX fallback）。固定routeのfinite-source array FFIは次段階 |
| LCBININTのCartesian seed/support cache | 現行critical-event経路では未使用 | inverse-ray側の機能。結果cacheとも近接入力continuationとも別 |
| VBMの1呼び出し内の計算器共有 | 接続済み | native epoch loop内で同じVBMインスタンスを使用 |
| VBMの呼び出し間の永続workspace | 専用接続なし | 一方で関数staticの係数cacheは存在。「毎回全状態を捨てる」とは言えない |
| VBMのBinaryMag2の自動近似選択 | 標準finite AD経路では未使用 | 現行はcontour supportと整合する値／微分。単純置換不可 |

前回の152件＋18件の成功は現行geometry bridgeの検証であり、今回のprepared routeの
受入とは別である。約35 ms→16 µsも3時刻の完全一致入力の結果cache測定であり、
近傍パラメータを連続評価するwarmupの高速化実績に読み替えない。preparedの実測は
下記P5の小規模smokeに限定し、route全体の採用判断はまだ行わない。

## 2. 実際に確認したコード

### 2.1 LCBININT：モデル／ライトカーブ単位のwarmup

元repoの `python/lcbinint/__init__.py:321` の `LightCurve.warmup()` は、
時刻別のmethod/resolution、基準値、予算、幾何snapshotを保持する。
`_matching_warmup()` は時刻と設定を照合し、物理パラメータの完全一致は要求しない。
したがって近いproposalでも現在の幾何を再計算し、同じroute／解像度を使う。
過去の増光率を返す仕組みではない。

`python/lcbinint/warmup.py:784` の `build_warmup_report()` は、通常routerで候補を
取り出し、inverse-ray候補について別の精細化・比較を行う。Cartesian/Polarの
候補解像度や時間を調べるため、単なる安価なJIT起動ではない。
`build_jax_warmup_report():293` はnativeの時間でJAXのrouteを決めず、JAX自身の
automatic dispatcherから候補を取り、基準との比較後にコンパイル・初回評価する。

ここは既存実装の良い分離として維持する。**native単体で速いmethodが、JAXの
group実行でも速いとは限らない。** MOASARC経由の実行単位で計画を選ぶ必要がある。

`python/lcbinint/jax_backend.py:1042` の `make_preplanned_magnification()` は
モデルから幾何を作る上位wrapper。そのまま呼ぶと幾何の所有をLCBININTへ戻してしまう。
一方、下位の `lcbinint_jax/planned.py:make_result_function()` は既に
`x,y,separation,q,rho,c,d` を受け取る。**再利用の本命はこちらと既存の校正ロジック。**

また `python/bind_lc.cpp:1842` に `_evaluate_preplanned_xy` が存在する。
幾何入力の校正経路をゼロから別に作る前にこれを使う。ただし現状の引数はx/y配列と
parameter dictであり、時刻別 `s(t)` を含む完全な幾何batch契約には拡張が必要。

具体的な未対応点：

- 上位JAX planned wrapperはparallax／非static lens orbitを拒否する。
  幾何のみの下位接続にすれば視差・xallarapをengineへ移す必要はない。
- Cartesian grouped FFIとhexadecapole grouped FFIは `cpp_backend.py` 以下でseparation等を
  scalarに制限する。時刻別separationを固定routeへそのまま渡すarray ABIはまだない。一方、
  trajectory dispatcher側にはseparation配列を受ける実装があり、今回のdynamic finite-source
  経路ではこれを再利用した。
- `planned.py` のpolar groupはscalar関数を `jax.vmap` している。
  「group化済み」という説明だけでnative 1回と判断せず、loweringと呼出回数を測る。
- `bind_jax_ir.cpp:cached_cartesian_seed_support()` は幾何等の完全一致keyによる
  共有cache（最大2,048件、shared mutexと線形探索）。これは近接した別幾何の
  seed予測ではない。全proposalでのhit率と探索／lockコストは別に測定する。
- `compare_warmup_geometry()` はhost側のdrift警告。traced値では幾何がconcreteでない
  として警告判定を返せず、範囲外でも元計画を保持する。これをJIT中の全入力保証と
  説明してはいけない。
- 校正側の予算は `max(atol, rtol*scale)` を使う箇所がある。M1の加算型予算と
  同じ数値設定を渡しても同じ判定にはならない。予算の定義をpolicyとして明示し、
  接続時に誤差の単位・座標変換後のJacobian予算も照合する。

### 2.2 現行LCBININT adapterとの重要な違い

MOASARCの `engines.py:323` は `binary_algebraic_boundary_batch_*` を呼ぶ。
統合LCBININTの `finite_source_magnifier.cpp:6161` はcritical-event設定で直ちに
専用Jacobian driverへ入る。旧routerのpoint/hex近似やCartesian/Polar選択、
caustic/seed準備はこの経路にない。

したがって `warmup()` を足すだけでは現行critical-event計算が速くなるわけではない。
**inverse-ray planned経路の追加と、critical-event内部の高速化は別の作業。**
前者は数値method／離散化の追加でもある。engine名は同じでも計算policyを識別して
記録し、既存結果の数値targetを無断で置き換えない。

### 2.3 VBM：既に残っているもの／残っていないもの

forkの `VBMicrolensingLibrary.cpp:5675` の `BinaryLightCurve()` は三角関数や
物理量変換を外に出し、epoch loopで `BinaryMag2` を呼ぶ。調べたこの関数には
LCBININT型の時刻別解像度の事前校正はない。幾何の定数計算は今のMOASARC/JITでも
外に出せるため、「高水準LightCurveを呼ばないから全最適化を失う」とは言えない。

autodiff-vbmの `native/vbm_ffi.cpp:974` は1回のbatch内でVBMインスタンスを共有。
`BinaryMag0` には `(s,q)` を照合する関数static係数cacheがある（fork:716）。
一方、contour imagesは時刻ごとに生成・破棄され、前時刻の画像輪郭の継続利用を
接続済みとは言えない。明示forwardもJacobian共通driverを使う箇所があり、値のみ
利用での節約は別途調査する。

標準finite ADは `BinaryMag` のsupportから値とJacobianを整合させる構成。
`BinaryMag2` の自動近似を採用するなら、そのmethodに対応する値／微分を一緒に
導入する。値だけ速い経路へ変えない。

さらにnative wrapperにはglobal mutex、forkには関数staticの可変scratchが残る。
単に `thread_local VBMicrolensing` にしてlockを外す案は不可。まず共有状態と
実際の時間内訳を調べる。永続オブジェクト化の速度効果は現時点では未測定。

## 3. 設計方針：共通化するのは呼び出し方、最適化の中身ではない

MOASARCが所有するもの：物理モデル、幾何とその微分、観測配列、準備の起動／寿命、
engine・数値policyの選択、予測と尤度の同一計画への接続、利用者向け診断。

engineが所有するもの：method選択、解像度校正、root/support/seed、moment計算、
native scratch、group実行、engine固有の再利用と失効判断。

内部の概念的な流れ（新しい公開API名を確定するものではない）：

```text
compile時の初期物理値 → MOASARC幾何 G0
G0 + 固定LD/mask/数値設定 → engine側の準備 → 不変な実行計画
反復時の物理値 → MOASARC幾何 G → 計画付きnative評価 → 値・幾何微分・状態
```

通常利用は引き続き `engine="vbm" / "lcbinint"` と既存の `Numerics`。
ユーザーにnative model、seed、cache handleの管理を要求しない。
準備は既存 `compile(initial_values=...)` の初期値確定後に内部で呼ぶことを基本とし、
単発predictへ高価な校正を勝手に課さない。繰り返しpredict向けの明示準備操作は、
同じ内部処理の薄い入口として必要なら追加する。メタデータ参照では校正しない。

engineによって準備がno-op、低コストworkspace準備、route校正のどれでもよい。
共通 `EvaluationPlan` に各engineの全チューニング項目を詰め込まず、backend固有の
不変plan payloadをadapterに保持する。新しいpolicyはまず明示選択で追加し、接続・
実測後に通常autoで採用する条件を決める。永久に手動設定を要求する方針ではない。

### 3.1 初回実装の契約（P1/P2の実装済み範囲）

MOASARCには`PreparationReport`と`curve.prepare(values, times=...)`を追加した。
`BayesModel.prepare()`または`BayesModel.compile(initial_values=...)`から同じcurveへ
一度だけ到達し、predictionとlikelihoodが同じprepared callableを共有する。
reportには`status`、`plan_id`、時刻別`methods`／`resolutions`、group数、初期値との
最大値差・最大gradient差が含まれる。`plan_id`はbackend、設定、route、geometry
snapshotから決まり、同じsnapshotの再呼出しは校正せず`reused=true`になる。

LCBININTの初回校正は、MOASARCが計算した`(x,y,rho,q,s)`だけを受け取る
`lcbinint_jax.planned.make_result_function()`を使う。point-sourceの明示mask、または
native routing diagnosticsのpoint-safe行をhexadecapole、それ以外をCartesian（明示
指定時はpolar）へ固定group化する。候補値だけでなく、JAX JVPでgeometry 5列を
algebraic baselineと比較し、予算を満たさなければ計画を捨てる。したがってprepared
routeの不一致がNaNへ変換されることはなく、既存algebraic評価へ戻る。

point-source groupは、LCBININTをJAX拡張込みでビルドした場合は
`binary_point_source_batch_ffi`を使う。forwardでは既存の
`PointSourceMagnifier.binary_mag0_cached`をepoch順のworker-local warm-startとして
再利用し、拡張がない開発環境では従来のJAX root実装へフォールバックする。MOASARCの
prepared adapterはsupportがbatch全体で有効なときだけplanned値を返す
`lax.cond`を使い、algebraic fallbackを毎回同時計算しない。supportが一行でも無効なら
その評価全体を既存algebraic routeへ戻すため、失敗をNaNへ変換しない。

constant `s`ではscalar lens separationのplanned FFIを使う。`s(t)`が変化する場合、
finite-source行はarray separation対応のnative trajectory FFI（hexadecapole／Cartesian／
polarを内部で選択）へ一括し、point-only行はarray-native point計画へ分ける。いずれも同じ値／幾何5列
JVP gateとsupport時のalgebraic fallbackを通る。残りは
trajectory dispatcherを使わずpoint／hex／Cartesian／polarを直接固定group化する経路である。

## 4. 実装順と完了条件

### P1：準備の受け皿と比較用の計測を先に作る

MOASARCの準備済みadapterにengine固有planの寿命を持たせる。
`predict` と `compile` が別々に校正しない。非対応engineは明示的にno-opと報告。
計画が変われば新しいJIT executable、同じ計画なら再利用する。
native workspaceはworker別／容量制限付き。JITに保持されるplanとnative資源の
寿命を一致させ、生pointerの寿命やglobalな「最後のモデル」に依存させない。

完了条件：準備の呼出回数、plan id、native/group呼出回数をテストで追えること。
geometryを再計算するengine側modelを新設しないこと。

**実装状況：完了（初回版）。** `PreparationReport`、同一curveへの寿命保持、
再呼出し時のplan再利用、VBMの`jit_only`明示、driftのopt-in警告を実装した。
native/group呼出回数の大規模行列測定はP5へ残す。

### P2：LCBININT既存warmupを幾何入力へ分離する（最優先）

元repoの校正・planned経路を依存関係ごとに棚卸しして統合checkoutへ取り込む。
元repoはdirtyなので丸ごとmerge／ファイル上書きをしない。
校正に必要な入力をG0へ置き換え、既存の `_evaluate_preplanned_xy` と
`planned.make_result_function` を起点にする。共有する校正ロジックはLCBININTに置く。

まず一定sの幾何batchでroute／解像度校正→反復評価→幾何Jacobianを通す。
MOASARC側の視差／xallarapも同じG入力なので、この段階で接続できることを確認する。
次に全routeの `s[N]` 対応を追加し、円／Kepler lens orbitまで通す。
scalar-s fast pathは残し、sが違うたびに1時刻ずつPython呼出しする実装にはしない。
polarについても実際のnative batchが必要か呼出回数で判断する。

完了条件：新しい幾何を渡したとき値と微分が現在の入力へ追従すること。
校正済みroute分布、解像度、group数、support状態を取得できること。
現行algebraic policyは独立に保持し、比較のために呼び直せること。

**実装状況：初回範囲を完了。** static binary、constant `s` のplanned routeを値／5列JVP
gate付きで接続し、point-sourceのnative grouped FFIとJAX fallbackを追加した。今回、
orbital/parallaxで変化する`s(t)`も、finite-sourceはtrajectory dispatcher、point-onlyは
array-native point計画として準備可能にした。P2の残作業は、固定route finite-source各kernel
のarray separation ABIと、そこでのroute別P5測定である。

### P3：反復中の再利用とdriftをJIT側までつなぐ

不変planと可変workspaceを分離する。method／解像度の選択をADしない一方、
物理量に依存する幾何と返す値／Jacobianの関係は切らない。
host NumPyのdriftチェックをhot loopへ持ち込まず、geometry上の軽量な判定と
native support結果をJITから返せるようにする。

保持項目と失効の最低契約：

| 状態 | 再利用／失効の扱い |
| --- | --- |
| 観測準備 | 時刻・sky/site・参照時刻の変更で再準備 |
| route/resolution plan | engine build、policy、LD/mask、誤差設定、epoch配置を識別。近傍Gは再利用可能 |
| lens係数／caustic | engine内のs/q keyを使用。軌道時は一定sと別の寿命を認める |
| seed/support | exact keyなら再利用。近接seedは開始点に限り、現在のsupport検査を省略しない。point JVPも同一batchの隣接epoch根をwarm-startし、失敗時は冷solve |
| 値／Jacobian | 全数値入力の完全一致のみ。現行exact cacheを継続可能 |
| scratch | worker-local、容量上限、解放／リセット、並行modelの分離 |

production HMCの途中で履歴依存の再校正を自動実行しない。
同じ入力と不変planなら、呼出順序・cache内容によらず同じ数値targetを返す。
driftはまず状態として返し、警告はopt-in。有限な未保証値は既存方針どおり保持し、
support欠落など実際の失敗とは区別する。補助seedの有無で答えが変わるなら修正する。
再校正は明示操作または次のcompile境界で行い、新しいplan idを記録する。
現在入力だけで決まるfallbackを追加する場合も、policyと値／微分の整合を明示する。

### P4：VBM固有の改善は計測に基づき独立に実施

まず既存のbatch loop、同じs/qの係数再利用、contourの生成／破棄、forwardでの
Jacobian共通処理、mutex待ちを分けて測る。
改善候補はscratch再利用、既存supportを壊さない初期推定、値のみ経路の不要処理削減。
LCBININTと同じroute校正APIを無理に実装する必要はない。
global staticを監査せず並列化したり、履歴依存の輪郭を無検査で再利用したりしない。
完了条件は現在の値／Jacobian契約を維持した実測改善、または効果なしという記録。

### P5：通常利用での効果を確認して公開フローを仕上げる

三時刻の同一入力ベンチだけでは判断しない。静的・視差・軌道、uniform／LD、
通常部／少数のcaustic近傍、複数datasetを含む小さい固定matrixを使う。
最初に予算を決め、長いHMCや大規模精度走査へ広げない。

測定は、(a)未準備、(b)準備＋JIT、(c)同一入力、(d)入力変更、(e)planのdrift、
(f)複数model／workerを分離。性能判断の中心は(d)。全ケースを完全一致cache offでも
測り、route計画の効果とcache hitを切り分ける。準備費用の回収に必要な評価回数も示す。
CPU・精度・誤差設定・入力・同期／転送境界を揃え、method／離散化の違いも記録する。

値だけでなくG全5列の微分、MOASARCへのchain rule、異なる差分幅、mask、s(t)、
実際の失敗・drift、cold/warmと呼出順序を確認する。
受入は「engine選択が簡単なまま、変更入力の反復が速く、計画と失敗理由を追える」。
速度倍率の目標をソース読解だけで先に約束しない。

### 初回P5 smoke（観測値、受入判定ではない）

2026-09-09、rogue1上の同一CPU、JAX x64、`OMP_NUM_THREADS=1`、JIT完了後に、
static point-sourceで`t0`を少しずつ変えたforwardを測った。native point FFIと
LCBININTの連続warm-startを有効にしたprepared／既存algebraic batchの中央値は、
64 epochで`0.138 / 0.169 ms`、256 epochで`0.229 / 0.868 ms`、1024 epochで
`0.821 / 2.476 ms`（prepared / batch）だった。thread-local warm-startにより、
小規模でもこの測定ではpreparedが僅かに速く、
大きいgroupではforwardの改善が見えた。JVP中央値は同じ順で
`0.325 / 0.257`、`0.741 / 0.839`、`2.987 / 2.212 ms`となり、微分経路は一貫した
改善ではない。準備費用は64 epoch例で約`1.33 s`だった。この結果はstatic pointの限定的な
観測であり、LD、caustic近傍、視差／軌道、cache無効化、複数workerを含むP5 matrixを
完了するまで通常`auto`へ昇格しない。

追加の小規模P5行列（2026-09-09、同じrogue1 CPU、x64、`OMP_NUM_THREADS=1`、64 epoch、
JIT後の`t0`変更反復）では、static pointの準備済みforward中央値は`0.105 ms`、既存
batchは`0.173 ms`だった。準備費用は`1.25 s`。一方、static finite／linear LD／orbital
finiteは候補値はおおむね予算内でもgeometry gradient gate（最大差`0.55`--`0.82`）を
満たさず、いずれも`rejected`となり、実行は既存algebraic routeへ戻った。この結果は
「有限光源も常にpreparedで高速化できる」という主張を支持しない反証であり、route別の
array-native FFIとgradient整合を先に解くまで自動昇格しない根拠として記録する。
同じ条件でcircular orbital motion＋point-only（64 epoch）を追加測定すると、dynamic
pointのprepared中央値は`0.132 ms`、既存batchは`0.157 ms`（初回`0.070 / 0.137 s`）で、
array-native point FFIが機能した。これはpoint-onlyの観測であり、finite-source trajectory
のroute採用を保証しない。

## 5. 調査時の実体と根拠

host: rogue1。以下はローカルcheckout。元LCBININTの未コミット変更は保護した。

| 対象 | checkout / commit |
| --- | --- |
| MOASARC現行 | `/rogue1_8/nunota/moasarc-ecosystem/integration/moasarc` / working tree（prepared dynamic route changes） |
| LCBININT統合 | `/rogue1_8/nunota/moasarc-ecosystem/integration/lcbinint` / `674fcea`（clean） |
| LCBININT warmup実装の参照元 | `/rogue1_8/nunota/lcbinint` / `08c9e39`（dirty） |
| autodiff-vbm | `/rogue1_8/nunota/moasarc-ecosystem/integration/autodiff-vbm` / `ebb6f90`（clean） |
| VBM fork | `/rogue1_8/nunota/moasarc-ecosystem/forks/VBMicrolensing` / `49d8ac9`（clean） |

参照元の `warmup.py` / `planned.py` はgit status上で未変更。
`__init__.py` のdirty差分は別のCartesian trace公開関数の追加であり、調べたwarmup部
ではない。ただしnative magnifier等には進行中の変更があるため、そのcheckout全体を
既知の動作済みbuildとは扱わない。今回元repoのwarmup回帰テストは読んだが実行していない。

参照ファイルのSHA-256：

- `python/lcbinint/warmup.py`: `36ae36d5c04864626240101e192103314389c5fa853980978f240cf667c42327`
- `python/lcbinint_jax/planned.py`: `f406ce6eea6b92a69cece561e18f1cd397ac9587462f196369a02304f9131237`

回帰仕様の参照：元repo `tests/regression/test_light_curve_warmup.py`。
現行接続の検証と測定：[前回の結果](../../artifacts/geometry-bridge-20260908/README.md)。
既存の責務契約：[geometry bridge](geometry-bridge.md)。

次の着手点はP2の残り（dynamic finite-sourceのhexadecapole／Cartesian／polarを直接
array-native固定route化）、P3のdrift／support状態のJIT返却である。point JVPのbatch内warm-startは
実装済みで、トポロジー失敗時のcold retryも入った。初回planned routeは明示policyのまま
維持し、まずLD・caustic近傍・視差／軌道・複数workerを含むP5 matrixで変更入力・準備費用・
route group数を測る。その実測と失敗理由を確認してから`auto`へ広げる条件を決める。
