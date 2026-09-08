# API・接続整備の作業計画

2026-09-08、ユーザーの再指示により優先順位を修正。

## 次の接続作業：engine固有の準備最適化

ユーザーの追加指示に基づくソース調査と実装順は
[engine-preparation-plan.md](engine-preparation-plan.md) にまとめた。
現行geometry bridgeとexact cacheに加え、明示的な`execution="prepared"`で
LCBININTの固定route／解像度planned実行を接続した。幾何の所有をMOASARCへ保ったまま
engine固有計画をcurve寿命へ保持する。point-source groupには、ビルド済みの場合は
LCBININTのnative batched FFIと既存warm-start cacheを使い、未ビルド時はJAX fallbackを
使う。dynamic `s(t)` のfinite-source batchもnative trajectory dispatcherへ接続したが、
通常`auto`への昇格と固定routeのarray FFI化は次段階で、詳細は計画書の実装状況を参照する。

## 2026-09-08 API境界の追加確定

`BayesModel` は `microlensing=MicrolensModel(...)` を必須キーワードとする。
暗黙の静的 `MicrolensModel` を生成しないことで、ベイズモデルがどの
レンズ・ソース・高次効果設定を使うかを常に呼び出し側から追跡できるように
する。`MicrolensModel` の `parallax`、`terrestrial`、`orbital_motion`、
`xallarap`、`t_ref` は設定オブジェクトにまとめ、README と
`examples/api_pipeline.py` で宣言例を示す。

追加実装で、binary-lens/single-sourceの視差・地上／宇宙観測点補正・
円／Kepler軌道・4種類のxallarapを両engineのbatch経路へ接続した。
軌道・幾何・その微分はMOASARCが所有し、nativeは幾何から増光率と
幾何Jacobianだけを返す。天体暦は準備時、native workspaceはengine内部で
保持する。仕様・係数・制約は [geometry bridge](geometry-bridge.md) に集約。
legacy実行と他のlens/source構成は、未対応設定を明示的に拒否する。

## 実装済み — APIパイプライン

以下の1〜4を既存API上で実装した。通常のfinite/point設定は両engineとも
明示的batch経路に接続する。`Numerics.execution` は `auto`（既定）、
`batch`、`prepared`（別名`warmup`）、`legacy`。旧方式の設定を明示したautoは互換経路を選び、競合や
非対応設定は例外にする。旧wrapperとの数値targetの違いはREADMEに明記した。

モデルは準備したadapterを予測と尤度で共有し、同一設定のバンド間では
batch adapterとJITキャッシュも共有する。状態を持つ旧adapterは共有しない。
設定解決・git/バイナリ識別は準備時、計算はJAX/native経路へ分離した。
これはホスト側の接続最適化であり、多band moment共有や積分器自体の変更ではない。

- データセット別 `Numerics` を受け付け、LDはデータから自動設定。
- 準備後の設定の差し替えによる予測・尤度の不一致を拒否。
- `engine_diagnostics()` は設定情報のみで光度曲線を評価しない。
- `predict(values, diagnostics=True)` は一度のforward計算から値と状態を返す。
  微分には通常のpredict経路を使う。警告は引き続きopt-in。
- 高度な `compile_m1_curve(...).metadata()` も計算せず設定を返す。
- 通常インストールにgit/readelfを必須とせず、取得不能な識別情報はunavailableと明記。
- READMEの古い暗黙flux/noise priorの説明を実装に合わせて修正。

`examples/api_pipeline.py` は2バンドをMOASARCだけで接続し、予測・診断と
有限なposterior値/勾配を確認する。自動でHMCを開始しない。
`tests/test_api_pipeline.py` で設定解決の再利用、native forward/JVP各1回、
診断による二重計算の不在、設定競合、同一adapterの共有、利用例を検査する。
`tests/test_engine_preparation.py` ではprepared planのID／再利用、値・JVP gate、
軌道` s(t) `のtrajectory/point route、VBMのjit-only、drift警告のopt-inを検査する。
速度倍率や全領域の性能を主張するベンチマークではない。

残る拡張は、他のlens/source構成、Student-t/GP尤度、critical-eventの
近接入力間の継続計算、多band moment共有など。今回のexact-result cacheと
同一視せず、未実装を成功扱いしない。

## 立ち位置と今回の完了条件

計算基盤の接続確認は完了。全7物理パラメータを同時に動かしたHMCは
2×(64 warmup + 64 samples)、本番発散0/128。全10,955リープフロッグの
値・勾配は有限、保存した本番ステップ数と発散フラグも照合済み。
保持サンプルの1,152 epochは全てnative status 0。
これは接続の動作確認であり、事後分布の十分な収束や全領域の精度保証ではない。
その追加検証は、今のAPI整備を始める条件にしない。

## 1. まず利用者の標準フローを確定する

既存の `LightCurveData` / `Event` → `MicrolensModel` → `BayesModel` →
`predict` / `compile` / `nuts` → 結果取得を起点に、現在の実装とREADMEを照合する。
利用者が直接扱う型と、adapter・native側の内部型を区別する。
特に公開exportされている `EvaluationPlan`、`compile_m1_curve`、`NativeM1Batch`
の位置付けを明確にする。通常利用と高度な直接利用を分け、既存APIを無断で削除しない。

成果物：一本の標準利用例、API責務一覧、既存名を維持した変更案。
この設計を先に提示し、数値実験へ脱線しない。

## 2. モデルからengineまでの接続を整理する

- 物理モデル、観測データ、prior、数値設定の所有者を一つずつ決める。
- `Numerics.evaluation_plan` は既存の接続点。`Numerics` と `EvaluationPlan`
  の二重設定・優先順位、datasetごとのLD/mask、compile時の解決を明確にする。
- engine選択と対応能力をcompile前に確認する。座標・質量比交換、配列順序、
  dtype、native ABIやbuild識別はadapterの責任とし、利用者へ手作業を要求しない。
- `predict`、posteriorの値/勾配、`nuts` が同じ設定を使う接続を検査する。
  既存の接続を再利用し、別の高水準APIや並列した設定経路を増やさない。

成果物：設定からadapterまでの一貫した経路と、軽量な回帰テスト。

## 3. 結果・診断・エラーの受け渡しを揃える

- 利用者が普段必要な予測・物理サンプル・実行状態と、詳細なnative診断を分ける。
- 計算できた近似値と保証状態を分離する既存方針を維持する。
  警告は既定で非表示、希望時だけ表示。精度未保証だけでNaN化しない。
- 無効入力、未対応の物理効果、依存パッケージ不足、実際の計算失敗を区別し、
  利用者が修正すべき設定が分かるメッセージにする。
- Galactic prior/providerとphotometryの接続では、所有する引数・戻り値・
  priorの測度を明確にする。新しい科学的priorを既定として発明しない。

成果物：結果と診断の仕様、入力検査、代表的なエラー例。

## 4. 利用例と接続テストで仕上げる

通常の予測、サンプリング、複数dataset、engine切替、警告のopt-inを、
利用者がnative packageを直接importせずに使える小さな例へまとめる。
既存の公開APIとの互換性を確認し、必要な変更だけ実装する。
基本は決定的な単体・接続テスト。実engineの短いsmokeは変更箇所に必要な分だけ。
追加warmupやR-hat/ESSの目標達成を、この工程の完了条件にしない。

完了条件は「利用者がMOASARCのAPIだけでモデルを構成し、予測・推論を呼び、
結果や失敗理由を理解できる」。研究用スクリプトの手動配線を通常利用に要求しない。

## 今は実行しない

長いHMCと収束調整、広範なparameter recovery、精密参照の収束走査、
カウスティック全領域の網羅、積分器アルゴリズム・新サンプラー研究。
ユーザーが追加指示した接続部分の高速化（準備の再利用、幾何JIT、
native workspace/cacheとその小規模実測）は今回の実装範囲に含む。
既に保存した未収束・接触点・旧経路の制約は残すが、API作業の阻害条件にしない。
接続中に明白な不具合が再現した場合のみ、最小の再現例で修正する。

作業は主担当一人。既存dirty checkoutを保護し、pushや元ブランチへのmergeはしない。
