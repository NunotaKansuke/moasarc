# 微分可能マイクロレンズ：実装運用・引き継ぎ計画

## 現在の優先順位 — 2026-09-08、ユーザー再指示

当面の目的は周辺APIと接続の整備であり、科学計算の最適化・収束研究ではない。
全7物理パラメータのパイプラインは2チェーン・本番128サンプルで発散0件を確認済み。
今回の動作確認はこれで完了とし、R-hat/ESS改善や追加warmupをAPI作業の前提にしない。
残っていた既存経路比較と独立参照の精密化は停止し、途中結果も保存する。

次の順序は、(1)利用者向けAPIの棚卸しと標準フローの確定、
(2)モデル・数値設定・engine adapterの責務整理、(3)結果・診断・例外の受け渡し、
(4)最小利用例と軽量な接続テスト。MOASARCの
`docs/ecosystem/api-integration-plan.md` を次の作業計画とする。
既存の `BayesModel` / `MicrolensModel` / `Engine` / `Numerics` を起点にし、
同じ役割のAPIを新設したり、低レベルnative契約を利用者へ手作業で露出させない。

長いHMC、追加warmup、収束・回復性評価、高密度の精度走査は別フェーズで、
改めて要求されるまで自動実行しない。明らかな接続バグは最小回帰テストで直す。
短い動作確認を科学的正確性の証明とは呼ばないが、科学的未検証を理由にAPI作業を止めない。
この節は下記の古い実装順・数値検証の運用より優先する。単独担当と非公開ローカル作業は継続。

2026-09-08追記：`BayesModel` は必ず `microlensing=MicrolensModel(...)` を
受け取り、暗黙の静的モデルを生成しない。追加指示に基づき、接続部の高速化と
高次効果のbatch実装まで進めた。MOASARCが軌道・幾何・微分を所有し、engineは
幾何から増光率／Jacobianを計算する。固定観測量の準備、JIT、native側の
workspaceとexact cacheを再利用する。詳細は `geometry-bridge.md`。
未対応のlens/source構成・legacy高次効果は明示的に拒否する。小規模な接続・
微分・速度検証を行うが、長い科学検証へ自動的に拡大しない。

作成日：2026-09-05。これは技術設計書とは別の、MOASARCで実装を開始・継続するための手順書。
ブランチの接頭辞はユーザー指定の `eco-system/`。既存ブランチは改名しない。
2026-09-07改訂：ユーザーの明示指示により、以後は主担当1名が設計・実装・検証・統合を最後まで行う。サブエージェント・外部エージェントへの委任は使用しない。

2026-09-08改訂（ユーザー指示）：数値の近似結果と精度の保証状態を分離する。M1の通常モードは `strict=False` とし、計算できた値・勾配は誤差超過だけを理由にNaNへ置換しない。誤差推定とステータスは必ず保持し、`warn_on_uncertified=True` で警告表示を有効にできる（既定は非表示）。`strict=True` は明示的な保証検査用。無効入力・根や構造の評価失敗・非有限な計算結果は近似成功に偽装しない。未認証結果を返すことと科学的受入は別であり、既存の精度基準は変更しない。

## 1. MOASARCのCodexへ渡す開始指示

MOASARCの現在の主担当に、次を渡す。

```text
/rogue1_8/nunota/autodiff-vbm/docs/ecosystem-execution-playbook.md を読み、
この運用計画に従って微分可能マイクロレンズの実装を進めてください。
あなた一人で設計・実装・検証・ローカル統合をM1完了まで進めてください。
サブエージェント、外部実装・レビューエージェント、別モデルへの委任は使用しないでください。
新規ブランチは eco-system/ を使い、既存の作業ツリー・未コミット変更を保護してください。
初回はE00から、再開時は確認済みの最初の未完了項目からM1の統合検証まで進めてください。
実装・ローカルコミット・専用統合ブランチへの取り込みは進めて構いません。
リモートへのpush、公開、既存のmainや作業ブランチへのmergeは行わないでください。
各作業後に進捗と再開情報をファイルへ残してください。
実装後は別実装の参照計算・有限差分・不変量・回帰テストで検証し、自己点検を独立エージェントレビューと呼ばないでください。
研究段階のM2/M3には自動で進まず、M1の結果と次の候補を報告してください。
```

この指示は、ユーザーが実際に渡した時点での開始範囲を定める。
現在のタスク内の主担当1名で作業する。新しいタスク作成・サブエージェント起動による委任はしない。
実装環境のアクセス権限は別途尊重する。必要なworktree作成・ビルドの権限はツールで要求する。

## 2. 読むものと、守る責務

技術上の根拠は、元repoの次のファイル。開始時に存在と改訂状態を確認する。

- `/rogue1_8/nunota/autodiff-vbm/docs/ecosystem-review-20260905.md`
- `/rogue1_8/nunota/autodiff-vbm/docs/integrator-study-20260905.md`
- `/rogue1_8/nunota/autodiff-vbm/experiments/integrator_study_20260905/results/`
- `/rogue1_8/nunota/autodiff-vbm/experiments/ecosystem_review_20260905/`

過去の実験保存コミットは `9fcdf1e`、本家VBMとの区別の追記は `eebe415`。
これらは実験・文書でありproduction高速化が適用済みという意味ではない。
レビュー本体には別作業の未コミット追記があった。HEADの内容だけを参照して、その追記を落とさない。
主担当は初回のみ全体を読み、再開時は関連節・ソース・受入条件・現在の成果物を確認する。

責務は以下で固定する。

| repo | 所有すること |
| --- | --- |
| moasarc | 数値target、積分器選択、mask、精度・fallback・再利用方針、batch編成、posterior、統合テスト |
| autodiff-vbm | 指定されたcontour計算・微分・診断、native batch、内部状態と演算の最適化 |
| lcbinint | 指定されたalgebraic等の積分・微分・診断、native batch、内部support共有 |
| gapmoe | Galactic priorとその微分・補間・正規化に関する実装と検証 |

局所適応細分化はnative内で実行する。方針をMOASARCが所有することを理由に、
各epochや各積分節点でPythonへ往復しない。scalar FFIのsequential vmapだけをbatch完成としない。

本家VBMicrolensingは1回のBinaryMag内部では既に局所適応細分化する。
追加候補はautodiff-vbmの外側の勾配refinementによる別呼出し間の状態継続であり、未実装。
本家NewImagesには前回根を保持するstatic配列もあるため、「root seed再利用が全くない」と仮定しない。

## 3. 単独実装・検証の運用

1. 主担当1名が設計、実装、差分点検、実行、結果判断、記録、ローカル統合を所有する。
2. サブエージェントや外部実装・レビューエージェントには委任しない。自動モデル切替もしない。
3. 数値方式の変更は根拠と受入条件を先に記録し、実装とは別の検証経路で確かめる。
   別実装の参照値、複数差分幅での有限差分、解析解、厳密演算、不変量、失敗回帰を使う。
4. 自己点検と独立した数値検証を区別する。今後の自己点検を独立エージェントレビューと記録しない。
   過去に実施済みの独立レビューの記録は歴史的証拠として保存する。
5. 同原因への2回の修正で進展しなければ再現例と原因を再整理し、方式を再設計する。
   閾値を緩める、失敗例を除外する、未認証結果を成功扱いすることで完了させない。
6. CPU/RAMと再開可能な成果物を管理し、長い実行はツールへ任せる。
7. 安全に実行できる次の作業がある間は、単なる中間チェックポイントで止めずM1まで続ける。
   新たな権限やユーザーの科学的選択が本当に必要な場合だけ、その理由を明示する。
8. 利用量・費用が取得できなければ不明とし、推測で枠の残量を説明しない。

## 4. repo・ブランチ・worktreeの管理

E00で4repoの実パス、HEAD、branch、dirty状態、既存worktree、ビルド環境を読み取り確認する。
元checkoutはそのまま残し、ユーザーの未コミット変更を勝手にstage/stash/resetしない。
ベースは実際のSHAで固定する。過去レビューのSHAを無条件に現在の基点にしない。
lcbinintだけは `algorithm/algebraic-boundary` の内容を基点にするという指定を守る。
他repoの基点は現在の作業系列を確認して記録する。曖昧なdirty変更は差分を保存・参照し、
その変更がなければ実装不能な場合のみ取り込み方を確認する。

開始時にローカルの持続する作業親ディレクトリを決める。例：

```text
<work-root>/
  integration/{moasarc,autodiff-vbm,lcbinint,gapmoe}/
  tasks/E02/lcbinint/
  tasks/E03/autodiff-vbm/
  envs/integration/
  artifacts/
```

これは配置例。元repoを移動しない。書込権限が必要なら承認ツールを使う。
各integration checkoutは各repoの `eco-system/integration`。
作業ブランチは下表の名前とし、開始時点のintegrationの確定SHAから別worktreeを作る。
同一worktreeを複数の書き手に渡さない。依存先repoは指定SHAの読取専用参照にする。
枝が既にあれば履歴・所有者を確認して再開し、上書きしない。

ローカル統合は、レビュー済み作業ブランチを該当repoの専用integrationへ取り込む。
競合は統合担当が解決し、影響テストを再実行する。複数repoのGit操作は原子的ではないので、
組み合わせのテストが通るまで「統合済み」とせず、前の検証済みlockも履歴に残す。
既存main・元の作業ブランチには取り込まない。リモート操作は開始指示の範囲に従う。

環境は専用にし、既存の共有Python環境へのeditable installを上書きしない。
統合環境にインストールするのはintegration側の4repo。
作業用native buildと統合用native buildを混ぜず、import先・共有ライブラリの実パスを毎回検証する。

## 5. 実装順と単独担当

M1は「整合する明示的batch経路をMOASARCから使い、properなposteriorで小規模HMCを検証できる」まで。
速度目標は過去の倍率の再現を強制せず、同じ精度・成功率で退行がないか測る。

| ID / ブランチ末尾 | 依存 | 対象 | 実装担当 | レビュー | 完了条件 |
| --- | --- | --- | --- | --- | --- |
| E00 `00-bootstrap` | なし | moasarc・4repo環境 | 主担当 | 自己点検＋独立数値検証 | 管理ファイル、worktree、専用環境、baselineの失敗を含む記録、import/build識別 |
| E01 `01-contract` | E00 | moasarc中心・両積分器の仕様 | 主担当 | 自己点検＋独立数値検証 | 座標・パラメータ順・値/JVP・誤差・失敗・batch契約と再現テストを確定 |
| E02 `02-band-reuse` | E00 | lcbinint | 主担当 | 自己点検＋独立数値検証 | 試作patchを実ソースへ適用・調整。値/勾配/状態の同等性、既存テスト、成功例別timing |
| E03 `03-value-grad` | E01 | autodiff-vbm | 主担当 | 自己点検＋独立数値検証 | 通常値とAD primalの共有driver/解像度契約を実装。causticを含む再現失敗を解消 |
| E04 `04-algebraic-batch` | E01,E02 | lcbinint | 主担当 | 自己点検＋独立数値検証 | 明示的algebraic native batch、診断、値/JVP検証、scalar反復との呼出し数比較 |
| E05 `05-engine-adapters` | E03,E04 | moasarc | 主担当 | 自己点検＋独立数値検証 | EvaluationPlanから両engineへ接続、pack/scatter順序、shape/座標検査、end-to-end timing |
| E06 `06-prior-contract` | E01 | gapmoe・moasarc | 主担当 | 自己点検＋独立数値検証 | Fs等のproper priorを明示。Galactic priorの測度・補間の勾配を検証し、未対応の推定変数を明示 |
| E07 `07-value-only` | E03 | autodiff-vbm | 主担当 | 自己点検＋独立数値検証 | 新契約を維持する値専用化。維持不能なら未採用と記録しM1を止めない |
| E08 `08-integration-check` | E05,E06、E07は任意 | moasarc・固定4repo | 主担当 | 自己点検＋独立数値検証 | 合成曲線→posterior値/勾配→短いHMC、検証済みlockと残件報告 |

すべてのブランチ名は `eco-system/` ＋上表の末尾。同じIDで複数repoを変える場合は同名にする。
実行順の既定はE00→E01→E02→E03→E04→E05→E06→E07→E08。
E02はE01と、E06はengine作業と独立して進められるが、初回は並行化を必須にしない。

E01で先に決める項目：

- source座標・q交換・パラメータ順・単位、値/Jacobianのshape、対応する物理効果。
- 同じ入力とplanの通常値・JVP primalが同じ数値targetになる条件と許容差。
  各経路で同じ面積再構成式を使うだけでは、異なるrefinementの不一致を解消できない。
- value errorとgradient errorを区別する。finiteな勾配を認証成功と同一視しない。
- LD係数を固定するM1では固定を明示し、未対応の係数tangentを黙ってゼロにしない。
- 適応分割やcaustic近傍での差分検査は複数tol・差分幅で行い、形式的なbit一致だけで正しさを判定しない。

E06で科学的なpriorの選択にユーザー情報が必要なら、適当なpriorをproduction既定として発明しない。
合成検証用には明示したproper priorを使い、実イベント用の選択は未決事項として分離する。
滑らかな補間へ変更する場合は正値性・正規化・元分布との誤差も検査する。

E08の短いHMCは動作確認であり事後分布の正確性の証明ではない。
参照精度とのlog density/gradient差、divergence、利用可能ならESS/secとその不確実性を記録する。
scalar反復、新batch、既存光度曲線APIを同じ物理モデル・精度で比較し、異なる近似経路は分ける。
compile時間と同期済みwarm時間を分ける。失敗・未認証例を除外した場合は個数も示す。

M1の後の候補（自動実行しない）：

| ID | 内容 | 担当案 |
| --- | --- | --- |
| E09 | MOASARCのfixed mask・多band moment共有 | 主担当（追加指示後のみ） |
| E10 | 両積分器のrefinement回数・点数・根探索・時間の計装 | 主担当（追加指示後のみ） |
| E11 | lcbinintの受理済み節点・境界根共有 | 主担当（追加指示後のみ） |
| E12 | VBMの呼出し間の輪郭状態継続API | 主担当（追加指示後のみ） |
| E13 | Jacobi積分則、境界速度微分、新サンプラー | 主担当（追加指示後のみ） |

## 6. 管理ファイルと単一の更新担当

E00でMOASARCのintegration worktreeに次を作る。既存の同用途ファイルがあれば統合する。

```text
docs/ecosystem/execution-playbook.md   この文書を引き継いだ運用の正本
docs/ecosystem/contract.md             E01の技術契約
docs/ecosystem/status.md               全体進捗・次の一手
docs/ecosystem/tasks/E02.md            作業票と短い結果（IDごと）
ecosystem-lock.json                    検証対象のコードSHA・環境情報
```

正本の移管時に元文書のパス・SHAまたは内容hashを記録する。
元の技術報告書は参照資料として維持し、両方の運用文書を別々に更新しない。
主担当だけがprogress/lockを更新し、作業repoへローカルcommitする。既存の他作業の変更は保護する。

状態は `todo → doing → review → verified-local → integrated`。
`blocked` は理由・必要な入力付き、`deferred` は未採用理由付きとする。
baselineに失敗があれば、それを記録して改善対象を特定する。既存失敗を候補の成功と扱わない。

statusの最小列：ID、状態、担当モデル、worktree、base SHA、結果SHA、依存ID、検証結果リンク、次の操作。
lockには各repoの実パス・コードSHA・dirty有無、Python/JAX/VBM/GSL/compilerの版、
ビルドflags、native成果物のhash、検証コマンド・結果の場所を記録する。
「全repoが同名ブランチだから互換」と判断しない。
MOASARCのlock自身を含むコミットSHAを自己参照させず、検証したコードコミットを記録し、
後続の記録専用コミットを区別する。dirty buildは調査用で、正式なverified lockにしない。

## 7. 主担当の作業記録

以下を記録して単独で継続する。4repo全体を毎回探索し直さない。

```text
ID / 目的:
担当: 主担当1名（委任なし）
書込可能worktree / repo / branch:
base SHA / 依存先SHA・読取パス:
読む資料: この作業の関連節、必要なAGENTS.md、該当ソース
変更範囲 / 今回扱わない項目:
満たす契約 / 受入条件:
実行するテスト・ベンチマーク:
結果保存先:
中断条件: 同原因の修正2回で進展なし、契約変更が必要、依存状態が変化
提出: commit SHA、変更概要、検証結果、未達、次の操作。原則15行以内＋ログのパス
```

依存先の最新HEADを勝手に追わず、依存更新は主担当が記録して検証する。
自己点検では差分と反例を確認し、実行成功だけで科学的採否を決めない。

## 8. 完了報告と再開

各一区切りでユーザーへ返すのは「完了ID、実装済みと試作の区別、検証結果、未達、次のID」。
残り全体の計画を毎回再説明しない。失敗もログとSHAで引き継ぐ。
taskが途切れたら、次の指示で再開できる状態にする。

```text
MOASARCの docs/ecosystem/execution-playbook.md と status.md を読み、
記録されたworktree・SHA・dirty状態を確認して、最初の未完了作業から再開してください。
既存の成果を作り直さず、サブエージェントを使わず一人でM1完了まで進めてください。
```

M1完了時には4repoの検証済み組み合わせ、再現方法、性能と精度の結果、
実イベントへの未対応点をまとめる。次の研究は効果と費用を比較してユーザーへ提案する。
