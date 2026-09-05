# 微分可能マイクロレンズ：実装運用・引き継ぎ計画

作成日：2026-09-05。これは技術設計書とは別の、MOASARCで実装を開始・継続するための手順書。
ブランチの接頭辞はユーザー指定の `eco-system/`。既存ブランチは改名しない。
この文書の作成は実装開始を意味しない。以下の開始指示を受けた担当が実行する。

## 1. MOASARCのCodexへ渡す開始指示

MOASARCを開いたCodexで、GPT-5.6 Sol / mediumを選び、次を渡す。

```text
/rogue1_8/nunota/autodiff-vbm/docs/ecosystem-execution-playbook.md を読み、
この運用計画に従って微分可能マイクロレンズの実装を進めてください。
あなたは司令塔です。実装は指定モデルのサブエージェントへ委任して構いません。
Solで判断、Terraで実装、Lunaで限定的な定型作業を行い、Astraは自動起動しないでください。
新規ブランチは eco-system/ を使い、既存の作業ツリー・未コミット変更を保護してください。
まずE00を実行し、その後は依存関係に従ってM1の統合検証まで進めてください。
実装・ローカルコミット・専用統合ブランチへの取り込みは進めて構いません。
リモートへのpush、公開、既存のmainや作業ブランチへのmergeは行わないでください。
各作業後に進捗と再開情報をファイルへ残してください。
モデル指定や委任が使えない場合は、その事実と最小限の代替手順を知らせてください。
研究段階のM2/M3には自動で進まず、M1の結果と次の候補を報告してください。
```

この指示は、ユーザーが実際に渡した時点での開始範囲を定める。
新しいユーザー所有Codexタスクを大量に作らず、原則1つの統括タスク内のサブエージェントを使う。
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
司令塔は初回のみ全体を読み、担当者には関連節・ソース・受入条件だけを渡す。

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

## 3. モデル配分と節約ルール

以下はこのプロジェクト向けの配分判断。モデルの性能保証ではない。

| 役割 | モデルID / 推論 | 担当 |
| --- | --- | --- |
| 司令塔 | `gpt-5.6-sol` / medium | 作業の切り出し、依存関係、契約判断、統合採否。実装ループやログ監視を抱えない |
| 数値設計・重要レビュー | `gpt-5.6-sol` / high | 値/JVP契約、caustic、priorの測度・正規化、HMC検証の判断 |
| 通常実装 | `gpt-5.6-terra` / medium | C++変更、Python API、FFI、回帰テスト、統合コード |
| 難しい実装 | `gpt-5.6-terra` / high | 共有driver、batch ABI、所有権・寿命の実装 |
| 限定的な定型作業 | `gpt-5.6-luna` / lowまたはmedium | 決まったコマンドの実行、結果集計、文書整形。数値方式・許容誤差は決めない |
| 例外的な相談 | `gpt-6-astra` / high | Solでも解けない限定した数学・設計問題。必要性を示し、ユーザーの追加指示でのみ使用 |

2026-09-05確認のAPI標準単価は、100万tokenあたり入力/出力が
Luna $0.20/$1.20、Terra $2/$12、Sol $4/$20、Astra $10/$50。
[公式モデル比較](https://developers.openai.com/api/docs/models/compare)、
[Luna](https://developers.openai.com/api/docs/models/gpt-5.6-luna)。
これはAPIの参考値で、Codex契約の利用枠消費比率・実費を表すものではない。
長い入力・cache等の条件もあるため、この単価だけから総費用を約束しない。
利用可能モデルは開始時の実ツールとUIで確認する。存在しないモデル名を実行済みと報告しない。

節約の運用：

1. 通常は司令塔＋実装担当1人。独立した仕事がある場合だけ実装担当を最大2人にする。
2. 全会話履歴を担当へ複製しない。新しいコンテキストへ作業票と必要なパス・SHAだけ渡す。
3. Lunaへの委任はまとまった定型作業があるときだけ。単発のコマンドごとにエージェントを作らない。
4. 同じ失敗に2回、原因に基づく修正を試して進展がなければ、担当は再現例・差分・失敗ログの抜粋を返す。
   司令塔は分割またはTerra→Solへの限定昇格を判断する。盲目的な再試行・全テスト再実行を続けない。
5. 通常作業のレビューはTerraで1回。数値契約・微分・priorを変更する差分だけSolで1回。
   修正後は指摘箇所と影響テストを再確認し、全レビューを毎回やり直さない。
6. 長いbuild/testは実行ツールに任せ、司令塔は短い結果を見る。ログ全文や巨大CSVを会話へ貼らない。
7. 状態更新は着手・完了・失敗・設計変更時。変化のない進捗を何度もモデルに要約させない。
8. 費用・token使用量が取得できれば記録し、取得できなければ「不明」とする。推測で予算残を出さない。
9. 自動モデル切替が使えなければ、起動コマンドを推測せず手動切替用の短い引継ぎを残す。
   高価なモデルが安価な担当の役を無言で代行し続けない。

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

## 5. 実装順と担当モデル

M1は「整合する明示的batch経路をMOASARCから使い、properなposteriorで小規模HMCを検証できる」まで。
速度目標は過去の倍率の再現を強制せず、同じ精度・成功率で退行がないか測る。

| ID / ブランチ末尾 | 依存 | 対象 | 実装担当 | レビュー | 完了条件 |
| --- | --- | --- | --- | --- | --- |
| E00 `00-bootstrap` | なし | moasarc・4repo環境 | Terra medium | Sol medium（短い確認） | 管理ファイル、worktree、専用環境、baselineの失敗を含む記録、import/build識別 |
| E01 `01-contract` | E00 | moasarc中心・両積分器の仕様 | Sol highで仕様、Terra mediumでfixture | Sol high | 座標・パラメータ順・値/JVP・誤差・失敗・batch契約と再現テストを確定 |
| E02 `02-band-reuse` | E00 | lcbinint | Terra medium | Terra high | 試作patchを実ソースへ適用・調整。値/勾配/状態の同等性、既存テスト、成功例別timing |
| E03 `03-value-grad` | E01 | autodiff-vbm | Terra high | Sol high | 通常値とAD primalの共有driver/解像度契約を実装。causticを含む再現失敗を解消 |
| E04 `04-algebraic-batch` | E01,E02 | lcbinint | Terra high | Sol high（ABI/JVPに限定） | 明示的algebraic native batch、診断、値/JVP検証、scalar反復との呼出し数比較 |
| E05 `05-engine-adapters` | E03,E04 | moasarc | Terra medium | Terra high | EvaluationPlanから両engineへ接続、pack/scatter順序、shape/座標検査、end-to-end timing |
| E06 `06-prior-contract` | E01 | gapmoe・moasarc | Sol highで判断、Terra mediumで実装 | Sol high | Fs等のproper priorを明示。Galactic priorの測度・補間の勾配を検証し、未対応の推定変数を明示 |
| E07 `07-value-only` | E03 | autodiff-vbm | Terra medium | Sol high（契約維持のみ） | 新契約を維持する値専用化。維持不能なら未採用と記録しM1を止めない |
| E08 `08-integration-check` | E05,E06、E07は任意 | moasarc・固定4repo | Terra medium、集計はLuna medium | Sol high（結果判断） | 合成曲線→posterior値/勾配→短いHMC、検証済みlockと残件報告 |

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
| E09 | MOASARCのfixed mask・多band moment共有 | Terra medium、契約レビューSol high |
| E10 | 両積分器のrefinement回数・点数・根探索・時間の計装 | Terra medium、結果集計Luna medium |
| E11 | lcbinintの受理済み節点・境界根共有 | Sol high設計→Terra high実装→Sol highレビュー |
| E12 | VBMの呼出し間の輪郭状態継続API | Sol highで実現性と小試作範囲を決める。必要ならAstraへ限定相談 |
| E13 | Jacobi積分則、境界速度微分、新サンプラー | 独立研究。Solで仮説を絞り、予算と受入条件を決めてから着手 |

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
progress/lockを更新するのは司令塔または指定された統合担当だけ。
実装担当は作業repoへcommitし、結果を返す。共有statusを同時編集しない。

状態は `todo → doing → review → verified-local → integrated`。
`blocked` は理由・必要な入力付き、`deferred` は未採用理由付きとする。
baselineに失敗があれば、それを記録して改善対象を特定する。既存失敗を候補の成功と扱わない。

statusの最小列：ID、状態、担当モデル、worktree、base SHA、結果SHA、依存ID、検証結果リンク、次の操作。
lockには各repoの実パス・コードSHA・dirty有無、Python/JAX/VBM/GSL/compilerの版、
ビルドflags、native成果物のhash、検証コマンド・結果の場所を記録する。
「全repoが同名ブランチだから互換」と判断しない。
MOASARCのlock自身を含むコミットSHAを自己参照させず、検証したコードコミットを記録し、
後続の記録専用コミットを区別する。dirty buildは調査用で、正式なverified lockにしない。

## 7. 担当へ渡す作業票

以下を埋めて委任する。担当が4repo全体を探索し直す必要をなくす。

```text
ID / 目的:
モデル / 推論:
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

サブエージェントへモデルを指定できる環境では、指定モデルと新規コンテキストを使う。
実行中に依存先の最新HEADを勝手に追わず、依存更新は司令塔が作業票に反映する。
レビュー担当には作業票・diff・テスト結果を渡し、実装担当の成功宣言だけで採否を決めない。

## 8. 完了報告と再開

各一区切りでユーザーへ返すのは「完了ID、実装済みと試作の区別、検証結果、未達、次のID」。
残り全体の計画を毎回再説明しない。失敗もログとSHAで引き継ぐ。
taskが途切れたら、次の指示で再開できる状態にする。

```text
MOASARCの docs/ecosystem/execution-playbook.md と status.md を読み、
記録されたworktree・SHA・dirty状態を確認して、最初の未完了作業から再開してください。
既存の成果を作り直さず、指定モデル配分とM1の範囲を守ってください。
```

M1完了時には4repoの検証済み組み合わせ、再現方法、性能と精度の結果、
実イベントへの未対応点をまとめる。次の研究は効果と費用を比較してユーザーへ提案する。
