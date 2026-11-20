# moasarc 引き継ぎ (2026-11-20)

## 1. まずテストを回す

```bash
scripts/test.sh            # quick: slow 以外すべて (約30秒, 現在 62 passed / skip 0)
scripts/test.sh kepler     # kepler / LOM / eccentricity だけ (約6秒)
scripts/test.sh slow       # PB24160 E2E (実データ + 本物の NUTS。数分)
scripts/test.sh all        # quick + slow
scripts/test.sh quick -k name -x   # 追加の pytest 引数はそのまま渡せる
```

- 中身は `JAX_ENABLE_X64=1 PYTHONPATH=python python -m pytest ...` だけ。
  **`JAX_ENABLE_X64=1` は必須** (無いと数値が合わない)。
- `slow` マーク (`pyproject.toml`) は既定で除外。E2E のデータは
  `PB24160_DATA` (既定 `/rogue1_8/nunota/hmc_repro/events/PB24160/data`)。
- 外部依存: `autodiff_vbm` (sibling worktree から解決される)。lcbinint は
  この ブランチのテストでは不要 (入れ方は memory の `lcbinint_env_setup`)。
- 構成: `tests/test_hmc_core.py` (core HMC/prior/parameterization),
  `tests/test_lightcurve.py` (engine・LOM・kepler), `tests/test_pb24160_e2e.py` (slow)。

## 2. ブランチ状況 (重要)

- 作業 worktree が一度アプリ外で削除され、`claude/repository-understanding-c640ed-oom353`
  に作り直された。元ブランチのコミットは一時的に孤立したが、オブジェクトは
  残っていたので `a32fce6` へ fast-forward して**復旧済み**。
  `rescue/kepler-core-work` も同じコミットを指す保険ブランチ (不要なら削除可)。
- **まだ未 push / PR 未更新。** 元ブランチ名の PR があるなら、このブランチに
  付け替えるか push が必要。

## 3. 直近の成果

| commit | 内容 |
|---|---|
| `0f702f1` | `uniform_e` を MB21333 の root-e (`h=thermal(a)`, `e_vec=\|h\|*h`) そのままの 2 段構成に。原点の sqrt 微分 NaN は `where` ガードで回避 |
| `a32fce6` | `e2=0.0` 厳密値の特異点を docstring と `docs/core-design.md` §4.5 に記載 |

- `eccentricity_chart` は `MicrolensModel` のフィールド。既定 `"thermal"`、
  `"uniform_e"` / `"direct"` に切替可 (`physics.py`)。
- **既知の特異点:** kepler モードで物理 `e2` が厳密に `0.0` だと、
  VBM `_orbital.py` の `arccos` で NaN 勾配 (全 chart モード共通、ドライバ由来、
  微小非ゼロなら正常)。`e1,e2` を手動で初期化/fixed する際に `e2=0.0` を避ける。
  修正はせずドキュメントのみ、という方針で合意済み。

## 4. 設計方針 (user 指定、変更不可)

- LOM を使うなら必ず物理的に: **parallax + theta_star + GAPMOE が前提**。
- 中核は `MB21333_lom_gapmoe_source_magnified_sho_HMC_vbm.py` (hmc_repro) 準拠。
  magnification は autodiff_vbm / native VBM (microlux ではない)。
- 設計全体は `docs/core-design.md`。細かい経緯は memory の
  `mb21333_reference_driver.md` / `moasarc_core_phase_status.md`。

## 5. 未解決・次の候補

1. 孤立していたブランチの push / PR の付け替え。
2. `jax.hessian` はフル VBM パイプラインで失敗する
   (`autodiff_vbm_batch_jacobian_f64_v1` が 2 階微分非対応)。NUTS には不要だが
   Laplace 近似等を使うなら要対応。
3. kepler 勾配の回帰テストは未追加 (e2≠0 で有限、`uniform_e` 原点で 0 を保証する
   テスト)。追加するなら `tests/test_lightcurve.py`。
