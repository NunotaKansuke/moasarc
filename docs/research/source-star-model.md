# 光源測光から角半径を求めるモデルの設計と利用例

対象は、増光した光源の色・等級から角半径を推定する部分。単独の測光解析と光度曲線の同時フィットで、同じ光源モデルを利用する。

## 色・等級から角半径と散布を直接求める

```python
from moasarc import StellarModel, theta_star_from_cmd

vi = StellarModel.surface_brightness()
r = theta_star_from_cmd(1.0, 15.0, bands=("V", "I"), relation=vi)  # (V-I)_0, I_0
print(r.median_mas, r.std_mas, r.p16_mas, r.p84_mas)
```

入力は減光補正済みの光源測光。`bands=(A, B)` は色 A−B と基準等級 B を指定する。手法は必須引数 `relation` で選ぶ。この例の V/I 経験式では固有散布を含む。測光誤差も含めるには、色と基準等級の順の共分散行列（mag²）を `cmd_covariance=` で渡す。独立な V, I 等級から作った色なら非対角要素は `-sigma_I**2`。返り値はすべて角半径の mas で、標準偏差は線形の角半径について計算する。

Roman の場合は、下の例で作った F087, F146 の順の2バンド恒星グリッドを使って `theta_star_from_cmd(f087_0 - f146_0, f146_0, bands=("F087", "F146"), relation=relation)` と呼ぶ。等級系は恒星表に合わせる。グリッドのモデル散布と各行の重みを含む混合分布をそのまま要約する。

## 現在の入口

[`StellarModel`](../../python/moasarc/source_star.py) は、減光補正済みの `(V-I, I)` を使う経験式と、データセット別のフラックスをこの組へ変換するコールバックを提供する。式は角直径を予測し、ライブラリが半分にして mas 単位の角半径を返す。
[`model.theta_star(relation)`](../../python/moasarc/theta.py) の従来形式の関係式は、角半径の自然対数の中心と標準偏差を返す。GAPMOE の joint CMD が半径も担当する場合は既存の `provider_owned=True` を使う。

## 共通の入出力

- 入力は光源だけのバンド別フラックス、またはそれと等価な基準等級と独立な色。各バンドの応答・ゼロ点・等級系、減光補正の適用状態を明示する。単独解析では測光の共分散または同時サンプルを受ける。例えば `(F087−F146, F146)` は F146 の誤差を共有する。
- 同時フィットでは各サンプルの `Fs_<dataset>` を受ける。観測ノイズとブレンドとの相関は光度曲線尤度がすでに扱う。ゼロ点や減光の共通不確かさは両手法で同じ仮定を使い、一度だけ伝播する。
- 出力は `x = ln(theta_star / mas)` に関する条件付き密度。固定された真の光源測光に対して x 上で規格化する。この条件なら、角半径を積分した際に光源フラックスやレンズ解に余分な重みが付かない。単独解析ではこの密度を測光の同時分布について平均する。

## 二つの求め方

| | 経験式 | 恒星モデル |
|---|---|---|
| 角半径の情報 | 較正された色–表面輝度関係と基準等級 | 各バンドの恒星表面フラックスと観測フラックスの比 |
| 必要な指定 | 関係式のバンド・等級系、適用する星種・色域、固有散布 | 大気または等時線表、バンド応答、減光、温度・重力・金属量などの重み |
| 誤差の表現 | 既存の対数正規関係をそのまま利用可能 | 観測に合う恒星状態を周辺化。歪みや複数解を保持できる密度を返す |

恒星モデルでは、表面から出るスペクトルフラックスに角半径の二乗（角度は rad）と波長別の減光を掛け、観測バンドで積分する。等時線表を使う場合も、表の絶対等級と半径から単位角面積あたりの明るさへ換算できる。仮定した恒星状態の重みと角サイズの基準事前を明示して条件付き分布を構成する。多色測光の同時尤度そのものと、その測光を与えたときの条件付き半径密度は別の量である。

## 同じ関係式を単独評価と同時フィットに使う

以下の入力配列は利用者が用意する。`absolute_mags` の列順と測光コールバックのバンド順をそろえる。`zp` は各データセットのフラックス単位から恒星表の等級系に変換するゼロ点、`A` は同じバンドの減光（等級）とする。

```python
import jax.numpy as jnp
from moasarc.source_star import StellarModel, log_radius_density

def source_mags(fs):
    return jnp.stack([zp[b] - 2.5 * jnp.log10(fs[b]) - A[b] for b in bands])

relation = StellarModel.isochrone(
    source_mags, bands=bands, absolute_magnitudes=absolute_mags, radius_rsun=radii,
    weights=row_probability_masses, magnitude_covariance=model_cov_mag2,
)
density = log_radius_density(relation, jnp.log(theta_mas), fitted_source_flux)
model.theta_star(relation)
```

単独で減光補正済みの等級を渡す場合は `relation.log_density_at_magnitudes(log_theta_mas, mags)` で評価できる。グリッドの重みは離散確率質量で、非等間隔の表では必要なセル幅を含める。各行の予測等級は角半径で共通にシフトするので、対数角半径に平坦な基準事前とバンド間共通の距離スケールを使い、各行の角半径を解析的に条件付ける。恒星状態ごとの色の一致度と指定重みでその正規成分を混合する。

`model_cov_mag2` は全テンプレートに共通なバンド間のモデル散布の共分散。光度曲線との同時フィットはサンプル中の光源フラックスを使う。単独解析で測光の同時サンプルがある場合は、`marginal_log_radius_density(relation, log_theta_mas, source_flux_draws)` で、対応の取れた等重みドローの条件付き**密度**を平均する。単独のグリッド解析で測光誤差を等級空間のガウス分布とみなして直接尤度を構成する場合は、独立な測光誤差の共分散をモデル共分散に加えることもできる。両方の処理を同時に適用すると同じ測光誤差が二重に入る。

参考にした [jaxstar](https://github.com/kemasuda/jaxstar) は MIST グリッドと JAX を使った恒星推定を提供する。ここでは較正済みの任意のバンド等級表と半径を明示的に受け取り、MOASARC の既存サンプラー内で角半径の条件付き密度を評価する。

## Roman の標準恒星表

`moasarc.source_star.ROMAN_ISOCHRONE_TABLE` は Padova CMD 3.9 の `Roman2024` 表へのパスである。先頭のコメント行が列名で、各行に年齢・金属量・初期質量・現在質量・半径・温度・進化段階（`label`）と WFI 8 バンドの絶対 Vega 等級がある。フラックスが µJy のとき、`m_AB = 2.5 log10(3631e6 / Fs)`、`m_Vega,0 = m_AB − ROMAN_AB_MINUS_VEGA[band] − A_band` として使う。集団の重みは解析ごとに選ぶ。

- 等時線は PARSEC v1.2S と COLIBRI、Av=0、YBCnewVega。`genulens` の既存の成分・年齢・金属量設定で、19 年齢、113 成分別系列、41,050 行を再取得した。半径は `sqrt(L/Lsun) * (5772 K / Teff)^2` で計算した。[Padova の測光系一覧](https://stev.oapd.inaf.it/cmd_3.8/photsys.html)
- AB–Vega オフセットは 2024-03-01 v8 の全18 SCA の平均有効面積と CALSPEC の Vega から光子数重みで積分した。Vega を 0 等、AB の基準を 3631 Jy とする。観測データの絶対較正は各データ製品の較正情報に従う。[有効面積の固定版](https://github.com/RomanSpaceTelescope/roman-technical-information/tree/14a9b0c98b0da723d0f2e4c6277956183c1fdd06/roman_technical_information/data/WideFieldInstrument/Imaging/EffectiveAreas) · [Vega の参照スペクトル](https://ssb.stsci.edu/trds/calspec/alpha_lyr_stis_010.fits)
