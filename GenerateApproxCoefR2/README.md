# GenerateApproxCoefR2

Polar 初期メッシュから収束メッシュまでの投影変位を、逆分割数のべきと空間有理関数で近似します。
リポジトリのルートから実行します。

```sh
dotnet run -c Release --project GenerateApproxCoefR2 -- --min-n 4 --max-n 128 --max-order 4
```

| オプション | 既定値 |
| --- | --- |
| `--input` | `results_multiprecision` |
| `--output` | `GenerateApproxCoefR2/series_search_results` |
| `--min-n`, `--max-n` | `4`, `128`。両端を含む |
| `--max-order` | `4` と分割数の種類数から 1 を引いた値の小さい方 |
| `--max-numerator-degree`, `--max-denominator-degree` | `16`, `4` |

指定範囲の各 `division_result_N.json` を開き、保存されている全サンプルの添字と座標を読み込みます。
読み込み部では `N`、`i`、`j` と座標の数値文字列をそのまま保持します。
変数変換部で整数と多倍長数に変換し、対称圧縮された座標も全頂点に対応付けます。
範囲内のファイルや頂点の座標が欠けている場合はエラーになります。

## モデル

Polar 初期点と収束点を平面 $x+y+z=1$ に投影し、$i\le j\le k$ の代表領域を
$u=1+y-z$、$v=3x/u$ で単位正方形へ写します。
投影変位 $d$ の成分 $d_y-d_z$ と $3d_x-v(d_y-d_z)$ から、
それぞれ境界因子 $u(1-u)$ と $uv(1-v)$ を除いた関数を当てはめます。

$$
  \sum_{k=0}^{K}\frac{1}{N^k}f_k(u,v),\qquad
  f_k(u,v)=\left(\frac{P_{x,k}(u,v)}{Q_k(u,v)},
                 \frac{P_{y,k}(u,v)}{Q_k(u,v)}\right).
$$

分子と分母に使う空間基底は $T_a(2u-1)T_b(2v-1)$ です。各次数の候補には $a+b$ がその次数以下の
基底を含めます。各 $k$ の分母は定数係数を 1 に固定し、同じ $k$ の 2 成分で共有します。

## 探索と記録

各メッシュに同じ総重みを与え、代表点には軸置換による多重度で重みを付けます。
$(i+2j+N)\bmod5=0$ の点を選定用に分け、残りの点で係数を当てはめます。
各段では新しい項の分子・分母の全次数を走査し、先行項は選定済みの次数を使います。
先行項の周りで一度線形化し、新しい項の分母を残差に掛けた設計行列を
`MultiPrecisionRegression.Regressor<Pow2.N16>` に渡します。

すべての分母について単位正方形全域で下限 $0.05$ を確認できた候補を、選定点の投影変位の相対 RMS 誤差で比較します。
選んだ構成は全代表点で再当てはめします。再当てはめした分母の下限を確認できない場合は、選定時の分母で固定して全分子を求め直します。
各段の係数、分母の下限、候補の選定誤差、全点での誤差を、実行ごとのフォルダーに `stage_<k>.json` として保存します。
演算の仮数部は 512 ビットで、係数は有効数字 150 桁の10進文字列で記録します。

| ファイル | 役割 |
| --- | --- |
| `SampleLoader.cs` | 指定範囲の全サンプルの数値文字列を読み込む |
| `VariableTransform.cs` | 多倍長数に変換し、対称性・投影・重みを適用する |
| `SeriesRegression.cs` | 設計行列を作り、NuGet パッケージに回帰を委譲する |
| `PrecisionVerification.cs` | 分母の下限と予測誤差を検証する |
| `SearchRecord.cs` | 探索の結果を JSON に保存する |
| `SeriesModel.cs`, `SeriesSearch.cs` | モデルの評価と候補探索を行う |
