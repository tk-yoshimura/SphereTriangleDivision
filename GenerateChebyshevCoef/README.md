# GenerateChebyshevCoef

指定した各 $1/N^k$ 項の最大次数で、最終係数を求めます。既定値は
$(8,6,4,2)$ です。`--degrees` に、定常項から順にカンマ区切りで指定できます。
空間変換は `Linear`、回帰目的は `Displacement` です。

リポジトリのルートで実行します。

```sh
dotnet run -c Release --project GenerateChebyshevCoef -- --prepare-only
dotnet run -c Release --project GenerateChebyshevCoef -- --degrees 8,4,3,2
```

`--prepare-only` は次数と入力ファイルの存在を確認します。2つ目の例では、論文に掲載したモデルと同じ次数を指定しています。

| オプション | 既定値 |
| --- | --- |
| `--training-input` | `results_multiprecision` |
| `--training-min-n`, `--training-max-n` | `4`, `128` |
| `--evaluation-input` | `results_high_precision` |
| `--evaluation-min-n`, `--evaluation-max-n` | `4`, `256` |
| `--degrees` | `8,6,4,2` |
| `--output` | `results_series_search/final` |

## 学習と評価

各分割の軸置換で重複しない代表点 $i\le j\le k$ をすべて使います。学習は分割を取り分けず、
$u<0.025$ も含めます。予測値が境界因子により常にゼロとなる方程式は係数を拘束しません。
重みは `SearchBestChebyshev` と同じく軸置換による多重度に比例し、各 $N$ の全点で合計1です。

評価は二つの量について行います。

- 変位成分は近似した商に境界因子 $u(1-u)$、$uv(1-v)$ を掛けて $\widehat{\Delta u},\widehat{\Delta v}$ に戻し、
  高精度の参照変位と比較します。投影平面上の変位ベクトルの誤差も求めます。
- 単位正方形上の変位を投影平面の変位に逆変換し、投影した Polar 初期座標に加えた後、単位球面に正規化します。
  この座標を高精度の収束座標と比較します。

成分の絶対誤差は $|\hat q-q|$、比誤差は $|\hat q-q|/|q|$ です。ベクトルではユークリッドノルムを使います。
参照値がゼロの点と、境界条件で対象の変位成分がゼロになる点は、絶対誤差の集計に含めます。

## 出力と進捗

- `model.json` にチェビシェフ基底の最終係数、次数、学習・評価の投影変位 RMS を記録します。
- `model-monomial.json` に単項式基底 $u^a v^b$ へ変換した係数を同形式で記録します。
  `BasisDegrees` の各行が指数 $[a,b]$ です。各 $1/N^k$ 項の `DeltaU` と `DeltaV` の係数列は配列の先頭から対応し、
  ゼロ係数も含みます。変換後の多項式を評価した値にも、変位を求めるときは同じ境界因子を掛けます。
- `evaluation.csv` に、分割ごとと全分割の集計について、変位・座標の絶対誤差と比誤差の RMS・最大値を記録します。
  `ratio_representatives` は参照値が非零で比誤差を定義できる代表点数です。
- `progress.log` とコンソールに、使用する次数、分割ごとの読み込み、SumTable の方程式処理数、
  評価の分割番号・代表点数・RMS、保存先を表示します。
