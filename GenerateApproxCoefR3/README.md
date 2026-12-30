# GenerateApproxCoefR3

図10(d), (f) の変位場を、高精度の収束座標から当てはめます。兄弟リポジトリの
`MultiPrecisionChebyshevInterpolation` をプロジェクト参照し、チェビシェフ基底の評価と多倍長 QR を委譲します。
収束座標の読み込み・単位正方形への変換・回帰範囲・分母の下限検証には GenerateApproxCoefR2 を使います。

## 実行

リポジトリのルートで実行します。

```sh
# 既定のグリッドを探索し、N=128,256 の外挿も評価する
dotnet run -c Release --project GenerateApproxCoefR3 -- --validation-n 128,256

# 探索上限とデータの範囲を指定する
dotnet run -c Release --project GenerateApproxCoefR3 -- --min-n 4 --max-n 128 --max-numerator-degree 7 --max-denominator-degree 2 --max-order 2

# データと候補数を確認して終了する
dotnet run -c Release --project GenerateApproxCoefR3 -- --prepare-only
```

| オプション | 既定値 |
| --- | --- |
| `--input` | `results_high_precision` |
| `--output` | `results_series_search/high_precision` |
| `--min-n`, `--max-n` | `4`, `64`。両端を含む |
| `--max-numerator-degree`, `--max-denominator-degree` | `7`, `2` |
| `--max-order` | `2` |
| `--holdout-count` | `9` |
| `--dump-only` | 指定すると変換済み CSV を保存して終了 |

既定の入力は `results_high_precision/division_result_N.json` の $N=4$〜$64$ です。
末尾9分割を評価用に確保します。`--holdout-count` でこの分割数を変更できます。
`--validation-n` に指定した分割の JSON も同じ入力ディレクトリから読みます。
入力範囲と重複する追加分割では、同じ添字の参照値を照合します。
R2 で保存した変換済み CSV は、実行ファイルの `--csv` と `--validation-csv` でも読めます。旧版のヘッダーにも対応します。

コンソールと `progress.log` に分割ごとの変換件数と候補総数を表示します。候補ごとに現在位置、次数、自由係数数、
投影 RMS を表示し、その時点で最良を更新した行の末尾に `*` を付けます。候補が棄却された場合は理由を表示します。
`--prepare-only` はデータ、方程式数、候補総数の確認まで行います。

## モデルと評価

変位成分 $\Delta u,\Delta v$ を境界因子 $u(1-u),uv(1-v)$ で割った商を、次式で表します。

```math
R_c(N,u,v)=\frac{\sum_{k=0}^{K}P_{c,k}(u,v)/N^k}{Q(u,v)},\qquad c\in\{u,v\},\quad 0\le K\le2.
```

定常項の分子全次数 $p$、共通分母の全次数、$1/N$ の最高次数の直積を探索します。既定は $7\times3\times2$ の42候補です。
分子と $1/N$ の最高次数は1から、分母次数は0から探索し、分子または $1/N$ の上限を0に指定した軸は0だけを使います。
補正項の分子全次数は、$1/N$ 項が $p-1$ を $[0,4]$ に収めた値、$1/N^2$ 項が $p-3$ を $[0,2]$ に収めた値です。

候補が複数ある場合は、評価用を確保した残りから $N$ が5の倍数の分割を候補選定に使い、残りで回帰します。
選定用の分割が取れない場合は、末尾の1分割を選定用にします。選定用の投影 RMS が最小の候補を採用し、
同値の場合は自由係数数の少ない候補を優先します。最良候補は選定用の分割を含めて再当てはめし、
再当てはめが分母検証を通らない場合は候補選定時の係数を保存します。

倍精度への変換を挟まず、収束座標の変数変換から係数の計算と誤差評価まで512ビットで処理します。
ライブラリは行を分割して QR を行い、回帰の全行を一度にメモリへ展開しません。

回帰には $u\ge0.025$ の点を使います。既定の `Displacement` は境界因子と投影座標の変換を反映した方程式で当てはめます。
`--objective Quotient` では、各成分の境界因子が非零の点から商を直接当てはめます。
有理近似では共通分母を掛けた線形方程式を解き、得られた分母を単位正方形全体で検証します。
評価時の投影 RMS には当てはめから除いた点も含め、商の RMS は $u\ge0.025$ かつ対応する境界因子が非零の点から求めます。

`model.json` の `BasisDegrees` はチェビシェフ項の `[u次数,v次数]` の配列です。
`Terms` の `DeltaU` と `DeltaV`、および `SharedDenominator` はそれぞれこの配列の先頭から対応します。
分母は固定した定数係数1を含みます。係数と RMS は有効数字150桁の文字列で保存します。
`plot_validation.py` は旧比較実験の CSV と係数を可視化するスクリプトです。
