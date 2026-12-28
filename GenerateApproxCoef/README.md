# GenerateApproxCoef

リポジトリのルートから次のコマンドを実行します。

```sh
dotnet run -c Release --project GenerateApproxCoef
```

`results_multiprecision/` の125メッシュ（$N=4,\ldots,128$）を読み込み、
Polar 初期メッシュから収束位置までの変位を当てはめます。
初期値生成と結果の読み込みは SphereTriangleDivisionMP と共通で、
係数の計算にも仮数部512ビットの `MultiPrecision<Pow2.N16>` を使います。
別の入力ディレクトリと出力先は、この順でコマンドの `--` の後に指定できます。

`coefficients.json` には係数を有効数字150桁の10進文字列で保存します。
`boundary` は、$\sin(2\pi x)$ に掛ける第1種チェビシェフ多項式の係数です。
$h=16/N$ の次数を外側、多項式の次数を内側として並べます。
`boundary_counts` に各次数の項数を記録します。
`interior` は $b_1,\ldots,b_{16}$、$c_1,\ldots,c_{16}$、$\gamma_1,\ldots,\gamma_4$、
$h$ の次数別の補正係数の順です。不変量と補正項の順序も同じJSONに記録します。

論文用の図表生成には NumPy、SciPy、Matplotlib を使います。
掲載係数の有効数字は当てはめ範囲内の近似誤差に基づいて決定します。
その係数で `results_high_precision/` の $N=129,\ldots,256$ の128件を検証します。
`DOC_DIR` に論文フォルダーを指定します。

```sh
python GenerateApproxCoef/generate_figures.py DOC_DIR --japanese-font "$(kpsewhich ipaexg.ttf)"
```

`select_model.py` は現在の基底を決めた当初の比較を再現します。
当初の比較では $N=4,\ldots,96$ で当てはめ、$N=97,\ldots,256$ のうち4の倍数を除いた120件で候補を評価しました。
