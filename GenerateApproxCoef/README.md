# GenerateApproxCoef

リポジトリのルートから次のコマンドを実行します。

```sh
dotnet run -c Release --project GenerateApproxCoef
```

`results_multiprecision/` の全62メッシュ（\(N=3,\ldots,64\)）を読み込み、
Polar 初期メッシュから収束位置までの変位を当てはめます。
初期値生成と結果の読み込みは SphereTriangleDivisionMP と共通で、
係数の計算にも仮数部512ビットの `MultiPrecision<Pow2.N16>` を使います。
別の入力ディレクトリと出力先は、この順でコマンドの `--` の後に指定できます。

生成した `coefficients.json` の係数は、数値化の際に桁を落とさず扱えるよう
十進の文字列にしています。`boundary` は \(\sin(2\pi m j/N)\) の \(m=1,2,3,4\) の順、
`interior` は \(b_1,\ldots,b_7,c_1,\ldots,c_7,\gamma_1,\gamma_2\) の順です。
内点の不変量の順序は \(1,s,s^2,t,t/s,st,t^2\) です。

論文用の丸め、\(N>64\) の `results_high_precision/` による検証、図表の生成には
NumPy、SciPy、Matplotlib を使います。`DOC_DIR` に論文フォルダーを指定します。

```sh
python GenerateApproxCoef/generate_figures.py DOC_DIR --japanese-font "$(kpsewhich ipaexg.ttf)"
```
