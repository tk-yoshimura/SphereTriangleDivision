# GenerateApproxCoefR3

図10(d), (f) の変位場を、高精度の収束座標から当てはめます。兄弟リポジトリの
`MultiPrecisionChebyshevInterpolation` をプロジェクト参照し、チェビシェフ基底の評価と多倍長 QR を委譲します。
収束座標の読み込み・単位正方形への変換・回帰範囲・分母の下限検証には GenerateApproxCoefR2 を使います。

## 実行

リポジトリのルートで PowerShell から実行します。

```powershell
# 収束座標の読み込みと変数変換を確認する
.\GenerateApproxCoefR3\fit.ps1 -PrepareOnly

# 既定の89係数モデルを当てはめ、N=128,256 の外挿も評価する
.\GenerateApproxCoefR3\fit.ps1 -ValidationN 128,256

# N の範囲を広げ、定常項の次数を上げる
.\GenerateApproxCoefR3\fit.ps1 -MaxN 128 -Degrees 7,4,2 -ValidationN 256
```

既定の入力は `results_high_precision/division_result_N.json` の $N=4$〜$64$ です。
末尾9分割を評価用に確保します。`-HoldoutCount` でこの分割数を変更できます。
`-ValidationN` に指定した分割の JSON も同じ入力ディレクトリから読みます。
入力範囲と重複する追加分割では、同じ添字の参照値を照合します。
R2 で保存した変換済み CSV は、実行ファイルの `--csv` と `--validation-csv` でも読めます。旧版のヘッダーにも対応します。

実行ごとの出力ディレクトリに `progress.log` を保存します。コンソールとログには分割ごとの変換件数、
回帰の方程式数、QR が処理した方程式の割合、分母検証、変位 RMS の順に表示します。
`-PrepareOnly` はデータと方程式数の確認まで行います。`model.json` は回帰と検証が完了した時点で生成します。

## モデルと評価

変位成分 $\Delta u,\Delta v$ を境界因子 $u(1-u),uv(1-v)$ で割った商を、次式で表します。

```math
R_c(N,u,v)=\frac{P_{c,0}(u,v)+P_{c,1}(u,v)/N+P_{c,2}(u,v)/N^2}{Q(u,v)},\qquad c\in\{u,v\}.
```

既定の分子全次数は `5,4,2`、共通分母の全次数は2です。各回の実行は指定した1構成を当てはめます。
倍精度への変換を挟まず、収束座標の変数変換から係数の計算と誤差評価まで512ビットで処理します。
ライブラリは行を分割して QR を行い、回帰の全行を一度にメモリへ展開しません。

回帰には $u\ge0.025$ の点を使います。既定の `Displacement` は境界因子と投影座標の変換を反映した方程式で当てはめます。
`-Objective Quotient` では、各成分の境界因子が非零の点から商を直接当てはめます。
有理近似では共通分母を掛けた線形方程式を解き、得られた分母を単位正方形全体で検証します。
評価時の投影 RMS には当てはめから除いた点も含め、商の RMS は $u\ge0.025$ かつ対応する境界因子が非零の点から求めます。

`model.json` の `BasisDegrees` はチェビシェフ項の `[u次数,v次数]` の配列です。
`Terms` の `DeltaU` と `DeltaV`、および `SharedDenominator` はそれぞれこの配列の先頭から対応します。
分母は固定した定数係数1を含みます。係数と RMS は有効数字150桁の文字列で保存します。
`plot_validation.py` は旧比較実験の CSV と係数を可視化するスクリプトです。
