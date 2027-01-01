# Sphere Triangle Division

[English](README.md)

単位球（$R=1$）の八分体 $x,y,z\ge 0$ に頂点を配置し、格子の接続に沿って $N^2$ 個の平面三角形を作ります。座標軸の全6通りの置換（$S_3$）に対する対称性を保ち、三角形の面積分散を Gauss–Newton 法で最小化します。

## レポート

[レポート](document/s3_gauss_newton_ja.pdf)

## 実行方法

### Python

リポジトリのルートで NumPy と SciPy をインストールします。

```sh
python -m pip install numpy scipy
```

```python
from pathlib import Path

from octant_mesh_io import save_mesh_json
from octant_mesh_symmetric import optimize_symmetric_octant

result = optimize_symmetric_octant(32)
if not result.converged:
    raise RuntimeError(result.message)

initial, first, final = (result.history[k].variance for k in (0, 1, -1))
print(f"Planar area variance: {initial:.4e} -> {first:.4e} -> {final:.4e}")

path = Path("results_symmetric/octant_mesh_N32_exact.json")
path.parent.mkdir(exist_ok=True)
save_mesh_json(path, result.mesh, symmetry="s3", tolerance=0)
```

`load_mesh_json` で座標と面の接続を復元できます。図を確認するには `matplotlib` と `notebook` をインストールし、[デモノートブック](Notebooks/sphere_octant_division_with_area_optimizer.ipynb)を開きます。[一括実行ノートブック](Notebooks/batch_area_optimizer.ipynb)で `N_values = range(3, 33)` と設定すると、ベンチマークと同じ範囲を実行できます。

### 代表点の直接近似

`approximate_point` は Python の標準ライブラリを使い、
代表点1個の単位球上の座標を反復なしで近似します。
[実装](octant_mesh_approx.py)には、全次数 $(8,4,3,2)$ の標準形の係数を有効数字12桁で収録しています。

```python
from octant_mesh_approx import approximate_point

x, y, z = approximate_point(1, 2, 5, 8)
```

入力は $N>0$、$0\le i\le j\le k$、$i+j+k=N$ を満たす整数です。
条件を満たさない入力には `AssertionError` を送出します。

### 高精度 C# 版

[SphereTriangleDivisionHP](SphereTriangleDivisionHP) は .NET 10 を対象とし、`qdouble` で計算し、座標の保存時に `ddouble` に丸めます。次のコマンドでメッシュの新規生成と保存座標からの再計算をそれぞれ実行できます。

```sh
dotnet run -c Release --project SphereTriangleDivisionHP -- --n 16,32
dotnet run -c Release --project SphereTriangleDivisionHP -- --n 32 --input-dir results
```

既定の出力先は `results_high_precision/division_result_*.json` です。`--input-dir` では格子添字付きの形式と、Python 版が `s3` 対称性で保存したコンパクト JSON を読み込めます。

### 多倍長 C# 版

[SphereTriangleDivisionMP](SphereTriangleDivisionMP) は `results_high_precision/` の
メッシュを初期値に、仮数部1024ビットの `MultiPrecision<Pow2.N32>` で再計算します。
既定のスケール付き勾配の停止閾値は `1e-270` です。
たとえば $N=16,32$ だけを再計算するには、リポジトリのルートで次を実行します。

```sh
dotnet run -c Release --project SphereTriangleDivisionMP -- --n 16,32
```

`--n` を省略すると、入力ディレクトリの全メッシュを処理します。収束した座標は
`results_multiprecision/division_result_*.json` に、格子添字付きの形式で
有効数字250桁に丸めた JSON 数値として出力します。
Python で小数の桁を保って読むには `json.load(file, parse_float=decimal.Decimal)` を使います。
入力元と出力先は `--input-dir` と `--output-dir` で指定できます。
Polar 初期値から計算する場合は `--polar --n 16` を指定します。

### チェビシェフ近似

`SearchBestChebyshev` で空間次数と逆分割数の次数を探索します。
`GenerateChebyshevCoef` で指定した次数の最終係数を求め、チェビシェフ基底と単項式基底で出力します。
[探索の実行方法](SearchBestChebyshev/README.md) · [係数算出の実行方法](GenerateChebyshevCoef/README.md)

## アルゴリズム

初期メッシュは、極軸を巡回置換した3種類の Polar 写像を平均して作ります。

格子添字を $i+j+k=N$ とし、$i\le j\le k$ の頂点を代表点にします。他の頂点は座標の置換で復元します。添字が 0 の成分は 0 に固定し、等しい添字には同じ座標成分を割り当てます。縮約後の接空間の自由度は $(N^2-1-3\mathbf{1}_{2\mid N}-2\mathbf{1}_{3\mid N})/6$ です。

$m=N^2$ とします。代表面 $t$ が表す面数を $w_t$、頂点 $a,b,c$ を結ぶ平面三角形の面積を $a_t=\tfrac12\lVert(b-a)\times(c-a)\rVert$ とすると、全三角形の面積分散は重み付き残差から求まります。

$$
z_t=\sqrt{w_t},\qquad
\bar a=\frac{\sum_t w_t a_t}{m},\qquad
r_t=m z_t(a_t-\bar a),\qquad
\operatorname{Var}(a)=\frac{\lVert r\rVert^2}{m^3}.
$$

代表点の接空間座標について、平均を引く前の面積のヤコビ行列を $G=m\,\operatorname{diag}(z)D a$ とします。平均の微分を含めると $J=(I-zz^\mathsf{T}/m)G$ です。$v=G^\mathsf{T}z$ とおき、各反復で次の減衰付き連立系を解きます。

$$
\begin{bmatrix}G^\mathsf{T}G+\lambda I & -v\\-v^\mathsf{T} & m\end{bmatrix}
\begin{bmatrix}u\\\eta\end{bmatrix}
=
\begin{bmatrix}-G^\mathsf{T}r\\ z^\mathsf{T}r\end{bmatrix}.
$$

直線探索では移動した代表点を単位球上に正規化し、残りの頂点を置換で復元します。八分体内で面の向きと境界上の頂点順序を保ち、分散が十分に減る更新を受理します。[Python 実装](octant_mesh_symmetric.py)

## 数値結果

Python 版は $N=3,\ldots,32$ の30件すべてで、7〜10 回の受理更新で勾配の収束閾値に達しました。$N=32$ では自由度が 1,023 から 170 に減り、1,024 面を 187 代表面で扱えます。[results フォルダ](results/) の `division_result_*.json` はコンパクト形式で収束後の座標を保存しています。[座標の読み込み処理](octant_mesh_io.py) の `load_mesh_json` で全頂点を厳密に復元できます。

### 平面三角形の面積ヒートマップ

左から、初期の $S_3$ メッシュ、Gauss–Newton 法で最初の更新を受理した後のメッシュ、収束後のメッシュを示します。各面の色は、そのメッシュの平均面積に対する偏差 $100(a_t-\bar a)/\bar a$（%）です。全パネルで同じ色尺度を使っています。

![N=8、16、32 の初期・1回更新後・収束後の平面面積ヒートマップ](figures/s3_planar_area_heatmap.svg)

### 平面三角形の面積分散の推移

左図は分散 $V_k$ を対数尺度で示し、右図は初期分散に対する比 $V_k/V_0$ を示します。破線は最初に受理した更新を表します。

![受理した更新ごとの平面面積分散と初期分散に対する比](figures/s3_planar_variance_history.svg)

| $N$ | 初期 $V_0$ | 1回更新後 $V_1$ | 収束後 $V_K$ | 初期からの減少率 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | $2.428\times10^{-6}$ | $2.177\times10^{-6}$ | $2.174\times10^{-6}$ | 10.46% |
| 16 | $4.311\times10^{-8}$ | $3.545\times10^{-8}$ | $3.538\times10^{-8}$ | 17.94% |
| 32 | $7.554\times10^{-10}$ | $5.690\times10^{-10}$ | $5.584\times10^{-10}$ | 26.07% |

全件の結果と縮約連立系の導出は論文に掲載しています。[SphereTriangleDivisionDoc](https://github.com/tk-yoshimura/SphereTriangleDivisionDoc)

[MIT ライセンス](LICENSE)
