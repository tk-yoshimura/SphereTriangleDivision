using System.Globalization;
using MultiPrecision;
using MultiPrecisionCurveFitting;
using Matrix = MultiPrecisionAlgebra.Matrix<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Vector = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed class SeriesRegression {
    private static readonly Real ridge = Real.Parse("1e-40", CultureInfo.InvariantCulture);
    private const int BatchSize = 1024;

    private readonly SeriesModel? previous;
    private readonly SeriesLayout maximum;
    private readonly Real[,] gram;
    private readonly Real[] response;

    public SeriesRegression(SeriesModel? previous, RationalShape largest, SeriesSample[] samples) {
        this.previous = previous;
        maximum = new SeriesLayout(previous is null ? [largest] : [.. previous.Layout.Shapes, largest]);
        int[] degrees = [.. maximum.Shapes.SelectMany(shape =>
            new[] { shape.NumeratorDegree, shape.NumeratorDegree, shape.DenominatorDegree })];
        int momentDegree = 2*degrees.Max();
        BlockMoments[] moments = new BlockMoments[degrees.Length];
        for (int b = 0; b < moments.Length; b++) {
            Real[] rhs = maximum.Blocks[b].Count > 0 ? Zeros(SpatialBasis.Count(degrees[b])) : [];
            Real[][] products = new Real[b + 1][];
            for (int c = 0; c <= b; c++) {
                products[c] = rhs.Length > 0 && maximum.Blocks[c].Count > 0
                    ? Zeros(SpatialBasis.Count(degrees[b] + degrees[c])) : [];
            }
            moments[b] = new BlockMoments(rhs, products);
        }

        // Reuse the maximum-degree system for all candidate subspaces of the stage.
        for (int start = 0; start < samples.Length; start += BatchSize) {
            AddBatch(moments, samples.AsSpan(start, Math.Min(BatchSize, samples.Length - start)), momentDegree);
        }

        gram = new Real[maximum.Count, maximum.Count];
        response = new Real[maximum.Count];
        (int U, int V)[] terms = [.. SpatialBasis.Terms(degrees.Max())];
        for (int b = 0; b < moments.Length; b++) {
            CoefficientBlock a = maximum.Blocks[b];
            for (int i = 0; i < a.Count; i++) {
                int row = a.Start + i;
                var (u, v) = terms[a.BasisStart + i];
                response[row] = moments[b].Response[a.BasisStart + i];
                for (int c = 0; c <= b; c++) {
                    CoefficientBlock other = maximum.Blocks[c];
                    int count = c == b ? i + 1 : other.Count;
                    for (int j = 0; j < count; j++) {
                        int column = other.Start + j;
                        var (s, t) = terms[other.BasisStart + j];
                        gram[row, column] = gram[column, row] = Product(moments[b].Products[c], u, v, s, t);
                    }
                }
            }
        }
    }

    public SeriesModel? Fit(RationalShape shape) {
        RationalShape[] shapes = (RationalShape[])maximum.Shapes.Clone();
        shapes[^1] = shape;
        SeriesLayout layout = new(shapes);
        SeriesModel? candidate = Solve(layout, fitDenominators: true);
        if (candidate?.DenominatorBounds() is not null) {
            return candidate;
        }

        // With the reference denominators fixed, this system fits all numerators directly.
        return Solve(layout, fitDenominators: false);
    }

    private SeriesModel? Solve(SeriesLayout layout, bool fitDenominators) {
        List<int> source = [], destination = [];
        for (int b = 0; b < layout.Blocks.Length; b++) {
            if (fitDenominators || b % 3 != 2) {
                CoefficientBlock block = layout.Blocks[b];
                for (int i = 0; i < block.Count; i++) {
                    source.Add(maximum.Blocks[b].Start + i);
                    destination.Add(block.Start + i);
                }
            }
        }

        int count = source.Count;
        Real[] scale = new Real[count], rhs = new Real[count];
        Real[,] system = new Real[count, count];
        for (int i = 0; i < count; i++) {
            Real diagonal = gram[source[i], source[i]];
            scale[i] = diagonal > 0 ? 1 / Real.Sqrt(diagonal) : Real.One;
            rhs[i] = scale[i]*response[source[i]];
            for (int j = 0; j <= i; j++) {
                system[i, j] = system[j, i] = scale[i]*gram[source[i], source[j]]*scale[j];
            }
            system[i, i] += ridge;
        }

        Vector parameters = Matrix.SolvePositiveSymmetric(system, rhs, enable_check_symmetric: false);
        if (!Vector.IsFinite(parameters)) {
            return null;
        }
        Real[] coefficients = Zeros(layout.Count);
        previous?.Coefficients.CopyTo(coefficients, 0);
        for (int i = 0; i < count; i++) {
            coefficients[destination[i]] += scale[i]*parameters[i];
        }
        return new SeriesModel(layout, coefficients);
    }

    private void AddBatch(BlockMoments[] moments, ReadOnlySpan<SeriesSample> samples, int momentDegree) {
        int newest = maximum.Shapes.Length - 1;
        int count = samples.Length;
        Real[][] x = [.. moments.Select(_ => Zeros(count))], y = [.. moments.Select(_ => Zeros(count))];
        Real[] residualX = new Real[count], residualY = new Real[count];
        Real[][] basis = [.. Enumerable.Range(0, SpatialBasis.Count(momentDegree)).Select(_ => new Real[count])];

        for (int i = 0; i < count; i++) {
            SeriesSample sample = samples[i];
            Real rx = sample.TargetX, ry = sample.TargetY;
            for (int k = 0; k < newest; k++) {
                Real q = previous!.Denominator(sample, k);
                TermScale scale = SeriesModel.NumeratorScale(sample, k, q);
                Prediction term = previous.PredictTerm(sample, k, scale);
                SetNumeratorFeatures(x, y, i, k, scale);
                x[3*k + 2][i] = -term.X/q;
                y[3*k + 2][i] = -term.Y/q;
                rx -= term.X;
                ry -= term.Y;
            }

            // For the new term, cross-multiply r Q = P in the two weighted coordinates.
            SetNumeratorFeatures(x, y, i, newest, SeriesModel.NumeratorScale(sample, newest, Real.One));
            x[3*newest + 2][i] = -rx;
            y[3*newest + 2][i] = -ry;
            residualX[i] = rx;
            residualY[i] = ry;

            Real[] values = sample.Basis.Length >= basis.Length ? sample.Basis
                : SpatialBasis.Evaluate(sample.U, sample.V, momentDegree);
            for (int j = 0; j < basis.Length; j++) {
                basis[j][i] = values[j];
            }
        }

        Vector[] columns = [.. basis.Select(values => new Vector(values))];
        Vector[] vx = [.. x.Select(values => new Vector(values))], vy = [.. y.Select(values => new Vector(values))];
        Vector targetX = new(residualX), targetY = new(residualY);
        Parallel.For(0, moments.Length, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(4, Environment.ProcessorCount) }, b => {
            BlockMoments block = moments[b];
            if (block.Response.Length == 0) {
                return;
            }
            Accumulate(block.Response, columns, vx[b]*targetX + vy[b]*targetY);
            for (int c = 0; c < block.Products.Length; c++) {
                if (block.Products[c].Length > 0) {
                    Accumulate(block.Products[c], columns, vx[b]*vx[c] + vy[b]*vy[c]);
                }
            }
        });
    }

    private static void SetNumeratorFeatures(Real[][] x, Real[][] y, int sample, int order, TermScale scale) {
        int block = 3*order;
        x[block][sample] = scale.X;
        y[block][sample] = scale.XToY;
        y[block + 1][sample] = scale.Y;
    }

    private static void Accumulate(Real[] moments, Vector[] columns, Vector weight) {
        for (int i = 0; i < moments.Length; i++) {
            moments[i] += new SumTable<Pow2.N16>(columns[i], weight)[1, 1];
        }
    }

    // T_a T_b = (T_(a+b) + T_|a-b|) / 2 in each coordinate.
    private static Real Product(Real[] moments, int u, int v, int s, int t) {
        int sumU = u + s, sumV = v + t, diffU = Math.Abs(u - s), diffV = Math.Abs(v - t);
        return (moments[SpatialBasis.Index(sumU, sumV)] + moments[SpatialBasis.Index(sumU, diffV)]
            + moments[SpatialBasis.Index(diffU, sumV)] + moments[SpatialBasis.Index(diffU, diffV)]) / 4;
    }

    private static Real[] Zeros(int count) {
        Real[] values = new Real[count];
        Array.Fill(values, Real.Zero);
        return values;
    }

    private sealed record BlockMoments(Real[] Response, Real[][] Products);
}
