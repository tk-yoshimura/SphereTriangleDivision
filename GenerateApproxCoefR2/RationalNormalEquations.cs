using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;
using Term = GenerateApproxCoefR2.SquareNormalEquations.Term;

namespace GenerateApproxCoefR2;

internal sealed partial class RationalNormalEquations {
    private const int XGram = 0, YGram = 1, XCross = 2, YCross = 3, TargetGram = 4;

    internal sealed class SpatialMoments(int spatialCount) {
        public Real[][] Values { get; } = [.. Enumerable.Range(0, 5).Select(_ => Zeros(spatialCount))];

        public void Add(Real[] basis, Real weight, Real xFactor, Real yFactor, Real fx, Real fy) {
            Real x = weight*xFactor, y = weight*yFactor;
            Add(Values[XGram], basis, x*xFactor);
            Add(Values[YGram], basis, y*yFactor);
            Add(Values[XCross], basis, x*fx);
            Add(Values[YCross], basis, y*fy);
            Add(Values[TargetGram], basis, weight*(fx*fx + fy*fy));
        }

        private static void Add(Real[] sums, Real[] basis, Real scale) {
            if (scale != 0) {
                for (int i = 0; i < sums.Length; i++) {
                    sums[i] += scale * basis[i];
                }
            }
        }
    }

    private readonly Real[][] sums;
    private readonly int stride;

    public RationalNormalEquations(ReadOnlySpan<SpatialMoments> meshes, int firstN, int weightExponent, int degree) {
        stride = SquareInterpolation.SpatialCount(2*degree);
        const int maxPower = 8;
        sums = [.. Enumerable.Range(0, 5).Select(_ => Zeros((maxPower + 1)*stride))];
        int lastN = firstN + meshes.Length - 1;
        for (int index = 0; index < meshes.Length; index++) {
            int n = firstN + index;
            Real scale = Real.Pow((Real)n / lastN, weightExponent);
            Real[] powers = SquareInterpolation.ResolutionBasis(n, maxPower, ResolutionVariable.ReciprocalPower);
            for (int r = 0; r <= maxPower; r++) {
                Real factor = scale*powers[r];
                int offset = r*stride;
                for (int channel = 0; channel < sums.Length; channel++) {
                    Real[] values = meshes[index].Values[channel], total = sums[channel];
                    for (int i = 0; i < stride; i++) {
                        total[offset + i] += factor*values[i];
                    }
                }
            }
        }
    }

    public PolynomialSystem ForSelection(Term[] numerator) =>
        new(numerator, [.. sums.Select(s => Array.ConvertAll(s, v => (double)v))], stride);

    public (Real[] X, Real[] Y, Real[] Q) Refit(Term[] numerator, SpatialTerm[] denominator) {
        int count = numerator.Length;
        int block = 2*count;
        Term[] qAtZero = [.. denominator.Select(t => t.AtPowerZero())];
        // Linearize P/Q as P - f Q = 0 and fix the constant coefficient of Q at one.
        LeastSquares fit = LeastSquares.FromNormalEquations(block + denominator.Length,
            i => i < count ? Single(sums[XCross], numerator[i]) :
                 i < block ? Single(sums[YCross], numerator[i - count]) : -Single(sums[TargetGram], qAtZero[i - block]),
            (i, j) => {
                if (i < count) {
                    return Product(sums[XGram], numerator[i], numerator[j]);
                }
                if (i < block) {
                    return j < count ? Real.Zero : Product(sums[YGram], numerator[i - count], numerator[j - count]);
                }
                Term q = qAtZero[i - block];
                return j < count ? -Product(sums[XCross], q, numerator[j]) :
                       j < block ? -Product(sums[YCross], q, numerator[j - count]) :
                       Product(sums[TargetGram], q, qAtZero[j - block]);
            });
        Real[] solution = fit.Solve();
        return (solution[..count], solution[count..block], solution[block..]);
    }

    private Real Single(Real[] moments, Term term) =>
        moments[term.R*stride + SquareInterpolation.SpatialIndex(term.A, term.B)];

    private Real Product(Real[] moments, Term x, Term y) {
        Positions(stride, x, y, out int a, out int b, out int c, out int d);
        return (moments[a] + moments[b] + moments[c] + moments[d]) / 4;
    }

    private static void Positions(int stride, Term x, Term y, out int a, out int b, out int c, out int d) {
        int offset = (x.R + y.R)*stride;
        int u = x.A + y.A, du = Math.Abs(x.A - y.A);
        int v = x.B + y.B, dv = Math.Abs(x.B - y.B);
        a = offset + SquareInterpolation.SpatialIndex(u, v);
        b = offset + SquareInterpolation.SpatialIndex(u, dv);
        c = offset + SquareInterpolation.SpatialIndex(du, v);
        d = offset + SquareInterpolation.SpatialIndex(du, dv);
    }

    private static Real[] Zeros(int size) {
        Real[] values = new Real[size];
        Array.Fill(values, Real.Zero);
        return values;
    }

    internal sealed class PolynomialSystem {
        private readonly Term[] numerator;
        private readonly double[][] sums;
        private readonly int stride;
        private readonly Cholesky xFactor, yFactor;
        private readonly double[] x0, y0;

        public PolynomialSystem(Term[] numerator, double[][] sums, int stride) {
            this.numerator = numerator;
            this.sums = sums;
            this.stride = stride;
            xFactor = FactorNumerator(XGram);
            yFactor = FactorNumerator(YGram);
            x0 = xFactor.Solve([.. numerator.Select(t => Single(XCross, t))]);
            y0 = yFactor.Solve([.. numerator.Select(t => Single(YCross, t))]);
        }

        private Cholesky FactorNumerator(int channel) {
            double Entry(int i, int j) => Product(channel, numerator[i], numerator[j]);
            try {
                return new Cholesky(numerator.Length, Entry, 1e-16);
            }
            catch (InvalidOperationException) {
                return new Cholesky(numerator.Length, Entry, 1e-13);
            }
        }

        public RationalField Fit(SpatialTerm[] denominator) {
            Term[] q = [.. denominator.Select(t => t.AtPowerZero())];
            if (q.Length == 0) {
                return new RationalField(numerator, x0, numerator, y0, [], []);
            }

            // Eliminate the two numerator blocks before solving for the shared denominator.
            double[][] bx = [.. q.Select(t => numerator.Select(p => Product(XCross, t, p)).ToArray())];
            double[][] by = [.. q.Select(t => numerator.Select(p => Product(YCross, t, p)).ToArray())];
            double[][] ax = [.. bx.Select(xFactor.Solve)], ay = [.. by.Select(yFactor.Solve)];
            Cholesky schur = new(q.Length,
                (i, j) => Product(TargetGram, q[i], q[j]) - Dot(bx[i], ax[j]) - Dot(by[i], ay[j]),
                1e-13);
            double[] d = schur.Solve([.. q.Select((t, i) => Dot(bx[i], x0) + Dot(by[i], y0) - Single(TargetGram, t))]);
            return new RationalField(numerator, Combine(x0, d, ax), numerator, Combine(y0, d, ay), denominator, d);
        }

        private double Single(int channel, Term term) =>
            sums[channel][term.R*stride + SquareInterpolation.SpatialIndex(term.A, term.B)];

        private double Product(int channel, Term x, Term y) {
            Positions(stride, x, y, out int a, out int b, out int c, out int d);
            double[] moments = sums[channel];
            return (moments[a] + moments[b] + moments[c] + moments[d]) / 4;
        }

        private static double[] Combine(double[] initial, double[] d, double[][] columns) {
            double[] result = (double[])initial.Clone();
            for (int k = 0; k < d.Length; k++) {
                for (int i = 0; i < result.Length; i++) {
                    result[i] += columns[k][i] * d[k];
                }
            }
            return result;
        }
    }

    private static double Dot(double[] a, double[] b) {
        double result = 0;
        for (int i = 0; i < a.Length; i++) {
            result += a[i]*b[i];
        }
        return result;
    }

    private sealed class Cholesky {
        private readonly double[] norm;
        private readonly double[][] lower;

        public Cholesky(int size, Func<int, int, double> entry, double ridge) {
            norm = new double[size];
            lower = new double[size][];
            for (int i = 0; i < size; i++) {
                norm[i] = Math.Sqrt(entry(i, i));
                if (!(norm[i] > 0)) {
                    throw new InvalidOperationException("The trial equations are not positive definite.");
                }
                lower[i] = new double[i + 1];
                for (int j = 0; j <= i; j++) {
                    double value = entry(i, j)/(norm[i]*norm[j]);
                    for (int k = 0; k < j; k++) {
                        value -= lower[i][k]*lower[j][k];
                    }
                    if (i == j && !(value + ridge > 0)) {
                        throw new InvalidOperationException("The trial equations are not positive definite.");
                    }
                    lower[i][j] = i == j ? Math.Sqrt(value + ridge) : value/lower[j][j];
                }
            }
        }

        public double[] Solve(double[] rhs) {
            double[] result = new double[norm.Length];
            for (int i = 0; i < result.Length; i++) {
                double v = rhs[i] / norm[i];
                for (int j = 0; j < i; j++) {
                    v -= lower[i][j]*result[j];
                }
                result[i] = v/lower[i][i];
            }
            for (int i = result.Length - 1; i >= 0; i--) {
                for (int j = i + 1; j < result.Length; j++) {
                    result[i] -= lower[j][i]*result[j];
                }
                result[i] /= lower[i][i];
            }
            for (int i = 0; i < result.Length; i++) {
                result[i] /= norm[i];
            }
            return result;
        }
    }
}
