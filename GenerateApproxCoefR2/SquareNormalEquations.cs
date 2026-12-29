using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed class SquareNormalEquations {
    internal sealed class Spatial {
        public Spatial(int degree, bool includeResponse = true) {
            int moments = SquareInterpolation.SpatialCount(2 * degree);
            int response = includeResponse ? SquareInterpolation.SpatialCount(degree) : 0;
            X = new Component(moments, response);
            Y = new Component(moments, response);
        }

        public Component X { get; }
        public Component Y { get; }

        public void Add(Real[] basis, Real weight, Real xFactor, Real yFactor, Real fx, Real fy) {
            X.Add(basis, weight * xFactor, xFactor, fx);
            Y.Add(basis, weight * yFactor, yFactor, fy);
        }
    }

    internal sealed class Component(int momentCount, int responseCount) {
        public Real[] Moments { get; } = Zeros(momentCount);
        public Real[] Response { get; } = Zeros(responseCount);

        public void Add(Real[] basis, Real weightedFactor, Real factor, Real target) {
            if (weightedFactor == 0) {
                return;
            }
            Real gramWeight = weightedFactor * factor;
            Real rhsWeight = weightedFactor * target;
            for (int i = 0; i < Moments.Length; i++) {
                Moments[i] += gramWeight * basis[i];
            }
            for (int i = 0; i < Response.Length; i++) {
                Response[i] += rhsWeight * basis[i];
            }
        }

        public void Accumulate(Component other, Real multiplier) {
            for (int i = 0; i < Moments.Length; i++) {
                Moments[i] += multiplier * other.Moments[i];
            }
            for (int i = 0; i < Response.Length; i++) {
                Response[i] += multiplier * other.Response[i];
            }
        }

        private static Real[] Zeros(int size) {
            Real[] values = new Real[size];
            Array.Fill(values, Real.Zero);
            return values;
        }
    }

    internal readonly record struct Term(int A, int B, int R);
    private readonly Spatial[] sums;
    private readonly ResolutionVariable variable;

    public SquareNormalEquations(ReadOnlySpan<Spatial> meshes, int firstN, SquareBasis maximum) {
        variable = maximum.Variable;
        sums = new Spatial[2*maximum.ResolutionDegree + 1];
        for (int r = 0; r < sums.Length; r++) {
            sums[r] = new Spatial(maximum.SpatialDegree, r <= maximum.ResolutionDegree);
        }
        for (int index = 0; index < meshes.Length; index++) {
            Spatial mesh = meshes[index];
            Real[] basis = SquareInterpolation.ResolutionBasis(firstN + index, sums.Length - 1, maximum.Variable);
            for (int r = 0; r < sums.Length; r++) {
                sums[r].X.Accumulate(mesh.X, basis[r]);
                sums[r].Y.Accumulate(mesh.Y, basis[r]);
            }
        }
    }

    public SquareInterpolation Solve(SquareBasis basis) {
        Term[] terms = Terms(basis.BlockDegrees());
        return new SquareInterpolation(basis, Build(terms, xComponent: true).Solve(),
            Build(terms, xComponent: false).Solve());
    }

    public static Term[] Terms(int[] degrees) {
        List<Term> terms = [];
        for (int r = 0; r < degrees.Length; r++) {
            for (int total = 0; total <= degrees[r]; total++) {
                for (int a = 0; a <= total; a++) {
                    terms.Add(new Term(a, total - a, r));
                }
            }
        }
        return [.. terms];
    }

    public LeastSquares Build(Term[] terms, bool xComponent) =>
        Build(terms, [.. sums.Select(s => xComponent ? s.X : s.Y)]);

    // T_j(z) T_k(z) = (T_(j+k)(z) + T_|j-k|(z)) / 2 in all three coordinates.
    private LeastSquares Build(Term[] terms, Component[] sums) =>
        LeastSquares.FromNormalEquations(terms.Length,
            index => {
                Term t = terms[index];
                return sums[t.R].Response[SquareInterpolation.SpatialIndex(t.A, t.B)];
            },
            (i, j) => {
                Term x = terms[i], y = terms[j];
                int sumA = x.A + y.A, diffA = Math.Abs(x.A - y.A);
                int sumB = x.B + y.B, diffB = Math.Abs(x.B - y.B);
                int aa = SquareInterpolation.SpatialIndex(sumA, sumB);
                int ab = SquareInterpolation.SpatialIndex(sumA, diffB);
                int ba = SquareInterpolation.SpatialIndex(diffA, sumB);
                int bb = SquareInterpolation.SpatialIndex(diffA, diffB);
                Real[] plus = sums[x.R + y.R].Moments;
                Real spatial = plus[aa] + plus[ab] + plus[ba] + plus[bb];
                // Monomials multiply by adding their exponents in the resolution coordinate.
                if (variable == ResolutionVariable.ReciprocalPower) {
                    return spatial / 4;
                }
                Real[] minus = sums[Math.Abs(x.R - y.R)].Moments;
                return (spatial + minus[aa] + minus[ab] + minus[ba] + minus[bb]) / 8;
            });
}
