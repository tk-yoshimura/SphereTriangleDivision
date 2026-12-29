using System.Globalization;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed record RationalShape(int NumeratorDegree, int DenominatorDegree) {
    public int NumeratorTerms => SpatialBasis.Count(NumeratorDegree);
    public int DenominatorTerms => SpatialBasis.Count(DenominatorDegree) - 1;
    public int Coefficients => 2*NumeratorTerms + DenominatorTerms;
}

internal readonly record struct CoefficientBlock(int Start, int Count, int BasisStart);
internal readonly record struct TermScale(Real X, Real XToY, Real Y);
internal readonly record struct Prediction(Real X, Real Y);
internal readonly record struct FitError(Real Rms, Real RelativeRmsPercent);

internal sealed class SeriesLayout {
    public RationalShape[] Shapes { get; }
    public CoefficientBlock[] Blocks { get; }
    public int Count { get; }

    public SeriesLayout(RationalShape[] shapes) {
        Shapes = shapes;
        Blocks = new CoefficientBlock[3*shapes.Length];
        int offset = 0;
        for (int k = 0; k < shapes.Length; k++) {
            RationalShape shape = shapes[k];
            Blocks[3*k] = new CoefficientBlock(offset, shape.NumeratorTerms, 0);
            offset += shape.NumeratorTerms;
            Blocks[3*k + 1] = new CoefficientBlock(offset, shape.NumeratorTerms, 0);
            offset += shape.NumeratorTerms;
            Blocks[3*k + 2] = new CoefficientBlock(offset, shape.DenominatorTerms, 1);
            offset += shape.DenominatorTerms;
        }
        Count = offset;
    }
}

internal sealed class SeriesModel(SeriesLayout layout, Real[] coefficients) {
    public static readonly Real MinimumDenominator = Real.One / 20;
    private static readonly Real boundSlack = Real.Parse("1e-11", CultureInfo.InvariantCulture);
    public static readonly Real InvSqrt2 = Real.One / Real.Sqrt(2);
    public static readonly Real InvSqrt6 = Real.One / Real.Sqrt(6);
    public SeriesLayout Layout { get; } = layout;
    public Real[] Coefficients { get; } = coefficients;

    public Prediction Predict(SeriesSample sample) {
        Real ex = Real.Zero, ey = Real.Zero;
        for (int k = 0; k < Layout.Shapes.Length; k++) {
            Real q = Denominator(sample, k);
            if (!(q >= MinimumDenominator)) {
                return new Prediction(Real.NaN, Real.NaN);
            }
            Prediction term = PredictTerm(sample, k, NumeratorScale(sample, k, q));
            ex += term.X;
            ey += term.Y;
        }
        return new Prediction(ex, ey);
    }

    internal Real Denominator(SeriesSample sample, int order) => 1 + Dot(Layout.Blocks[3*order + 2], sample.Basis);

    internal static TermScale NumeratorScale(SeriesSample sample, int order, Real denominator) {
        Real power = sample.Powers[order] / denominator;
        Real x = power*sample.XFactor, y = power*sample.YFactor;
        return new TermScale(x*InvSqrt2, sample.V*x*InvSqrt6, y*InvSqrt6);
    }

    internal Prediction PredictTerm(SeriesSample sample, int order, TermScale scale) {
        Real x = Dot(Layout.Blocks[3*order], sample.Basis);
        Real y = Dot(Layout.Blocks[3*order + 1], sample.Basis);
        return new Prediction(scale.X*x, scale.XToY*x + scale.Y*y);
    }

    private Real Dot(CoefficientBlock block, Real[] basis) {
        Real sum = Real.Zero;
        for (int i = 0; i < block.Count; i++) {
            sum += Coefficients[block.Start + i] * basis[block.BasisStart + i];
        }
        return sum;
    }

    public FitError Measure(SeriesSample[] samples) {
        Real loss = Real.Zero, signal = Real.Zero, weight = Real.Zero;
        foreach (SeriesSample sample in samples) {
            var (x, y) = Predict(sample);
            Real dx = x - sample.TargetX, dy = y - sample.TargetY;
            loss += dx*dx + dy*dy;
            signal += sample.TargetX*sample.TargetX + sample.TargetY*sample.TargetY;
            weight += sample.Weight;
        }
        return new FitError(Real.Sqrt(loss / weight), 100*Real.Sqrt(loss / signal));
    }

    public Real[]? DenominatorBounds() {
        Real[] bounds = new Real[Layout.Shapes.Length];
        for (int k = 0; k < bounds.Length; k++) {
            CoefficientBlock block = Layout.Blocks[3*k + 2];
            int degree = Layout.Shapes[k].DenominatorDegree;
            Real? bound = LowerBound(degree, Coefficients.AsSpan(block.Start, block.Count));
            if (bound is null) {
                return null;
            }
            bounds[k] = bound;
        }
        return bounds;
    }

    private static Real? LowerBound(int degree, ReadOnlySpan<Real> coefficients) {
        if (degree == 0) {
            return Real.One;
        }
        Real magnitude = Real.Zero, du = Real.Zero, dv = Real.Zero;
        int index = 0;
        foreach (var (a, b) in SpatialBasis.Terms(degree).Skip(1)) {
            Real c = Real.Abs(coefficients[index++]);
            magnitude += c;
            du += 2*c*a*a;
            dv += 2*c*b*b;
        }
        if (!Real.IsFinite(magnitude)) {
            return null;
        }

        Real slack = boundSlack*(1 + magnitude);
        Real initialBound = 1 - magnitude - slack;
        if (initialBound >= MinimumDenominator) {
            return initialBound;
        }

        // |T'_a| <= a² on [-1,1], giving a lower bound on each subrectangle.
        Stack<Box> pending = new();
        Real half = Real.One / 2;
        pending.Push(new Box(half, half, half, half));
        int visited = 0;
        Real certified = Real.PositiveInfinity;
        while (pending.TryPop(out Box box)) {
            Real[] basis = SpatialBasis.Evaluate(box.U, box.V, degree);
            Real center = Real.One;
            for (int i = 0; i < coefficients.Length; i++) {
                center += coefficients[i]*basis[i + 1];
            }
            if (center <= MinimumDenominator + slack || ++visited > 25000) {
                return null;
            }
            Real u = du*box.HalfU, v = dv*box.HalfV;
            Real bound = center - u - v - slack;
            if (bound >= MinimumDenominator) {
                certified = Real.Min(certified, bound);
            }
            else {
                pending.Push(box.Half(u >= v, -1));
                pending.Push(box.Half(u >= v, 1));
            }
        }
        return certified;
    }

    private readonly record struct Box(Real U, Real V, Real HalfU, Real HalfV) {
        public Box Half(bool splitU, int sign) => splitU
            ? new Box(U + sign*HalfU/2, V, HalfU/2, HalfV)
            : new Box(U, V + sign*HalfV/2, HalfU, HalfV/2);
    }
}
