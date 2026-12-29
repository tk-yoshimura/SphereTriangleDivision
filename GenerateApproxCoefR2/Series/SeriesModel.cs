namespace GenerateApproxCoefR2;

internal sealed record RationalShape(int NumeratorDegree, int DenominatorDegree) {
    public int NumeratorTerms => SpatialBasis.Count(NumeratorDegree);
    public int DenominatorTerms => SpatialBasis.Count(DenominatorDegree) - 1;
    public int Coefficients => 2*NumeratorTerms + DenominatorTerms;
}

internal readonly record struct JacobianBlock(int Start, int Count, int BasisStart);
internal readonly record struct Derivative(double X, double Y);
internal readonly record struct Prediction(double X, double Y);
internal sealed record FitError(double Rms, double RelativeRmsPercent);

internal sealed class SeriesLayout {
    public RationalShape[] Shapes { get; }
    public JacobianBlock[] Blocks { get; }
    public int Count { get; }

    public SeriesLayout(RationalShape[] shapes) {
        Shapes = shapes;
        Blocks = new JacobianBlock[3*shapes.Length];
        int offset = 0;
        for (int k = 0; k < shapes.Length; k++) {
            RationalShape shape = shapes[k];
            Blocks[3*k] = new JacobianBlock(offset, shape.NumeratorTerms, 0);
            offset += shape.NumeratorTerms;
            Blocks[3*k + 1] = new JacobianBlock(offset, shape.NumeratorTerms, 0);
            offset += shape.NumeratorTerms;
            Blocks[3*k + 2] = new JacobianBlock(offset, shape.DenominatorTerms, 1);
            offset += shape.DenominatorTerms;
        }
        Count = offset;
    }
}

internal sealed class SeriesModel(SeriesLayout layout, double[] coefficients) {
    public const double MinimumDenominator = 0.05;
    public const double InvSqrt2 = 0.7071067811865475244;
    public const double InvSqrt6 = 0.4082482904638630164;
    public SeriesLayout Layout { get; } = layout;
    public double[] Coefficients { get; } = coefficients;

    public static SeriesModel Append(SeriesModel? previous, RationalShape shape) {
        RationalShape[] shapes = previous is null ? [shape] : [.. previous.Layout.Shapes, shape];
        SeriesLayout next = new(shapes);
        double[] coefficients = new double[next.Count];
        previous?.Coefficients.CopyTo(coefficients, 0);
        return new SeriesModel(next, coefficients);
    }

    public SeriesModel ExtendLastDenominator() {
        RationalShape[] shapes = (RationalShape[])Layout.Shapes.Clone();
        RationalShape last = shapes[^1];
        shapes[^1] = last with { DenominatorDegree = last.DenominatorDegree + 1 };
        SeriesLayout next = new(shapes);
        double[] coefficients = new double[next.Count];
        Coefficients.CopyTo(coefficients, 0);
        return new SeriesModel(next, coefficients);
    }

    public Prediction Predict(SeriesSample sample, Span<Derivative> derivatives = default) {
        double ex = 0, ey = 0;
        for (int k = 0; k < Layout.Shapes.Length; k++) {
            int block = 3*k;
            double q = 1 + Dot(Layout.Blocks[block + 2], sample.Basis);
            if (!(q >= MinimumDenominator)) {
                return new Prediction(double.NaN, double.NaN);
            }
            double power = sample.Powers[k] / q;
            double ax = power*sample.XFactor, ay = power*sample.YFactor;
            double x = ax*Dot(Layout.Blocks[block], sample.Basis);
            double y = ay*Dot(Layout.Blocks[block + 1], sample.Basis);
            double a = x*InvSqrt2, b = (sample.V*x + y)*InvSqrt6;
            ex += a;
            ey += b;
            if (!derivatives.IsEmpty) {
                derivatives[block] = new Derivative(ax*InvSqrt2, sample.V*ax*InvSqrt6);
                derivatives[block + 1] = new Derivative(0, ay*InvSqrt6);
                derivatives[block + 2] = new Derivative(-a/q, -b/q);
            }
        }
        return new Prediction(ex, ey);
    }

    private double Dot(JacobianBlock block, double[] basis) {
        double sum = 0;
        for (int i = 0; i < block.Count; i++) {
            sum += Coefficients[block.Start + i] * basis[block.BasisStart + i];
        }
        return sum;
    }

    public FitError Measure(SeriesSample[] samples) {
        double loss = 0, signal = 0, weight = 0;
        foreach (SeriesSample sample in samples) {
            var (x, y) = Predict(sample);
            double dx = x - sample.TargetX, dy = y - sample.TargetY;
            loss += dx*dx + dy*dy;
            signal += sample.TargetX*sample.TargetX + sample.TargetY*sample.TargetY;
            weight += sample.Weight;
        }
        return new FitError(Math.Sqrt(loss / weight), 100*Math.Sqrt(loss / signal));
    }

    public double[]? DenominatorBounds() {
        double[] bounds = new double[Layout.Shapes.Length];
        for (int k = 0; k < bounds.Length; k++) {
            JacobianBlock block = Layout.Blocks[3*k + 2];
            int degree = Layout.Shapes[k].DenominatorDegree;
            double? bound = LowerBound(degree, Coefficients.AsSpan(block.Start, block.Count));
            if (bound is null) {
                return null;
            }
            bounds[k] = bound.Value;
        }
        return bounds;
    }

    private static double? LowerBound(int degree, ReadOnlySpan<double> coefficients) {
        if (degree == 0) {
            return 1;
        }
        double magnitude = 0, du = 0, dv = 0;
        int index = 0;
        foreach (var (a, b) in SpatialBasis.Terms(degree).Skip(1)) {
            double c = Math.Abs(coefficients[index++]);
            magnitude += c;
            du += 2*c*a*a;
            dv += 2*c*b*b;
        }
        if (!double.IsFinite(magnitude)) {
            return null;
        }

        double slack = 1e-11*(1 + magnitude);
        if (1 - magnitude - slack >= MinimumDenominator) {
            return 1 - magnitude - slack;
        }

        // |T'_a| <= a² on [-1,1], giving a lower bound on each subrectangle.
        Stack<Box> pending = new();
        pending.Push(new Box(0.5, 0.5, 0.5, 0.5));
        int visited = 0;
        double certified = double.PositiveInfinity;
        while (pending.TryPop(out Box box)) {
            double[] basis = SpatialBasis.Evaluate(box.U, box.V, degree);
            double center = 1;
            for (int i = 0; i < coefficients.Length; i++) {
                center += coefficients[i]*basis[i + 1];
            }
            if (center <= MinimumDenominator + slack || ++visited > 25000) {
                return null;
            }
            double u = du*box.HalfU, v = dv*box.HalfV;
            double bound = center - u - v - slack;
            if (bound >= MinimumDenominator) {
                certified = Math.Min(certified, bound);
            }
            else {
                pending.Push(box.Half(u >= v, -1));
                pending.Push(box.Half(u >= v, 1));
            }
        }
        return certified;
    }

    private readonly record struct Box(double U, double V, double HalfU, double HalfV) {
        public Box Half(bool splitU, int sign) => splitU
            ? new Box(U + sign*HalfU/2, V, HalfU/2, HalfV)
            : new Box(U, V + sign*HalfV/2, HalfU, HalfV/2);
    }
}
