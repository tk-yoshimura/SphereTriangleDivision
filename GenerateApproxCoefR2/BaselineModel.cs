using System.Text.Json;
using Point = MultiPrecisionAlgebra.Vector<MultiPrecision.Pow2.N16>;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal sealed class BaselineModel {
    private readonly Real[] boundary;
    private readonly Real[] interior;

    public BaselineModel(string path, int firstN, int lastN) {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(path));
        JsonElement root = document.RootElement;
        if (root.GetProperty("training_first_n").GetInt32() != firstN ||
            root.GetProperty("training_last_n").GetInt32() != lastN ||
            root.GetProperty("resolution_scale").GetInt32() != DisplacementFit.ResolutionScale ||
            !CountsMatch(root, "boundary_counts", DisplacementFit.BoundaryCounts) ||
            !CountsMatch(root, "interior_resolution_counts", DisplacementFit.InteriorResolutionCounts) ||
            root.GetProperty("interior_corner_terms").GetInt32() != DisplacementFit.InteriorCornerTerms ||
            !TermsMatch(root, "interior_invariants", DisplacementFit.InteriorInvariants) ||
            !TermsMatch(root, "interior_resolution_terms", DisplacementFit.InteriorResolutionTerms)) {
            throw new ArgumentException("The baseline coefficients use a different model or training range.");
        }
        boundary = ReadCoefficients(root, "boundary", DisplacementFit.BoundaryCounts.Sum());
        interior = ReadCoefficients(root, "interior", 2*DisplacementFit.InteriorInvariants.Length +
            DisplacementFit.InteriorCornerTerms + DisplacementFit.InteriorResolutionCounts.Sum());
    }

    public Point Displacement(int n, int i, int j, int k, Point w0, Real[] powers) {
        if (i == 0) {
            Real shift = Dot(DisplacementFit.BoundaryRow((Real)j / n, powers), boundary);
            Real theta = Real.Atan2(w0.Y, w0.Z) + shift;
            Real y = Real.Sin(theta), z = Real.Cos(theta);
            return new Point(Real.Zero, y / (y + z) - w0.Y, z / (y + z) - w0.Z);
        }

        // The saved model multiplies the initial plane weights by exp(phi), then normalizes.
        Real[][] basis = DisplacementFit.InteriorBasis(n, i, j, k, powers);
        Real xw = w0.X * Real.Exp(Dot(basis[0], interior));
        Real yw = w0.Y * Real.Exp(Dot(basis[1], interior));
        Real zw = w0.Z * Real.Exp(Dot(basis[2], interior));
        return Project(new Point(xw, yw, zw)) - w0;
    }

    public static Point Project(Point point) => point / (point.X + point.Y + point.Z);

    private static Real Dot(Real[] a, Real[] b) {
        Real sum = Real.Zero;
        for (int i = 0; i < a.Length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    private static bool CountsMatch(JsonElement root, string key, int[] expected) =>
        root.GetProperty(key).EnumerateArray().Select(item => item.GetInt32()).SequenceEqual(expected);

    private static bool TermsMatch(JsonElement root, string key, string[] expected) =>
        root.GetProperty(key).EnumerateArray().Select(item => item.GetString()).SequenceEqual(expected);

    private static Real[] ReadCoefficients(JsonElement root, string key, int count) {
        Real[] coefficients = [.. root.GetProperty(key).EnumerateArray()
            .Select(item => Real.Parse(item.GetString()!))];
        if (coefficients.Length != count || coefficients.Any(value => !Real.IsFinite(value))) {
            throw new ArgumentException($"Invalid baseline {key} coefficients.");
        }
        return coefficients;
    }
}
