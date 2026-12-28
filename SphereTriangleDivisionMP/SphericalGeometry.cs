using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal static class SphericalGeometry {
    public static readonly MultiPrecision<Pow2.N16> AreaEps = "1e-308";

    public static MultiPrecision<Pow2.N16>[] ComputeTriangleAreas(Vector<Pow2.N16>[,] positions, TriangleKey[] triangleKeys) {
        MultiPrecision<Pow2.N16>[] areas = new MultiPrecision<Pow2.N16>[triangleKeys.Length];

        for (int i = 0; i < triangleKeys.Length; i++) {
            TriangleKey tri = triangleKeys[i];
            areas[i] = SphericalTriangleArea(
                GridArrayUtil.RequirePoint(positions, tri.A),
                GridArrayUtil.RequirePoint(positions, tri.B),
                GridArrayUtil.RequirePoint(positions, tri.C)
            );
        }

        return areas;
    }

    public static MultiPrecision<Pow2.N16> SphericalTriangleArea(Vector<Pow2.N16> a, Vector<Pow2.N16> b, Vector<Pow2.N16> c) {
        a = Normalize(a);
        b = Normalize(b);
        c = Normalize(c);

        MultiPrecision<Pow2.N16> det = MultiPrecision<Pow2.N16>.Abs(Vector<Pow2.N16>.Dot(a, Vector<Pow2.N16>.Cross(b, c)));
        MultiPrecision<Pow2.N16> denom = 1d + Vector<Pow2.N16>.Dot(a, b) + Vector<Pow2.N16>.Dot(b, c) + Vector<Pow2.N16>.Dot(c, a);

        return 2d * MultiPrecision<Pow2.N16>.Atan2(det, MultiPrecision<Pow2.N16>.Max(denom, AreaEps));
    }

    public static Vector<Pow2.N16> Normalize(Vector<Pow2.N16> v) {
        if (v.Norm <= 0d) {
            throw new InvalidOperationException("zero vector cannot be normalized");
        }

        return v.Normal;
    }
}
