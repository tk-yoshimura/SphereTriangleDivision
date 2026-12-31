using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal static class SphericalGeometry {
    public static readonly MultiPrecision<Pow2.N32> AreaEps = "1e-308";

    public static MultiPrecision<Pow2.N32>[] ComputeTriangleAreas(Vector<Pow2.N32>[,] positions, TriangleKey[] triangleKeys) {
        MultiPrecision<Pow2.N32>[] areas = new MultiPrecision<Pow2.N32>[triangleKeys.Length];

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

    public static MultiPrecision<Pow2.N32> SphericalTriangleArea(Vector<Pow2.N32> a, Vector<Pow2.N32> b, Vector<Pow2.N32> c) {
        a = Normalize(a);
        b = Normalize(b);
        c = Normalize(c);

        MultiPrecision<Pow2.N32> det = MultiPrecision<Pow2.N32>.Abs(Vector<Pow2.N32>.Dot(a, Vector<Pow2.N32>.Cross(b, c)));
        MultiPrecision<Pow2.N32> denom = 1d + Vector<Pow2.N32>.Dot(a, b) + Vector<Pow2.N32>.Dot(b, c) + Vector<Pow2.N32>.Dot(c, a);

        return 2d * MultiPrecision<Pow2.N32>.Atan2(det, MultiPrecision<Pow2.N32>.Max(denom, AreaEps));
    }

    public static Vector<TPrecision> Normalize<TPrecision>(Vector<TPrecision> v) where TPrecision : struct, IConstant {
        if (v.Norm <= 0d) {
            throw new InvalidOperationException("zero vector cannot be normalized");
        }

        return v.Normal;
    }
}
