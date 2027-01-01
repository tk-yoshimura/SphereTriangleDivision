using DoubleDouble;

namespace SphereTriangleDivisionHP;

internal static class SphericalGeometry {
    public static readonly qdouble AreaEps = "1e-60";

    public static qdouble[] ComputeTriangleAreas(Vector3D[,] positions, TriangleKey[] triangleKeys) {
        qdouble[] areas = new qdouble[triangleKeys.Length];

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

    public static qdouble SphericalTriangleArea(Vector3D a, Vector3D b, Vector3D c) {
        a = Normalize(a);
        b = Normalize(b);
        c = Normalize(c);

        qdouble det = qdouble.Abs(Vector3D.Dot(a, Vector3D.Cross(b, c)));
        qdouble denom = 1d + Vector3D.Dot(a, b) + Vector3D.Dot(b, c) + Vector3D.Dot(c, a);

        return 2d * qdouble.Atan2(det, qdouble.Max(denom, AreaEps));
    }

    public static Vector3D Normalize(Vector3D v) {
        qdouble norm = v.Norm;
        if (norm <= 0d) {
            throw new InvalidOperationException("zero vector cannot be normalized");
        }

        return v / norm;
    }
}
