namespace SphereTriangleDivisionHP;

internal static class LatticeGrid {
    public static LatticeKey[] BuildPointKeys(int n) {
        List<LatticeKey> keys = [];

        for (int i = 0; i <= n; i++) {
            for (int j = 0; j <= n - i; j++) {
                keys.Add(new LatticeKey(i, j));
            }
        }

        return keys.ToArray();
    }

    public static TriangleKey[] BuildTriangleKeys(int n) {
        List<TriangleKey> triangles = [];

        for (int i = 0; i <= n - 1; i++) {
            for (int j = 0; j <= n - 1 - i; j++) {
                int k = n - i - j;
                LatticeKey a = new(i, j);
                LatticeKey b = new(i + 1, j);
                LatticeKey c = new(i, j + 1);
                triangles.Add(new TriangleKey(a, b, c));

                if (k >= 2) {
                    LatticeKey d = new(i + 1, j + 1);
                    triangles.Add(new TriangleKey(b, d, c));
                }
            }
        }

        return triangles.ToArray();
    }
}
