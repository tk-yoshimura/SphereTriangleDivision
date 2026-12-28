using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal static class GridArrayUtil {
    public static Vector<Pow2.N16>[,] CreateZeroFilled(int ni, int nj) {
        Vector<Pow2.N16>[,] grid = new Vector<Pow2.N16>[ni, nj];

        for (int i = 0; i < ni; i++) {
            for (int j = 0; j < nj; j++) {
                grid[i, j] = (0, 0, 0);
            }
        }

        return grid;
    }

    public static Vector<Pow2.N16> RequirePoint(Vector<Pow2.N16>[,] positions, LatticeKey key) => positions[key.I, key.J];
}
