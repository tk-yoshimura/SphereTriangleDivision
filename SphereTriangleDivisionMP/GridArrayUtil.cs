using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal static class GridArrayUtil {
    public static Vector<TPrecision>[,] CreateZeroFilled<TPrecision>(int ni, int nj) where TPrecision : struct, IConstant {
        Vector<TPrecision>[,] grid = new Vector<TPrecision>[ni, nj];

        for (int i = 0; i < ni; i++) {
            for (int j = 0; j < nj; j++) {
                grid[i, j] = (0, 0, 0);
            }
        }

        return grid;
    }

    public static Vector<TPrecision> RequirePoint<TPrecision>(Vector<TPrecision>[,] positions, LatticeKey key) where TPrecision : struct, IConstant => positions[key.I, key.J];
}
