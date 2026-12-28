using DoubleDoubleGeometry.Geometry3D;

namespace SphereTriangleDivisionHP;

internal static class GridArrayUtil {
    public static Vector3D[,] CreateZeroFilled(int ni, int nj) {
        Vector3D[,] grid = new Vector3D[ni, nj];

        for (int i = 0; i < ni; i++) {
            for (int j = 0; j < nj; j++) {
                grid[i, j] = Vector3D.Zero;
            }
        }

        return grid;
    }

    public static Vector3D RequirePoint(Vector3D[,] positions, LatticeKey key) => positions[key.I, key.J];
}
