using DoubleDouble;
using DoubleDoubleGeometry.Geometry3D;

namespace SphereTriangleDivisionHP;

internal readonly record struct DivisionResult(int N, Vector3D[,] Positions);
internal readonly record struct OptimizationResult(Vector3D[,] Positions, int Iterations, bool Converged,
    string Message, ddouble InitialCv, ddouble Cv, ddouble ScaledGradient);
internal readonly record struct TriangleKey(LatticeKey A, LatticeKey B, LatticeKey C);
internal readonly record struct LatticeKey(int I, int J);
