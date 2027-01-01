using DoubleDouble;

namespace SphereTriangleDivisionHP;

internal readonly record struct DivisionResult(int N, Vector3D[,] Positions);
internal readonly record struct OptimizationResult(Vector3D[,] Positions, int Iterations, bool Converged,
    string Message, qdouble InitialCv, qdouble Cv, qdouble ScaledGradient);
internal readonly record struct TriangleKey(LatticeKey A, LatticeKey B, LatticeKey C);
internal readonly record struct LatticeKey(int I, int J);
