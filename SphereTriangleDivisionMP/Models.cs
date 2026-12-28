using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal readonly record struct DivisionResult(int N, Vector<Pow2.N16>[,] Positions);
internal readonly record struct OptimizationResult(Vector<Pow2.N16>[,] Positions, int Iterations, bool Converged,
    string Message, MultiPrecision<Pow2.N16> InitialCv, MultiPrecision<Pow2.N16> Cv,
    MultiPrecision<Pow2.N16> InitialScaledGradient, MultiPrecision<Pow2.N16> ScaledGradient);
internal readonly record struct TriangleKey(LatticeKey A, LatticeKey B, LatticeKey C);
internal readonly record struct LatticeKey(int I, int J);
