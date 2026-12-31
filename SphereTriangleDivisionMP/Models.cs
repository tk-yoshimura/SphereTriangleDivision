using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal readonly record struct DivisionResult<TPrecision>(int N, Vector<TPrecision>[,] Positions) where TPrecision : struct, IConstant;
internal readonly record struct OptimizationResult(Vector<Pow2.N32>[,] Positions, int Iterations, bool Converged,
    string Message, MultiPrecision<Pow2.N32> InitialCv, MultiPrecision<Pow2.N32> Cv,
    MultiPrecision<Pow2.N32> InitialScaledGradient, MultiPrecision<Pow2.N32> ScaledGradient);
internal readonly record struct TriangleKey(LatticeKey A, LatticeKey B, LatticeKey C);
internal readonly record struct LatticeKey(int I, int J);
