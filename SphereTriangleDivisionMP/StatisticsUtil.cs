using MultiPrecision;
using MultiPrecisionAlgebra;
namespace SphereTriangleDivisionMP;

internal static class StatisticsUtil {
    public static MultiPrecision<Pow2.N16> StdDevPopulation(IReadOnlyList<MultiPrecision<Pow2.N16>> values) {
        MultiPrecision<Pow2.N16> mean = values.Average();
        MultiPrecision<Pow2.N16> squareMean = values.Select(v => MultiPrecision<Pow2.N16>.Square(v - mean)).Average();

        return MultiPrecision<Pow2.N16>.Sqrt(squareMean);
    }
}
