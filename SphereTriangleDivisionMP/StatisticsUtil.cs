using MultiPrecision;
using MultiPrecisionAlgebra;
namespace SphereTriangleDivisionMP;

internal static class StatisticsUtil {
    public static MultiPrecision<Pow2.N32> StdDevPopulation(IReadOnlyList<MultiPrecision<Pow2.N32>> values) {
        MultiPrecision<Pow2.N32> mean = values.Average();
        MultiPrecision<Pow2.N32> squareMean = values.Select(v => MultiPrecision<Pow2.N32>.Square(v - mean)).Average();

        return MultiPrecision<Pow2.N32>.Sqrt(squareMean);
    }
}
