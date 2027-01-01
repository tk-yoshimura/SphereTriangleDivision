using DoubleDouble;

namespace SphereTriangleDivisionHP;

internal static class StatisticsUtil {
    public static qdouble StdDevPopulation(IReadOnlyList<qdouble> values) {
        qdouble mean = values.Average();
        qdouble squareMean = values.Select(v => qdouble.Square(v - mean)).Average();

        return qdouble.Sqrt(squareMean);
    }
}
