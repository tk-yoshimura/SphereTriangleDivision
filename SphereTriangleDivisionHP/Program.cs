using DoubleDouble;
using System.Globalization;
using System.Text.Json;

namespace SphereTriangleDivisionHP;

internal static class Program {
    private static int Main(string[] args) {
        if (args is ["--help"] or ["-h"]) {
            Console.WriteLine(Config.Usage);
            return 0;
        }

        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

        try {
            Config config = Config.Parse(args);
            bool converged = true;

            foreach ((int n, string? inputPath) in FileSelection.Select(config)) {
                string output = Path.Combine(config.OutputDir, $"division_result_{n}.json");

                if (string.Equals(inputPath, output, OperatingSystem.IsWindows()
                    ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal)) {
                    throw new ArgumentException($"Choose a separate output directory to preserve {inputPath}.");
                }

                DivisionResult? input = inputPath is null ? null : DivisionResultJson.Load(inputPath);

                if (input is not null && input.Value.N != n) {
                    throw new ArgumentException($"The subdivision count in {inputPath} disagrees with its file name.");
                }

                Console.WriteLine($"\n===== N={n} =====");

                SymmetricLattice lattice = new(n);
                OptimizationResult result = AreaOptimizer.Optimize(lattice, input?.Positions, config);
                ddouble[] areas = SphericalGeometry.ComputeTriangleAreas(result.Positions, lattice.TriangleKeys);
                ddouble sphericalCv = StatisticsUtil.StdDevPopulation(areas) / areas.Average();
                DivisionResultJson.Save(output, n, result.Positions);

                Console.WriteLine($"{result.Message} after {result.Iterations} accepted steps (scaled gradient {(double)result.ScaledGradient:G6}).");
                Console.WriteLine($"planar CV {(double)(100 * result.InitialCv):G12}% -> {(double)(100 * result.Cv):G12}%");
                Console.WriteLine($"spherical CV {(double)(100 * sphericalCv):G12}%, min={(double)areas.Min():G12}, max={(double)areas.Max():G12}");
                Console.WriteLine($"saved {output}");

                converged &= result.Converged;
            }

            return converged ? 0 : 2;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or IOException or JsonException
                                   or KeyNotFoundException or InvalidOperationException or OverflowException) {

            Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }
}
