using MultiPrecision;
using System.Globalization;
using System.Text.Json;

namespace SphereTriangleDivisionMP;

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

                Console.WriteLine($"\n===== N={n} =====");
                Console.WriteLine(inputPath is null ? "initialization: Polar" : $"input: {inputPath}");
                DivisionResult<Pow2.N32>? input = inputPath is null ? null : DivisionResultJson.Load(inputPath);

                if (input is not null && input.Value.N != n) {
                    throw new ArgumentException($"The subdivision count in {inputPath} disagrees with its file name.");
                }

                SymmetricLattice<Pow2.N32> lattice = new(n);
                OptimizationResult result = AreaOptimizer.Optimize(lattice, input?.Positions, config);
                Console.WriteLine($"{result.Message} after {result.Iterations} accepted steps.");
                Console.WriteLine($"scaled gradient {result.InitialScaledGradient:e5} -> {result.ScaledGradient:e5}");
                Console.WriteLine($"planar CV {100 * result.InitialCv:e12}% -> {100 * result.Cv:e12}%");
                if (!result.Converged) {
                    converged = false;
                    Console.Error.WriteLine($"N={n}: no converged result was written.");
                    continue;
                }

                MultiPrecision<Pow2.N32>[] areas = SphericalGeometry.ComputeTriangleAreas(result.Positions, lattice.TriangleKeys);
                MultiPrecision<Pow2.N32> sphericalCv = StatisticsUtil.StdDevPopulation(areas) / areas.Average();
                DivisionResultJson.Save(output, lattice, result.Positions);
                Console.WriteLine($"spherical CV {100 * sphericalCv:e12}%, min={areas.Min():e12}, max={areas.Max():e12}");
                Console.WriteLine($"saved {output}");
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
