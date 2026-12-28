using System.Globalization;
using System.Text.Json;
using SphereTriangleDivisionMP;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoef;

internal static class Program {
    private const int FirstN = 4;
    private const int LastN = 128;

    private static int Main(string[] args) {
        if (args.Length > 2 || args is ["--help"] or ["-h"]) {
            Console.WriteLine("GenerateApproxCoef [multiprecision-input-directory [output-json]]");
            return args.Length > 2 ? 1 : 0;
        }

        try {
            string input = args.Length >= 1 ? args[0] : "results_multiprecision";
            string output = Path.GetFullPath(args.Length >= 2 ? args[1] : "GenerateApproxCoef/coefficients.json");
            DisplacementFit[] parts = new DisplacementFit[LastN - FirstN + 1];
            ParallelOptions options = new() { MaxDegreeOfParallelism = Math.Min(4, Environment.ProcessorCount) };
            Parallel.For(FirstN, LastN + 1, options, n => {
                string file = Path.GetFullPath(Path.Combine(input, $"division_result_{n}.json"));
                if (string.Equals(file, output, OperatingSystem.IsWindows()
                    ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal)) {
                    throw new ArgumentException("Choose an output file separate from the input meshes.");
                }
                DivisionResult mesh = DivisionResultJson.Load(file);
                if (mesh.N != n) {
                    throw new ArgumentException($"Subdivision in {file} disagrees with its filename.");
                }
                DisplacementFit part = new();
                part.AddMesh(mesh);
                parts[n - FirstN] = part;
            });
            // Merge by N for reproducible rounding independently of worker order.
            DisplacementFit fit = new();
            foreach (DisplacementFit part in parts) {
                fit.Merge(part);
            }

            (Real[] boundary, Real[] interior) = fit.Solve();
            var report = new {
                training_first_n = FirstN,
                training_last_n = LastN,
                mantissa_bits = 512,
                resolution_scale = DisplacementFit.ResolutionScale,
                boundary_counts = DisplacementFit.BoundaryCounts,
                interior_invariants = DisplacementFit.InteriorInvariants,
                interior_corner_terms = DisplacementFit.InteriorCornerTerms,
                interior_resolution_terms = DisplacementFit.InteriorResolutionTerms,
                interior_resolution_counts = DisplacementFit.InteriorResolutionCounts,
                boundary = boundary.Select(Format),
                interior = interior.Select(Format),
            };
            Directory.CreateDirectory(Path.GetDirectoryName(output)!);
            File.WriteAllText(output, JsonSerializer.Serialize(report,
                new JsonSerializerOptions { WriteIndented = true }) + "\n");
            Console.WriteLine($"Fitted {boundary.Length} boundary and {interior.Length} interior coefficients from N={FirstN}..{LastN}.");
            Console.WriteLine($"Saved {output}");
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or IOException or JsonException
                                   or KeyNotFoundException or InvalidOperationException or OverflowException or AggregateException) {
            Console.Error.WriteLine(ex.GetBaseException().Message);
            return 1;
        }
    }

    private static string Format(Real value) => value.ToString("e149", CultureInfo.InvariantCulture);
}
