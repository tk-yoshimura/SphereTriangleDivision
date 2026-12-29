using System.Globalization;
using System.Text.Json;
using SphereTriangleDivisionMP;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N16>;

namespace GenerateApproxCoefR2;

internal static class Program {
    private const int FirstN = 4;
    private const int LastN = 128;

    private static int Main(string[] args) {
        bool interpolate = args is ["interpolate", ..];
        bool compact = args is ["compact", ..];
        bool rational = args is ["rational", ..];
        bool help = args is ["--help"] or ["-h"] or ["rational", "--help"] or ["rational", "-h"];
        bool invalid = !rational && args.Length > (interpolate ? 5 : compact ? 4 : 2);
        if (help || invalid) {
            Console.WriteLine("GenerateApproxCoefR2 [multiprecision-input-directory [output-json]]");
            Console.WriteLine("GenerateApproxCoefR2 interpolate [multiprecision-input-directory [validation-directory [output-json [baseline-json]]]]");
            Console.WriteLine("GenerateApproxCoefR2 compact [multiprecision-input-directory [validation-directory [output-json]]]");
            Console.WriteLine("GenerateApproxCoefR2 rational [multiprecision-input-directory [validation-directory [output-json [compact-json]]]] [--trials COUNT] [--max-coefficients COUNT]");
            return invalid ? 1 : 0;
        }

        try {
            if (rational) {
                RunRational(args);
                return 0;
            }
            if (compact) {
                InterpolationComparison.RunCompact(
                    args.ElementAtOrDefault(1) ?? "results_multiprecision",
                    args.ElementAtOrDefault(2) ?? "results_high_precision",
                    args.ElementAtOrDefault(3) ?? "GenerateApproxCoefR2/compact_interpolation.json");
                return 0;
            }
            if (interpolate) {
                InterpolationComparison.Run(
                    args.ElementAtOrDefault(1) ?? "results_multiprecision",
                    args.ElementAtOrDefault(2) ?? "results_high_precision",
                    args.ElementAtOrDefault(3) ?? "GenerateApproxCoefR2/interpolation.json",
                    args.ElementAtOrDefault(4) ?? "GenerateApproxCoef/coefficients.json");
                return 0;
            }

            string input = args.Length >= 1 ? args[0] : "results_multiprecision";
            string output = Path.GetFullPath(args.Length >= 2 ? args[1] : "GenerateApproxCoefR2/coefficients.json");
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

    private static void RunRational(string[] args) {
        RationalSearchLimits limits = new();
        List<string> paths = [];
        HashSet<string> options = new(StringComparer.Ordinal);
        for (int i = 1; i < args.Length; i++) {
            string arg = args[i];
            if (!arg.StartsWith("--", StringComparison.Ordinal)) {
                paths.Add(arg);
                continue;
            }
            if (arg is not ("--trials" or "--max-coefficients") || !options.Add(arg)) {
                throw new ArgumentException($"Unrecognized or repeated option {arg}.");
            }
            if (++i == args.Length || !int.TryParse(args[i], NumberStyles.None, CultureInfo.InvariantCulture, out int count)) {
                throw new ArgumentException($"Specify a positive whole number for {arg}.");
            }
            limits = arg == "--trials" ? limits with { Trials = count } : limits with { MaxCoefficients = count };
        }
        if (paths.Count > 4) {
            throw new ArgumentException("The rational command accepts at most four paths.");
        }

        InterpolationComparison.RunRational(
            paths.ElementAtOrDefault(0) ?? "results_multiprecision",
            paths.ElementAtOrDefault(1) ?? "results_high_precision",
            paths.ElementAtOrDefault(2) ?? "GenerateApproxCoefR2/rational_interpolation.json",
            paths.ElementAtOrDefault(3) ?? "GenerateApproxCoefR2/compact_interpolation.json",
            limits);
    }

    internal static string Format(Real value) => value.ToString("e149", CultureInfo.InvariantCulture);
}
