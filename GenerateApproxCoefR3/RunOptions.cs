using System.Globalization;
using GenerateApproxCoefR2;

namespace GenerateApproxCoefR3;

internal enum SpaceWarp { Linear, SquareRoot, Stretch }
internal enum FitObjective { Displacement, Quotient }

internal sealed record Configuration(int NumeratorDegree, int Denominator, int Order, SpaceWarp Warp, FitObjective Objective) {
    public int[] Degrees => Order switch {
        0 => [NumeratorDegree],
        1 => [NumeratorDegree, FirstCorrectionDegree],
        _ => [NumeratorDegree, FirstCorrectionDegree, Math.Clamp(NumeratorDegree - 3, 0, 2)],
    };
    public int CoefficientCount => 2 * Degrees.Sum(SpatialBasis.Count) + SpatialBasis.Count(Denominator) - 1;
    private int FirstCorrectionDegree => Math.Clamp(NumeratorDegree - 1, 0, 4);
}

internal sealed record RunOptions(
    string Input = "results_high_precision", string Output = "results_series_search/high_precision",
    int MinN = 4, int MaxN = 64, int HoldoutCount = 9, int MaxNumeratorDegree = 7, int MaxDenominatorDegree = 2,
    int MaxOrder = 2, SpaceWarp Warp = SpaceWarp.Linear, FitObjective Objective = FitObjective.Displacement,
    bool PrepareOnly = false, bool DumpOnly = false) {
    public int[] ValidationN { get; init; } = [];
    public string? Csv { get; init; }
    public string[] ValidationCsv { get; init; } = [];

    public int MinNumeratorDegree => Math.Min(1, MaxNumeratorDegree);
    public int MinOrder => Math.Min(1, MaxOrder);

    public const string Usage = """
        GenerateApproxCoefR3 [--input DIRECTORY] [--output DIRECTORY] [--min-n N] [--max-n N]
                             [--max-order ORDER] [--max-numerator-degree DEGREE] [--max-denominator-degree DEGREE]
                             [--holdout-count COUNT] [--validation-n N1,N2,...]
                             [--warp Linear|SquareRoot|Stretch] [--objective Displacement|Quotient]
                             [--dump-only | --prepare-only]

        Defaults: results_high_precision, N=4..64, last 9 subdivisions held out, maximum degrees 7 and 2, maximum inverse-N order 2.
        --dump-only writes the transformed sample CSV and exits before search.
        --prepare-only reports the candidate grid and equation counts and exits before fitting.
        --csv PATH can read an already transformed table; --validation-csv PATH may be repeated.
        """;

    public static RunOptions Parse(string[] args) {
        RunOptions options = new();
        if (args.Length >= 2 && !args[0].StartsWith('-')) {
            return options with { Csv = args[0], Output = args[1], ValidationCsv = args[2..] };
        }

        List<string> validationCsv = [];
        HashSet<string> seen = new(StringComparer.Ordinal);
        for (int i = 0; i < args.Length;) {
            string name = args[i++];
            if (!seen.Add(name) && name != "--validation-csv") {
                throw new ArgumentException($"Specify {name} only once.");
            }
            if (name == "--prepare-only") {
                options = options with { PrepareOnly = true };
                continue;
            }
            if (name == "--dump-only") {
                options = options with { DumpOnly = true };
                continue;
            }
            if (i == args.Length) {
                throw new ArgumentException($"A value is required for {name}.");
            }
            string value = args[i++];
            if (name == "--validation-csv") {
                validationCsv.Add(value);
                continue;
            }
            options = name switch {
                "--input" => options with { Input = value },
                "--output" => options with { Output = value },
                "--csv" => options with { Csv = value },
                "--min-n" => options with { MinN = ReadInteger(value, name, 1, int.MaxValue - 1) },
                "--max-n" => options with { MaxN = ReadInteger(value, name, 1, int.MaxValue - 1) },
                "--max-order" => options with { MaxOrder = ReadInteger(value, name, 0, 2) },
                "--max-numerator-degree" => options with { MaxNumeratorDegree = ReadInteger(value, name, 0, 20) },
                "--max-denominator-degree" => options with { MaxDenominatorDegree = ReadInteger(value, name, 0, 12) },
                "--holdout-count" => options with { HoldoutCount = ReadInteger(value, name, 0, int.MaxValue) },
                "--validation-n" => options with { ValidationN = ReadList(value, name, 1, int.MaxValue - 1) },
                "--warp" => options with { Warp = ReadEnum<SpaceWarp>(value, name) },
                "--objective" => options with { Objective = ReadEnum<FitObjective>(value, name) },
                _ => throw new ArgumentException($"Unknown option {name}."),
            };
        }
        if (options.MinN > options.MaxN) {
            throw new ArgumentException("--min-n must be less than or equal to --max-n.");
        }
        if (options.Csv is not null && (seen.Contains("--min-n") || seen.Contains("--max-n"))) {
            throw new ArgumentException("The subdivision range for --csv comes from the table.");
        }
        if (options.DumpOnly && options.PrepareOnly) {
            throw new ArgumentException("Specify only one of --dump-only and --prepare-only.");
        }
        return options with { ValidationCsv = [.. validationCsv] };
    }

    private static int[] ReadList(string value, string name, int min, int max) =>
        [.. value.Split(',').Select(item => ReadInteger(item, name, min, max))];

    private static int ReadInteger(string value, string name, int min, int max) =>
        int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int number) && number >= min && number <= max
            ? number : throw new ArgumentException($"{name} expects an integer in [{min}, {max}].");

    private static T ReadEnum<T>(string value, string name) where T : struct, Enum =>
        Enum.GetNames<T>().Contains(value, StringComparer.OrdinalIgnoreCase)
            ? Enum.Parse<T>(value, ignoreCase: true) : throw new ArgumentException($"{name} expects {string.Join(" or ", Enum.GetNames<T>())}.");
}
