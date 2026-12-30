using System.Globalization;
using GenerateApproxCoefR2;

namespace GenerateApproxCoefR3;

internal enum SpaceWarp { Linear, SquareRoot, Stretch }
internal enum FitObjective { Displacement, Quotient }

internal sealed record Configuration(int D0 = 5, int D1 = 4, int D2 = 2, int Denominator = 2,
    SpaceWarp Warp = SpaceWarp.Linear, FitObjective Objective = FitObjective.Displacement) {
    public int[] Degrees => [D0, D1, D2];
    public int CoefficientCount => 2 * Degrees.Sum(SpatialBasis.Count) + SpatialBasis.Count(Denominator) - 1;
}

internal sealed record RunOptions(
    string Input = "results_high_precision", string Output = "results_series_search/high_precision",
    int MinN = 4, int MaxN = 64, int HoldoutCount = 9, bool PrepareOnly = false) {
    public Configuration Configuration { get; init; } = new();
    public int[] ValidationN { get; init; } = [];
    public string? Csv { get; init; }
    public string[] ValidationCsv { get; init; } = [];

    public const string Usage = """
        GenerateApproxCoefR3 [--input DIRECTORY] [--output DIRECTORY] [--min-n N] [--max-n N]
                             [--degrees D0,D1,D2] [--denominator-degree DEGREE]
                             [--holdout-count COUNT] [--validation-n N1,N2,...]
                             [--warp Linear|SquareRoot|Stretch] [--objective Displacement|Quotient]
                             [--prepare-only]

        Defaults: results_high_precision, N=4..64, last 9 subdivisions held out, degrees 5,4,2 and denominator 2.
        --prepare-only loads and transforms the samples, reports equation counts and exits before fitting.
        --csv PATH can read an already transformed table; --validation-csv PATH may be repeated.
        """;

    public static RunOptions Parse(string[] args) {
        RunOptions options = new();
        if (args.Length >= 2 && !args[0].StartsWith('-')) {
            return options with { Csv = args[0], Output = args[1], ValidationCsv = args[2..] };
        }

        Configuration configuration = options.Configuration;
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
            if (i == args.Length) {
                throw new ArgumentException($"A value is required for {name}.");
            }
            string value = args[i++];
            switch (name) {
                case "--degrees":
                    int[] degrees = ReadList(value, name, 0, 20);
                    if (degrees.Length != 3) {
                        throw new ArgumentException("Specify three numerator degrees in the order D0,D1,D2.");
                    }
                    configuration = configuration with { D0 = degrees[0], D1 = degrees[1], D2 = degrees[2] };
                    break;
                case "--denominator-degree":
                    configuration = configuration with { Denominator = ReadInteger(value, name, 0, 12) };
                    break;
                case "--warp":
                    configuration = configuration with { Warp = ReadEnum<SpaceWarp>(value, name) };
                    break;
                case "--objective":
                    configuration = configuration with { Objective = ReadEnum<FitObjective>(value, name) };
                    break;
                case "--validation-csv":
                    validationCsv.Add(value);
                    break;
                default:
                    options = name switch {
                        "--input" => options with { Input = value },
                        "--output" => options with { Output = value },
                        "--csv" => options with { Csv = value },
                        "--min-n" => options with { MinN = ReadInteger(value, name, 1, int.MaxValue - 1) },
                        "--max-n" => options with { MaxN = ReadInteger(value, name, 1, int.MaxValue - 1) },
                        "--holdout-count" => options with { HoldoutCount = ReadInteger(value, name, 0, int.MaxValue) },
                        "--validation-n" => options with { ValidationN = ReadList(value, name, 1, int.MaxValue - 1) },
                        _ => throw new ArgumentException($"Unknown option {name}."),
                    };
                    break;
            }
        }
        if (options.MinN > options.MaxN) {
            throw new ArgumentException("--min-n must be less than or equal to --max-n.");
        }
        if (options.Csv is not null && (seen.Contains("--min-n") || seen.Contains("--max-n"))) {
            throw new ArgumentException("The subdivision range for --csv comes from the table.");
        }
        return options with { Configuration = configuration, ValidationCsv = [.. validationCsv] };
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
