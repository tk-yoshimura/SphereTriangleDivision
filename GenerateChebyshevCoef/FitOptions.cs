using System.Globalization;

namespace GenerateChebyshevCoef;

internal sealed record MeshRange(string Directory, int MinN, int MaxN) {
    public int Count => MaxN - MinN + 1;
    public string Label => $"N={MinN}..{MaxN}";
}

internal sealed record FitOptions {
    public MeshRange Training { get; init; } = new("results_multiprecision", 4, 128);
    public MeshRange Evaluation { get; init; } = new("results_high_precision", 4, 256);
    public int[] Degrees { get; init; } = [8, 6, 4, 2];
    public string Output { get; init; } = "results_series_search/final";
    public bool PrepareOnly { get; init; }

    public static string Usage => $"""
        GenerateChebyshevCoef [--training-input DIRECTORY] [--training-min-n N] [--training-max-n N]
                            [--evaluation-input DIRECTORY] [--evaluation-min-n N] [--evaluation-max-n N]
                            [--degrees D0,D1,...] [--output DIRECTORY] [--prepare-only]

        Training defaults to results_multiprecision, N=4..128.
        Evaluation defaults to results_high_precision, N=4..256.
        The default spatial degrees are {string.Join(",", new FitOptions().Degrees)}.
        --prepare-only checks the selected degrees and that all required files exist.
        """;

    public static FitOptions Parse(string[] args) {
        FitOptions options = new();
        HashSet<string> seen = new(StringComparer.Ordinal);
        for (int i = 0; i < args.Length;) {
            string name = args[i++];
            if (!seen.Add(name)) {
                throw new ArgumentException($"Specify {name} only once.");
            }
            if (name == "--prepare-only") {
                options = options with { PrepareOnly = true };
                continue;
            }
            if (i >= args.Length) {
                throw new ArgumentException($"A value is required for {name}.");
            }
            string value = args[i++];
            options = name switch {
                "--training-input" => options with { Training = options.Training with { Directory = value } },
                "--training-min-n" => options with { Training = options.Training with { MinN = ReadSubdivision(value, name) } },
                "--training-max-n" => options with { Training = options.Training with { MaxN = ReadSubdivision(value, name) } },
                "--evaluation-input" => options with { Evaluation = options.Evaluation with { Directory = value } },
                "--evaluation-min-n" => options with { Evaluation = options.Evaluation with { MinN = ReadSubdivision(value, name) } },
                "--evaluation-max-n" => options with { Evaluation = options.Evaluation with { MaxN = ReadSubdivision(value, name) } },
                "--degrees" => options with { Degrees = ReadDegrees(value) },
                "--output" => options with { Output = value },
                _ => throw new ArgumentException($"Unknown option {name}."),
            };
        }
        if (options.Training.MinN > options.Training.MaxN || options.Evaluation.MinN > options.Evaluation.MaxN) {
            throw new ArgumentException("Each minimum subdivision must be less than or equal to its maximum.");
        }
        return options;
    }

    private static int[] ReadDegrees(string value) {
        string[] parts = value.Split(',');
        int[] degrees = new int[parts.Length];
        for (int i = 0; i < parts.Length; i++) {
            if (!int.TryParse(parts[i], NumberStyles.None, CultureInfo.InvariantCulture, out degrees[i]) || degrees[i] is < 0 or > 20) {
                throw new ArgumentException("--degrees expects a comma-separated list of spatial degrees from 0 to 20.");
            }
        }
        return degrees;
    }

    private static int ReadSubdivision(string value, string name) =>
        int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int subdivision) && subdivision is > 0 and < int.MaxValue
            ? subdivision : throw new ArgumentException($"{name} expects a positive subdivision less than {int.MaxValue}.");
}
