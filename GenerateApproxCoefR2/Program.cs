using System.Globalization;
using System.Text.Json;

namespace GenerateApproxCoefR2;

internal static class Program {
    private static int Main(string[] args) {
        if (args is ["--help"] or ["-h"]) {
            Console.WriteLine("""
                GenerateApproxCoefR2 [--input DIRECTORY] [--output DIRECTORY]
                                     [--min-n N] [--max-n N] [--max-order ORDER]
                                     [--max-numerator-degree DEGREE] [--max-denominator-degree DEGREE]
                                     [--dump-only]

                Default N range: 4 through 128 (inclusive).
                Default order: up to 4, limited by the number of subdivisions.
                The grid uses total numerator degree, total denominator degree, and inverse-N order.
                Minimum degrees are 1, 0, and 1 respectively, with zero allowed when set as the maximum.
                --dump-only writes the transformed samples CSV and returns before the search.
                """);
            return 0;
        }

        try {
            SeriesSearch.Run(Parse(args));
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or IOException or InvalidDataException or JsonException
                                   or KeyNotFoundException or InvalidOperationException or OverflowException or AggregateException) {
            Console.Error.WriteLine(ex.GetBaseException().Message);
            return 1;
        }
    }

    private static SearchOptions Parse(string[] args) {
        SearchOptions options = new();
        int? maxOrder = null;
        HashSet<string> seen = new(StringComparer.Ordinal);
        for (int i = 0; i < args.Length;) {
            string name = args[i++];
            if (!seen.Add(name)) {
                throw new ArgumentException($"Specify {name} only once.");
            }
            if (name == "--dump-only") {
                options = options with { DumpOnly = true };
                continue;
            }
            if (i == args.Length) {
                throw new ArgumentException($"A value is required for {name}.");
            }
            string value = args[i++];
            if (name == "--max-order") {
                maxOrder = ReadNumber(value, name, 0, int.MaxValue - 1);
                continue;
            }

            options = name switch {
                "--input" => options with { InputDirectory = value },
                "--output" => options with { OutputDirectory = value },
                "--min-n" => options with { MinN = ReadNumber(value, name, 1, int.MaxValue - 1) },
                "--max-n" => options with { MaxN = ReadNumber(value, name, 1, int.MaxValue - 1) },
                "--max-numerator-degree" => options with { MaxNumeratorDegree = ReadNumber(value, name, 0, 20) },
                "--max-denominator-degree" => options with { MaxDenominatorDegree = ReadNumber(value, name, 0, 12) },
                _ => throw new ArgumentException($"Unknown option {name}."),
            };
        }
        if (options.MinN > options.MaxN) {
            throw new ArgumentException("--min-n must be less than or equal to --max-n.");
        }
        int availableOrder = options.MaxN - options.MinN;
        if (maxOrder > availableOrder) {
            throw new ArgumentException("--max-order must be smaller than the number of subdivisions.");
        }
        return options with { MaxOrder = maxOrder ?? Math.Min(options.MaxOrder, availableOrder) };
    }

    private static int ReadNumber(string value, string name, int minimum, int maximum) {
        if (!int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int number) ||
            number < minimum || number > maximum) {
            throw new ArgumentException($"{name} expects an integer in [{minimum}, {maximum}].");
        }
        return number;
    }
}

internal sealed record SearchOptions(
    string InputDirectory = "results_multiprecision",
    string OutputDirectory = "results_series_search",
    int MinN = 4,
    int MaxN = 128,
    int MaxOrder = 4,
    int MaxNumeratorDegree = 3,
    int MaxDenominatorDegree = 3,
    bool DumpOnly = false) {
    public int MinNumeratorDegree => Math.Min(1, MaxNumeratorDegree);
    public int MinOrder => Math.Min(1, MaxOrder);
}
