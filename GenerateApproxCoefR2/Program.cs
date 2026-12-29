using System.Globalization;
using System.Text.Json;

namespace GenerateApproxCoefR2;

internal static class Program {
    private static int Main(string[] args) {
        if (args is ["--help"] or ["-h"]) {
            Console.WriteLine("""
                GenerateApproxCoefR2 [--input DIRECTORY] [--output DIRECTORY]
                                     [--max-numerator-degree DEGREE] [--max-denominator-degree DEGREE]
                                     [--iterations COUNT]
                """);
            return 0;
        }

        try {
            SeriesSearch.Run(Parse(args));
            return 0;
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or IOException or JsonException
                                   or KeyNotFoundException or InvalidOperationException or OverflowException or AggregateException) {
            Console.Error.WriteLine(ex.GetBaseException().Message);
            return 1;
        }
    }

    private static SearchOptions Parse(string[] args) {
        SearchOptions options = new();
        HashSet<string> seen = new(StringComparer.Ordinal);
        for (int i = 0; i < args.Length; i += 2) {
            string name = args[i];
            if (i + 1 == args.Length || !seen.Add(name)) {
                throw new ArgumentException($"A single value is required for {name}.");
            }
            string value = args[i + 1];
            options = name switch {
                "--input" => options with { InputDirectory = value },
                "--output" => options with { OutputDirectory = value },
                "--max-numerator-degree" => options with { MaxNumeratorDegree = ReadNumber(value, name, 0, 20) },
                "--max-denominator-degree" => options with { MaxDenominatorDegree = ReadNumber(value, name, 0, 12) },
                "--iterations" => options with { Iterations = ReadNumber(value, name, 1, 100) },
                _ => throw new ArgumentException($"Unknown option {name}."),
            };
        }
        return options;
    }

    private static int ReadNumber(string value, string name, int minimum, int maximum) {
        if (!int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int number) ||
            number < minimum || number > maximum) {
            throw new ArgumentException($"{name} expects an integer in [{minimum}, {maximum}].");
        }
        return number;
    }
}
