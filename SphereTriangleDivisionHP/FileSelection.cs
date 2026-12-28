using System.Globalization;

namespace SphereTriangleDivisionHP;

internal static class FileSelection {
    public static IEnumerable<(int N, string? InputPath)> Select(Config config) {
        if (config.InputDir is null && config.TargetNs.Length > 0) {
            return config.TargetNs.Select(n => (n, (string?)null));
        }

        string directory = config.InputDir ?? config.ReferenceDir;
        var files = Directory.EnumerateFiles(directory, "*.json")
            .Select(path => (N: ExtractN(Path.GetFileNameWithoutExtension(path)), Path: path))
            .Where(entry => entry.N > 0).ToLookup(entry => entry.N, entry => entry.Path);
        int[] numbers = config.TargetNs.Length > 0 ? config.TargetNs : files.Select(g => g.Key).Order().ToArray();

        if (numbers.Length == 0) {
            throw new ArgumentException($"No division result files found in {directory}. Supply subdivision counts with --n.");
        }

        return numbers.Select(n => {
            if (config.InputDir is null) {
                return (n, (string?)null);
            }
            string[] matches = files[n].ToArray();
            return matches.Length switch {
                1 => (n, (string?)matches[0]),
                0 => throw new ArgumentException($"No input file for N={n} in {directory}."),
                _ => throw new ArgumentException($"Multiple input files for N={n} in {directory}."),
            };
        }).ToArray();
    }

    private static int ExtractN(string stem) {
        const string legacy = "division_result_", compact = "octant_mesh_N", suffix = "_exact";

        ReadOnlySpan<char> number = stem.StartsWith(legacy, StringComparison.Ordinal) ? stem.AsSpan(legacy.Length)
            : stem.StartsWith(compact, StringComparison.Ordinal) && stem.EndsWith(suffix, StringComparison.Ordinal)
                ? stem.AsSpan(compact.Length, stem.Length - compact.Length - suffix.Length)
                : [];

        return int.TryParse(number, NumberStyles.None, CultureInfo.InvariantCulture, out int n) ? n : 0;
    }
}
