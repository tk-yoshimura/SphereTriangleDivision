using MultiPrecision;
using System.Globalization;

namespace SphereTriangleDivisionMP;

internal sealed record Config(string? InputDir, string OutputDir, int[] TargetNs,
    int Iterations, MultiPrecision<Pow2.N32> Damping, MultiPrecision<Pow2.N32> GradientTolerance, int VerboseEvery) {
    public const string Usage = """
        SphereTriangleDivisionMP [--n N[,N...]] [--input-dir PATH] [--output-dir PATH]
          [--polar] [--iterations COUNT] [--damping VALUE]
          [--grad-tol VALUE] [--verbose-every COUNT]

        Refine saved unit-sphere octant meshes from results_high_precision/ using 1024-bit arithmetic.
        With no --n, refine every mesh in the input directory. Use --polar with --n to start a fresh mesh.
        Converged meshes are written to results_multiprecision/ by default, with coordinates rounded to 250 significant digits.
        Use --verbose-every 0 to suppress iteration logs.
        """;

    public static Config Parse(string[] args) {
        string root = FindProjectRoot();
        string? inputDir = null;
        bool polar = false;
        string outputDir = Path.Combine(root, "results_multiprecision");
        int iterations = 1000, verboseEvery = 0;
        MultiPrecision<Pow2.N32> damping = AreaOptimizer.DefaultDamping, gradientTolerance = AreaOptimizer.DefaultGradientTolerance;
        SortedSet<int> targetNs = [];

        for (int i = 0; i < args.Length; i++) {
            string arg = args[i];
            string Next() => i + 1 < args.Length ? args[++i] : throw new ArgumentException($"Missing value for {arg}.");
            switch (arg) {
                case "--input-dir":
                    inputDir = Path.GetFullPath(Next());
                    break;
                case "--output-dir":
                    outputDir = Path.GetFullPath(Next());
                    break;
                case "--polar":
                    polar = true;
                    break;
                case "--iterations":
                    iterations = int.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--damping":
                    damping = MultiPrecision<Pow2.N32>.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--grad-tol":
                    gradientTolerance = MultiPrecision<Pow2.N32>.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--verbose-every":
                    verboseEvery = int.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--n":
                    foreach (string token in Next().Split(',', StringSplitOptions.TrimEntries)) {
                        targetNs.Add(int.Parse(token, CultureInfo.InvariantCulture));
                    }
                    break;
                default:
                    throw new ArgumentException($"Unknown argument {arg}.");
            }
        }

        if (targetNs.Any(n => n < 1) || iterations < 0 || verboseEvery < 0 ||
            !(damping > 0) || !MultiPrecision<Pow2.N32>.IsFinite(damping) || !(gradientTolerance > 0) || !MultiPrecision<Pow2.N32>.IsFinite(gradientTolerance)) {
            throw new ArgumentException("Use positive subdivision counts, damping and gradient tolerance, and nonnegative iteration counts.");
        }

        if (polar && (inputDir is not null || targetNs.Count == 0)) {
            throw new ArgumentException("Use --polar with --n and without --input-dir.");
        }

        return new Config(polar ? null : inputDir ?? Path.Combine(root, "results_high_precision"), outputDir, [.. targetNs],
            iterations, damping, gradientTolerance, verboseEvery);
    }

    private static string FindProjectRoot() {
        foreach (string start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory }) {
            for (DirectoryInfo? directory = new(start); directory is not null; directory = directory.Parent) {
                if (Directory.Exists(Path.Combine(directory.FullName, "SphereTriangleDivisionMP"))) {
                    return directory.FullName;
                }
            }
        }

        return Directory.GetCurrentDirectory();
    }
}
