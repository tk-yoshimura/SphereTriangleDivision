using DoubleDouble;
using System.Globalization;

namespace SphereTriangleDivisionHP;

internal sealed record Config(string? InputDir, string OutputDir, string ReferenceDir, int[] TargetNs,
    string Initial, int Iterations, ddouble Damping, ddouble GradientTolerance, int VerboseEvery) {
    public const string Usage = """
        SphereTriangleDivisionHP [--n N[,N...]] [--input-dir PATH] [--output-dir PATH]
          [--initial auto|polar|sine|radial] [--iterations COUNT] [--damping VALUE]
          [--grad-tol VALUE] [--verbose-every COUNT]

        Generate unit-sphere octant meshes with axis-permutation-constrained Gauss–Newton.
        With no subdivision list or input directory, use the subdivision counts listed in results/.
        Use --input-dir to start from saved coordinates. Use --verbose-every 0 to suppress iteration logs.
        """;

    public static Config Parse(string[] args) {
        string root = FindProjectRoot();
        string? inputDir = null;
        string outputDir = Path.Combine(root, "results_high_precision");
        int iterations = 200, verboseEvery = 0;
        ddouble damping = AreaOptimizer.DefaultDamping, gradientTolerance = AreaOptimizer.DefaultGradientTolerance;
        string initial = "auto";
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
                case "--iterations":
                    iterations = int.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--damping":
                    damping = ddouble.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--grad-tol":
                    gradientTolerance = ddouble.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--verbose-every":
                    verboseEvery = int.Parse(Next(), CultureInfo.InvariantCulture);
                    break;
                case "--initial":
                    initial = Next();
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
            !(damping > 0) || !ddouble.IsFinite(damping) || !(gradientTolerance > 0) || !ddouble.IsFinite(gradientTolerance)) {
            throw new ArgumentException("Use positive subdivision counts, damping and gradient tolerance, and nonnegative iteration counts.");
        }

        if (initial is not ("auto" or "polar" or "sine" or "radial")) {
            throw new ArgumentException("Select auto, polar, sine or radial for --initial.");
        }

        if (inputDir is not null && initial != "auto") {
            throw new ArgumentException("Select either saved coordinates with --input-dir or generated coordinates with --initial.");
        }

        return new Config(inputDir, outputDir, Path.Combine(root, "results"), targetNs.ToArray(),
            initial, iterations, damping, gradientTolerance, verboseEvery);
    }

    private static string FindProjectRoot() {
        foreach (string start in new[] { Directory.GetCurrentDirectory(), AppContext.BaseDirectory }) {
            for (DirectoryInfo? directory = new(start); directory is not null; directory = directory.Parent) {
                if (Directory.Exists(Path.Combine(directory.FullName, "SphereTriangleDivisionHP"))) {
                    return directory.FullName;
                }
            }
        }

        return Directory.GetCurrentDirectory();
    }
}
