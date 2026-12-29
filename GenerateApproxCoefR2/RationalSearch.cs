namespace GenerateApproxCoefR2;

internal sealed record RationalSearchLimits(int Trials = 600, int MaxCoefficients = 849);

internal sealed record RationalParameters(int[] NumeratorDegrees, int DenominatorDegree, int WeightPower) {
    public string Key => $"{string.Join(",", NumeratorDegrees)}|{DenominatorDegree}|{WeightPower}";
    public string NumeratorKey => $"{string.Join(",", NumeratorDegrees)}|{WeightPower}";
    public int Coefficients => 2*NumeratorDegrees.Sum(SquareInterpolation.SpatialCount) +
        SquareInterpolation.SpatialCount(DenominatorDegree) - 1;
}

internal sealed record RationalTrial(int Round, RationalParameters Parameters, double? RelativeRmsPercent);

internal static class RationalSearch {
    public const int MaxSpatialDegree = 12;
    public const int MaxReciprocalDegree = 4;
    public const int MaxDenominatorDegree = 8;
    public const int MaxWeightPower = 10;
    private const int Seed = 2081;
    private const int BatchSize = 72;

    public static RationalTrial[] Explore(RationalSearchLimits limits, Func<RationalParameters[], double?[]> evaluate) {
        if (limits.Trials < 1 || limits.MaxCoefficients < 4) {
            throw new ArgumentException("The search needs at least one trial and room for at least four coefficients.");
        }

        RationalParameters[] seeds = Seeds(limits.MaxCoefficients);
        Queue<RationalParameters> unexplored = new(seeds);
        HashSet<string> visited = new(StringComparer.Ordinal);
        List<RationalTrial> trials = [];

        void AddFrom(Queue<RationalParameters> source, List<RationalParameters> batch, int target) {
            while (batch.Count < target && source.TryDequeue(out RationalParameters? point)) {
                if (point.Coefficients <= limits.MaxCoefficients && visited.Add(point.Key)) {
                    batch.Add(point);
                }
            }
        }

        for (int round = 0; trials.Count < limits.Trials; round++) {
            List<RationalParameters> batch = [];
            int remaining = limits.Trials - trials.Count;
            if (round == 0) {
                AddFrom(unexplored, batch, Math.Min(144, Math.Max(1, limits.Trials/3)));
            }
            else {
                int target = Math.Min(BatchSize, remaining);
                AddFrom(unexplored, batch, Math.Max(1, target/8));
                Queue<RationalParameters>[] neighborhoods = [.. Parents(trials, limits.MaxCoefficients)
                    .Select(parent => new Queue<RationalParameters>(Neighbors(parent.Parameters)))];
                while (batch.Count < target && neighborhoods.Any(n => n.Count > 0)) {
                    foreach (Queue<RationalParameters> neighborhood in neighborhoods) {
                        AddFrom(neighborhood, batch, Math.Min(target, batch.Count + 1));
                    }
                }
                AddFrom(unexplored, batch, target);
            }
            if (batch.Count == 0) {
                break;
            }

            double?[] scores = evaluate([.. batch]);
            for (int i = 0; i < batch.Count; i++) {
                trials.Add(new RationalTrial(round, batch[i], scores[i]));
            }
        }
        return [.. trials];
    }

    public static RationalTrial[] Frontier(IEnumerable<RationalTrial> trials) {
        List<RationalTrial> front = [];
        double best = double.PositiveInfinity;
        foreach (RationalTrial trial in trials.Where(t => t.RelativeRmsPercent.HasValue)
            .OrderBy(t => t.Parameters.Coefficients).ThenBy(t => t.RelativeRmsPercent)) {
            double error = trial.RelativeRmsPercent!.Value;
            if (error < best) {
                front.Add(trial);
                best = error;
            }
        }
        return [.. front];
    }

    private static RationalParameters[] Seeds(int maxCoefficients) {
        List<RationalParameters> grid = [];
        for (int leading = 0; leading <= MaxSpatialDegree; leading += 2) {
            foreach (int resolution in new[] { 0, 2, MaxReciprocalDegree }) {
                for (int taper = 0; taper <= 1; taper++) {
                    int[] degrees = Profile(leading, resolution, taper);
                    for (int denominator = 1; denominator <= MaxDenominatorDegree; denominator += 2) {
                        for (int weight = 0; weight <= MaxWeightPower; weight += 5) {
                            RationalParameters p = new(degrees, denominator, weight);
                            if (p.Coefficients <= maxCoefficients) {
                                grid.Add(p);
                            }
                        }
                    }
                }
            }
        }

        RationalParameters[] shuffled = [.. grid.DistinctBy(p => p.Key)];
        new Random(Seed).Shuffle(shuffled.AsSpan());
        var anchors = Enumerable.Range(2, MaxSpatialDegree/2 - 1)
            .SelectMany(i => new[] {
                new RationalParameters(Profile(2*i, MaxReciprocalDegree, 1), 3, 0),
                new RationalParameters(Profile(2*i, MaxReciprocalDegree, 1), 5, 8),
            })
            .Where(p => p.Coefficients <= maxCoefficients);
        return [.. anchors.Concat(shuffled).DistinctBy(p => p.Key)];
    }

    private static int[] Profile(int leading, int resolution, int taper) =>
        [.. Enumerable.Range(0, resolution + 1).Select(r => Math.Max(0, leading - r*taper))];

    private static IEnumerable<RationalTrial> Parents(List<RationalTrial> trials, int cap) {
        RationalTrial[] ranked = [.. trials.Where(t => t.RelativeRmsPercent.HasValue)
            .OrderBy(t => t.RelativeRmsPercent).ThenBy(t => t.Parameters.Coefficients)];
        int[] sizes = [cap/3, cap/2, cap - cap/4, cap];
        return sizes.SelectMany(size => ranked.Where(t => t.Parameters.Coefficients <= size).Take(2)
            .Concat(ranked.Where(t => t.Parameters.Coefficients <= size && t.Parameters.WeightPower == 0).Take(1)))
            .DistinctBy(t => t.Parameters.Key);
    }

    private static IEnumerable<RationalParameters> Neighbors(RationalParameters point) {
        int[] current = point.NumeratorDegrees;
        foreach (int step in new[] { -1, 1 }) {
            int q = point.DenominatorDegree + step;
            if (q is >= 1 and <= MaxDenominatorDegree) {
                yield return point with { DenominatorDegree = q };
            }
            int p = point.WeightPower + step;
            if (p is >= 0 and <= MaxWeightPower) {
                yield return point with { WeightPower = p };
            }
            for (int r = 0; r < current.Length; r++) {
                int degree = current[r] + step;
                if (degree is >= 0 and <= MaxSpatialDegree) {
                    int[] next = (int[])current.Clone();
                    next[r] = degree;
                    yield return point with { NumeratorDegrees = next };
                }
            }
            if (current.All(d => d + step is >= 0 and <= MaxSpatialDegree)) {
                yield return point with { NumeratorDegrees = [.. current.Select(d => d + step)] };
            }
        }
        if (current.Length > 1) {
            yield return point with { NumeratorDegrees = current[..^1] };
        }
        if (current.Length <= MaxReciprocalDegree) {
            yield return point with { NumeratorDegrees = [.. current, Math.Max(0, current[^1] - 1)] };
        }
    }
}
