using System.Globalization;
using Real = MultiPrecision.MultiPrecision<MultiPrecision.Pow2.N32>;

namespace SearchBestChebyshev;

internal sealed record SampleData(SeriesSample[] Samples) {
    private const string CsvHeader = "N,i,j,u,v,delta_u,delta_v,delta_u/(u(1-u)),delta_v/(uv(1-v))";
    private const string LegacyHeader = "N,i,j,u,v,x,y,x/(u(1-u)),y/(uv(1-v))";
    private static readonly Real[] stationaryPower = [Real.One];

    public static SampleData LoadMeshes(string directory, int minN, int maxN, RunLog log, CancellationToken cancellationToken, int maxOrder = 0) {
        List<SeriesSample> samples = [];
        log.Write($"Loading and transforming N={minN}..{maxN} from {Path.GetFullPath(directory)}.");
        for (int n = minN; n <= maxN; n++) {
            samples.AddRange(LoadMesh(directory, n, log, cancellationToken, maxOrder));
        }
        return new SampleData([.. samples]);
    }

    public static SeriesSample[] LoadMesh(string directory, int n, RunLog log, CancellationToken cancellationToken, int maxOrder = 0) {
        cancellationToken.ThrowIfCancellationRequested();
        RawMesh raw = SampleLoader.Load(directory, n);
        cancellationToken.ThrowIfCancellationRequested();
        SeriesSample[] points = [.. VariableTransform.Transform(raw, maxOrder)];
        log.Write($"N={n}: loaded {raw.Samples.Length} coordinate rows, transformed {points.Length} representatives.");
        return points;
    }

    public static SampleData LoadCsv(string path) {
        using StreamReader reader = File.OpenText(path);
        if (reader.ReadLine() is not (CsvHeader or LegacyHeader)) {
            throw new InvalidDataException($"Unexpected transformed-sample header in {path}.");
        }

        List<SeriesSample> samples = [];
        Dictionary<int, long> expandedCounts = [];
        HashSet<(int N, int I, int J)> keys = [];
        int row = 1;
        while (reader.ReadLine() is { } line) {
            row++;
            string[] columns = line.Split(',');
            if (columns.Length != 9) {
                throw new InvalidDataException($"Expected nine columns in {path}, row {row}.");
            }

            int n = Index(0), i = Index(1), j = Index(2);
            long uNumerator = i + 2L * j;
            if (n <= 0 || i > j || uNumerator > n || !keys.Add((n, i, j))) {
                throw new InvalidDataException($"Invalid or duplicate lattice index in {path}, row {row}.");
            }

            Real u = (Real)uNumerator / n, v = j == 0 ? Real.Zero : (Real)i / j;
            if (Real.Abs(Number(3) - u) > 1e-18 || Real.Abs(Number(4) - v) > 1e-18) {
                throw new InvalidDataException($"The coordinates in {path}, row {row} do not match the lattice transform.");
            }

            int k = n - i - j;
            int multiplicity = i == k ? 1 : i == j || j == k ? 3 : 6;
            expandedCounts[n] = expandedCounts.GetValueOrDefault(n) + multiplicity;
            Real deltaUFactor = u * (1 - u), deltaVFactor = u * v * (1 - v);
            Real deltaU = Number(5), deltaV = Number(6);
            Real weight = (Real)(2 * multiplicity) / ((n + 1L) * (n + 2L));
            samples.Add(new SeriesSample(n, i, j, u, v, stationaryPower, deltaUFactor, deltaVFactor,
                new SquareDisplacement(deltaU, deltaV), weight));

            int Index(int column) => int.Parse(columns[column], NumberStyles.None, CultureInfo.InvariantCulture);
            Real Number(int column) {
                Real value = Real.Parse(columns[column], CultureInfo.InvariantCulture);
                return Real.IsFinite(value) ? value : throw new InvalidDataException($"Non-finite value in {path}, row {row}.");
            }
        }
        if (samples.Count == 0) {
            throw new InvalidDataException($"No transformed samples in {path}.");
        }
        foreach (var (n, count) in expandedCounts) {
            if (count != (n + 1L) * (n + 2L) / 2) {
                throw new InvalidDataException($"The transformed samples for N={n} are incomplete in {path}.");
            }
        }
        return new SampleData([.. samples]);
    }

    public static void SetInversePowers(SeriesSample[] samples, int maxOrder) {
        Dictionary<int, Real[]> bySubdivision = [];
        for (int i = 0; i < samples.Length; i++) {
            SeriesSample point = samples[i];
            if (!bySubdivision.TryGetValue(point.N, out Real[]? powers)) {
                powers = VariableTransform.CreateInversePowers(point.N, maxOrder);
                bySubdivision.Add(point.N, powers);
            }
            samples[i] = point with { InversePowers = powers };
        }
    }

    public static void WriteCsv(TextWriter writer, IEnumerable<SeriesSample> samples) {
        writer.WriteLine(CsvHeader);
        foreach (SeriesSample sample in samples) {
            writer.Write(FormattableString.Invariant($"{sample.N},{sample.I},{sample.J},"));
            writer.Write($"{CsvNumber(sample.U)},{CsvNumber(sample.V)},{CsvNumber(sample.Target.DeltaU)},{CsvNumber(sample.Target.DeltaV)},");
            writer.WriteLine($"{CsvNumber(sample.NormalizedDeltaU)},{CsvNumber(sample.NormalizedDeltaV)}");
        }
    }

    private static string CsvNumber(Real? value) => value?.ToString("e19", CultureInfo.InvariantCulture) ?? string.Empty;
}
