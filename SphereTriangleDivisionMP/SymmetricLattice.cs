using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal sealed class SymmetricLattice {
    internal readonly record struct Vertex(int Slot, int[] Axes);
    internal readonly record struct Face(int A, int B, int C) {
        public (int, int, int) Key {
            get {
                int first = Math.Min(A, Math.Min(B, C));
                int last = Math.Max(A, Math.Max(B, C));
                return (first, A + B + C - first - last, last);
            }
        }
    }
    internal readonly record struct FaceOrbit(Face Face, int Weight, MultiPrecision<Pow2.N16> RootWeight);
    internal readonly record struct Representative(LatticeKey Key, int[][] Groups, int Column) {
        public int Dimension => Groups.Length - 1;
    }

    public int N { get; }
    public LatticeKey[] Keys { get; }
    public TriangleKey[] TriangleKeys { get; }
    public Representative[] Representatives { get; }
    public FaceOrbit[] FaceOrbits { get; }
    public int Dimension { get; }
    public int Bandwidth { get; }
    public Vertex[] Vertices { get; }

    private readonly Face[] faces;
    private readonly (int A, int B)[] edges;
    private readonly (int X, int Y, int[] Sequence)[] boundaries;

    public SymmetricLattice(int n) {
        N = n;
        Keys = LatticeGrid.BuildPointKeys(n);
        TriangleKeys = LatticeGrid.BuildTriangleKeys(n);
        int[][] indices = [.. Keys.Select(key => new[] { key.I, key.J, n - key.I - key.J })];
        int Id(int i, int j) => i * (n + 1) - i * (i - 1) / 2 + j;
        int KeyId(LatticeKey key) => Id(key.I, key.J);

        Dictionary<int, int> slots = [];
        List<Representative> representatives = [];
        int columns = 0;

        for (int v = 0; v < Keys.Length; v++) {
            int[] q = indices[v];

            if (q[0] <= q[1] && q[1] <= q[2]) {
                int[][] groups = [.. Enumerable.Range(0, 3).Where(a => q[a] > 0)
                    .GroupBy(a => q[a]).Select(group => group.ToArray())];

                slots.Add(v, representatives.Count);
                representatives.Add(new Representative(Keys[v], groups, columns));
                columns += groups.Length - 1;
            }
        }

        Representatives = [.. representatives];
        Dimension = columns;

        Vertices = [.. indices.Select(q => {
            int[] order = [.. Enumerable.Range(0, 3).OrderBy(a => q[a])];
            int[] inverse = new int[3];

            for (int a = 0; a < 3; a++) {
                inverse[order[a]] = a;
            }

            return new Vertex(slots[Id(q[order[0]], q[order[1]])], inverse);
        })];

        faces = [.. TriangleKeys.Select(f => new Face(KeyId(f.A), KeyId(f.B), KeyId(f.C)))];

        Dictionary<(int, int, int), int> faceIds = faces.Select((f, i) => (f.Key, i))
            .ToDictionary(entry => entry.Key, entry => entry.i);

        int[] weights = new int[faces.Length];
        int[] canonicalFaces = [.. Enumerable.Range(0, faces.Length)];

        foreach (int[] axes in LatticeSymmetry.Permutations) {
            int[] map = [.. indices.Select(q => Id(q[axes[0]], q[axes[1]]))];

            for (int i = 0; i < faces.Length; i++) {
                Face f = faces[i];
                Face permuted = new(map[f.A], map[f.B], map[f.C]);

                canonicalFaces[i] = Math.Min(canonicalFaces[i], faceIds[permuted.Key]);
            }
        }

        foreach (int i in canonicalFaces) {
            weights[i]++;
        }

        FaceOrbits = [.. faces.Select((f, i) => new FaceOrbit(f, weights[i], MultiPrecision<Pow2.N16>.Sqrt(weights[i]))).Where(orbit => orbit.Weight > 0)];

        foreach (FaceOrbit orbit in FaceOrbits) {
            Face f = orbit.Face;
            Representative[] active = [.. new[] { f.A, f.B, f.C }
                .Select(v => Representatives[Vertices[v].Slot]).Where(r => r.Dimension > 0)];

            if (active.Length > 0) {
                Bandwidth = Math.Max(Bandwidth, active.Max(r => r.Column + r.Dimension - 1) - active.Min(r => r.Column));
            }
        }

        HashSet<(int, int)> uniqueEdges = [];

        foreach (Face f in faces) {
            AddEdge(f.A, f.B);
            AddEdge(f.B, f.C);
            AddEdge(f.C, f.A);
        }

        edges = [.. uniqueEdges];
        void AddEdge(int a, int b) => uniqueEdges.Add((Math.Min(a, b), Math.Max(a, b)));

        boundaries = [.. Enumerable.Range(0, 3).Select(axis => {
            int[] other = [.. Enumerable.Range(0, 3).Where(a => a != axis)];
            int[] sequence = [.. Enumerable.Range(0, Keys.Length).Where(v => indices[v][axis] == 0).OrderBy(v => indices[v][other[1]])];

            return (other[0], other[1], sequence);
        })];
    }

    public Vector<Pow2.N16>[] Initialize(Vector<Pow2.N16>[,]? input) {
        return [.. Representatives.Select(r => {
            (int i, int j) = r.Key;
            int k = N - i - j;

            if (input is not null && !(input[i, j].Norm > 0)) {
                throw new ArgumentException($"Missing or invalid input vertex ({i}, {j}, {k}).");
            }

            if (r.Dimension == 0) {
                MultiPrecision<Pow2.N16>[] fixedCoordinates = Enumerable.Repeat(MultiPrecision<Pow2.N16>.Zero, 3).ToArray();
                int[] axes = r.Groups[0];
                MultiPrecision<Pow2.N16> coordinate = 1d / MultiPrecision<Pow2.N16>.Sqrt(axes.Length);

                foreach (int axis in axes) {
                    fixedCoordinates[axis] = coordinate;
                }

                return ToVector(fixedCoordinates);
            }

            Vector<Pow2.N16> raw = input is null ? InitialPoint(i, j, k) : input[i, j];
            MultiPrecision<Pow2.N16>[] projected = Enumerable.Repeat(MultiPrecision<Pow2.N16>.Zero, 3).ToArray();

            foreach (int[] axes in r.Groups) {
                MultiPrecision<Pow2.N16> mean = axes.Select(a => Component(raw, a)).Average();
                foreach (int axis in axes) {
                    projected[axis] = mean;
                }
            }
            return SphericalGeometry.Normalize(ToVector(projected));
        })];
    }

    private Vector<Pow2.N16> InitialPoint(int i, int j, int k) {
        Vector<Pow2.N16> a = PolarChart(i, j, k);
        Vector<Pow2.N16> b = PolarChart(j, k, i);
        Vector<Pow2.N16> c = PolarChart(k, i, j);

        return new Vector<Pow2.N16>(a.X + b.Z + c.Y, a.Y + b.X + c.Z, a.Z + b.Y + c.X);
    }

    private Vector<Pow2.N16> PolarChart(int i, int j, int k) {
        int sum = i + j;
        MultiPrecision<Pow2.N16> u = (MultiPrecision<Pow2.N16>)sum / N;
        MultiPrecision<Pow2.N16> phi = sum == 0 ? 0d : MultiPrecision<Pow2.N16>.Pi * j / (2d * sum);
        MultiPrecision<Pow2.N16> rho = u * MultiPrecision<Pow2.N16>.Sqrt(2d - u * u);

        return new Vector<Pow2.N16>(i == 0 ? 0d : rho * MultiPrecision<Pow2.N16>.Cos(phi), j == 0 ? 0d : rho * MultiPrecision<Pow2.N16>.Sin(phi),
                            k == 0 ? 0d : 1d - u * u);
    }

    public Vector<Pow2.N16>[] Expand(Vector<Pow2.N16>[] representatives) =>
        [.. Vertices.Select(v => LatticeSymmetry.Permute(representatives[v.Slot], v.Axes))];

    public Vector<Pow2.N16>[,] ToGrid(Vector<Pow2.N16>[] points) {
        Vector<Pow2.N16>[,] grid = GridArrayUtil.CreateZeroFilled(N + 1, N + 1);
        for (int v = 0; v < Keys.Length; v++) {
            grid[Keys[v].I, Keys[v].J] = points[v];
        }
        return grid;
    }

    public bool IsFeasible(Vector<Pow2.N16>[] points, MultiPrecision<Pow2.N16> detFloor, out MultiPrecision<Pow2.N16> minDet) {
        minDet = MultiPrecision<Pow2.N16>.PositiveInfinity;

        for (int v = 0; v < Keys.Length; v++) {
            (int i, int j) = Keys[v];
            Vector<Pow2.N16> p = points[v];

            if (!MatchesIndex(p.X, i) || !MatchesIndex(p.Y, j) || !MatchesIndex(p.Z, N - i - j)) {
                return false;
            }
        }

        foreach (Face f in faces) {
            MultiPrecision<Pow2.N16> det = Vector<Pow2.N16>.Dot(points[f.A], Vector<Pow2.N16>.Cross(points[f.B], points[f.C]));

            if (!(det > detFloor)) {
                return false;
            }

            minDet = MultiPrecision<Pow2.N16>.Min(minDet, det);
        }

        foreach ((int x, int y, int[] sequence) in boundaries) {
            for (int j = 1; j < sequence.Length; j++) {
                Vector<Pow2.N16> prev = points[sequence[j - 1]], next = points[sequence[j]];

                // On the first-quadrant arc, a positive cross product means increasing angle.
                if (!(Component(prev, x) * Component(next, y) > Component(prev, y) * Component(next, x))) {
                    return false;
                }
            }
        }
        return true;
    }

    public MultiPrecision<Pow2.N16>[] ShortestEdgeLengths(Vector<Pow2.N16>[] points) {
        MultiPrecision<Pow2.N16>[] lengths = new MultiPrecision<Pow2.N16>[Representatives.Length];
        Array.Fill(lengths, MultiPrecision<Pow2.N16>.PositiveInfinity);

        foreach ((int a, int b) in edges) {
            MultiPrecision<Pow2.N16> length = (points[a] - points[b]).Norm;
            int sa = Vertices[a].Slot, sb = Vertices[b].Slot;

            lengths[sa] = MultiPrecision<Pow2.N16>.Min(lengths[sa], length);
            lengths[sb] = MultiPrecision<Pow2.N16>.Min(lengths[sb], length);
        }

        return lengths;
    }

    public static MultiPrecision<Pow2.N16> Component(Vector<Pow2.N16> p, int axis) => axis switch { 0 => p.X, 1 => p.Y, _ => p.Z };

    private static Vector<Pow2.N16> ToVector(MultiPrecision<Pow2.N16>[] xyz) => new(xyz[0], xyz[1], xyz[2]);
    private static bool MatchesIndex(MultiPrecision<Pow2.N16> value, int index) =>
        index == 0 ? value == 0 : value > 0 && MultiPrecision<Pow2.N16>.IsFinite(value);
}
