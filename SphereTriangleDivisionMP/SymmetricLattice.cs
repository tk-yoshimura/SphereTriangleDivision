using MultiPrecision;
using MultiPrecisionAlgebra;

namespace SphereTriangleDivisionMP;

internal sealed class SymmetricLattice<TPrecision> where TPrecision : struct, IConstant {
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
    internal readonly record struct FaceOrbit(Face Face, int Weight, MultiPrecision<TPrecision> RootWeight);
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

        FaceOrbits = [.. faces.Select((f, i) => new FaceOrbit(f, weights[i], MultiPrecision<TPrecision>.Sqrt(weights[i]))).Where(orbit => orbit.Weight > 0)];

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

    public Vector<TPrecision>[] Initialize(Vector<TPrecision>[,]? input) {
        return [.. Representatives.Select(r => {
            (int i, int j) = r.Key;
            int k = N - i - j;

            if (input is not null && !(input[i, j].Norm > 0)) {
                throw new ArgumentException($"Missing or invalid input vertex ({i}, {j}, {k}).");
            }

            if (r.Dimension == 0) {
                MultiPrecision<TPrecision>[] fixedCoordinates = Enumerable.Repeat(MultiPrecision<TPrecision>.Zero, 3).ToArray();
                int[] axes = r.Groups[0];
                MultiPrecision<TPrecision> coordinate = 1d / MultiPrecision<TPrecision>.Sqrt(axes.Length);

                foreach (int axis in axes) {
                    fixedCoordinates[axis] = coordinate;
                }

                return ToVector(fixedCoordinates);
            }

            Vector<TPrecision> raw = input is null ? InitialPoint(i, j, k) : input[i, j];
            MultiPrecision<TPrecision>[] projected = Enumerable.Repeat(MultiPrecision<TPrecision>.Zero, 3).ToArray();

            foreach (int[] axes in r.Groups) {
                MultiPrecision<TPrecision> mean = axes.Select(a => Component(raw, a)).Average();
                foreach (int axis in axes) {
                    projected[axis] = mean;
                }
            }
            return SphericalGeometry.Normalize(ToVector(projected));
        })];
    }

    private Vector<TPrecision> InitialPoint(int i, int j, int k) {
        var (cij, sij, zij) = PolarPairTerms(i, j);
        var (cjk, sjk, zjk) = PolarPairTerms(j, k);
        var (cki, ski, zki) = PolarPairTerms(k, i);

        // The common factor 1/3 cancels in spherical normalization.
        return new Vector<TPrecision>(
            i == 0 ? 0 : cij + zjk + ski,
            j == 0 ? 0 : sij + cjk + zki,
            k == 0 ? 0 : zij + sjk + cki);
    }

    private (MultiPrecision<TPrecision> Cosine, MultiPrecision<TPrecision> Sine, MultiPrecision<TPrecision> Polar)
        PolarPairTerms(int a, int b) {
        int sum = a + b;
        MultiPrecision<TPrecision> tau = (MultiPrecision<TPrecision>)sum / N;
        MultiPrecision<TPrecision> tauSquared = tau * tau;
        MultiPrecision<TPrecision> phiOverPi = sum == 0 ? 0 : (MultiPrecision<TPrecision>)b / (2 * sum);
        MultiPrecision<TPrecision> rho = tau * MultiPrecision<TPrecision>.Sqrt(2 - tauSquared);
               
        (MultiPrecision<TPrecision> s, MultiPrecision<TPrecision> c) = MultiPrecision<TPrecision>.SinCosPi(phiOverPi);

        return (rho * c, rho * s, 1 - tauSquared);
    }

    public Vector<TPrecision>[] Expand(Vector<TPrecision>[] representatives) =>
        [.. Vertices.Select(v => LatticeSymmetry.Permute(representatives[v.Slot], v.Axes))];

    public Vector<TPrecision>[,] ToGrid(Vector<TPrecision>[] points) {
        Vector<TPrecision>[,] grid = GridArrayUtil.CreateZeroFilled<TPrecision>(N + 1, N + 1);
        for (int v = 0; v < Keys.Length; v++) {
            grid[Keys[v].I, Keys[v].J] = points[v];
        }
        return grid;
    }

    public bool IsFeasible(Vector<TPrecision>[] points, MultiPrecision<TPrecision> detFloor, out MultiPrecision<TPrecision> minDet) {
        minDet = MultiPrecision<TPrecision>.PositiveInfinity;

        for (int v = 0; v < Keys.Length; v++) {
            (int i, int j) = Keys[v];
            Vector<TPrecision> p = points[v];

            if (!MatchesIndex(p.X, i) || !MatchesIndex(p.Y, j) || !MatchesIndex(p.Z, N - i - j)) {
                return false;
            }
        }

        foreach (Face f in faces) {
            MultiPrecision<TPrecision> det = Vector<TPrecision>.Dot(points[f.A], Vector<TPrecision>.Cross(points[f.B], points[f.C]));

            if (!(det > detFloor)) {
                return false;
            }

            minDet = MultiPrecision<TPrecision>.Min(minDet, det);
        }

        foreach ((int x, int y, int[] sequence) in boundaries) {
            for (int j = 1; j < sequence.Length; j++) {
                Vector<TPrecision> prev = points[sequence[j - 1]], next = points[sequence[j]];

                // On the first-quadrant arc, a positive cross product means increasing angle.
                if (!(Component(prev, x) * Component(next, y) > Component(prev, y) * Component(next, x))) {
                    return false;
                }
            }
        }
        return true;
    }

    public MultiPrecision<TPrecision>[] ShortestEdgeLengths(Vector<TPrecision>[] points) {
        MultiPrecision<TPrecision>[] lengths = new MultiPrecision<TPrecision>[Representatives.Length];
        Array.Fill(lengths, MultiPrecision<TPrecision>.PositiveInfinity);

        foreach ((int a, int b) in edges) {
            MultiPrecision<TPrecision> length = (points[a] - points[b]).Norm;
            int sa = Vertices[a].Slot, sb = Vertices[b].Slot;

            lengths[sa] = MultiPrecision<TPrecision>.Min(lengths[sa], length);
            lengths[sb] = MultiPrecision<TPrecision>.Min(lengths[sb], length);
        }

        return lengths;
    }

    public static MultiPrecision<TPrecision> Component(Vector<TPrecision> p, int axis) => axis switch { 0 => p.X, 1 => p.Y, _ => p.Z };

    private static Vector<TPrecision> ToVector(MultiPrecision<TPrecision>[] xyz) => new(xyz[0], xyz[1], xyz[2]);
    private static bool MatchesIndex(MultiPrecision<TPrecision> value, int index) =>
        index == 0 ? value == 0 : value > 0 && MultiPrecision<TPrecision>.IsFinite(value);
}
