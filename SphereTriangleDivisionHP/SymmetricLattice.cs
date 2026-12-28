using DoubleDouble;
using DoubleDoubleGeometry.Geometry3D;

namespace SphereTriangleDivisionHP;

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
    internal readonly record struct FaceOrbit(Face Face, int Weight, ddouble RootWeight);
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
        int[][] indices = Keys.Select(key => new[] { key.I, key.J, n - key.I - key.J }).ToArray();
        int Id(int i, int j) => i * (n + 1) - i * (i - 1) / 2 + j;
        int KeyId(LatticeKey key) => Id(key.I, key.J);

        Dictionary<int, int> slots = [];
        List<Representative> representatives = [];
        int columns = 0;

        for (int v = 0; v < Keys.Length; v++) {
            int[] q = indices[v];

            if (q[0] <= q[1] && q[1] <= q[2]) {
                int[][] groups = Enumerable.Range(0, 3).Where(a => q[a] > 0)
                    .GroupBy(a => q[a]).Select(group => group.ToArray()).ToArray();

                slots.Add(v, representatives.Count);
                representatives.Add(new Representative(Keys[v], groups, columns));
                columns += groups.Length - 1;
            }
        }

        Representatives = representatives.ToArray();
        Dimension = columns;

        Vertices = indices.Select(q => {
            int[] order = Enumerable.Range(0, 3).OrderBy(a => q[a]).ToArray();
            int[] inverse = new int[3];

            for (int a = 0; a < 3; a++) {
                inverse[order[a]] = a;
            }

            return new Vertex(slots[Id(q[order[0]], q[order[1]])], inverse);
        }).ToArray();

        faces = TriangleKeys.Select(f => new Face(KeyId(f.A), KeyId(f.B), KeyId(f.C))).ToArray();

        Dictionary<(int, int, int), int> faceIds = faces.Select((f, i) => (f.Key, i))
            .ToDictionary(entry => entry.Key, entry => entry.i);

        int[] weights = new int[faces.Length];
        int[] canonicalFaces = Enumerable.Range(0, faces.Length).ToArray();

        foreach (int[] axes in LatticeSymmetry.Permutations) {
            int[] map = indices.Select(q => Id(q[axes[0]], q[axes[1]])).ToArray();

            for (int i = 0; i < faces.Length; i++) {
                Face f = faces[i];
                Face permuted = new(map[f.A], map[f.B], map[f.C]);

                canonicalFaces[i] = Math.Min(canonicalFaces[i], faceIds[permuted.Key]);
            }
        }

        foreach (int i in canonicalFaces) {
            weights[i]++;
        }

        FaceOrbits = faces.Select((f, i) => new FaceOrbit(f, weights[i], ddouble.Sqrt(weights[i])))
            .Where(orbit => orbit.Weight > 0).ToArray();

        foreach (FaceOrbit orbit in FaceOrbits) {
            Face f = orbit.Face;
            Representative[] active = new[] { f.A, f.B, f.C }
                .Select(v => Representatives[Vertices[v].Slot]).Where(r => r.Dimension > 0).ToArray();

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

        edges = uniqueEdges.ToArray();
        void AddEdge(int a, int b) => uniqueEdges.Add((Math.Min(a, b), Math.Max(a, b)));

        boundaries = Enumerable.Range(0, 3).Select(axis => {
            int[] other = Enumerable.Range(0, 3).Where(a => a != axis).ToArray();
            int[] sequence = Enumerable.Range(0, Keys.Length).Where(v => indices[v][axis] == 0)
                .OrderBy(v => indices[v][other[1]]).ToArray();

            return (other[0], other[1], sequence);
        }).ToArray();
    }

    public Vector3D[] Initialize(string kind, Vector3D[,]? input) {
        return Representatives.Select(r => {
            (int i, int j) = r.Key;
            int k = N - i - j;

            if (input is not null && !(input[i, j].Norm > 0)) {
                throw new ArgumentException($"Missing or invalid input vertex ({i}, {j}, {k}).");
            }

            if (r.Dimension == 0) {
                ddouble[] fixedCoordinates = new ddouble[3];
                int[] axes = r.Groups[0];
                ddouble coordinate = 1d / ddouble.Sqrt(axes.Length);

                foreach (int axis in axes) {
                    fixedCoordinates[axis] = coordinate;
                }

                return ToVector(fixedCoordinates);
            }

            Vector3D raw = input is null ? InitialPoint(i, j, k, kind) : input[i, j];
            ddouble[] projected = new ddouble[3];

            foreach (int[] axes in r.Groups) {
                ddouble mean = axes.Select(a => Component(raw, a)).Average();
                foreach (int axis in axes) {
                    projected[axis] = mean;
                }
            }
            return SphericalGeometry.Normalize(ToVector(projected));
        }).ToArray();
    }

    private Vector3D InitialPoint(int i, int j, int k, string kind) {
        if (kind == "sine") {
            ddouble step = ddouble.Pi / (2d * N);
            return new Vector3D(ddouble.Sin(step * i), ddouble.Sin(step * j), ddouble.Sin(step * k));
        }

        if (kind == "polar") {
            Vector3D a = PolarChart(i, j, k);
            Vector3D b = PolarChart(j, k, i);
            Vector3D c = PolarChart(k, i, j);
            return new Vector3D(a.X + b.Z + c.Y, a.Y + b.X + c.Z, a.Z + b.Y + c.X);
        }

        return new Vector3D(i, j, k);
    }

    private Vector3D PolarChart(int i, int j, int k) {
        int sum = i + j;
        ddouble u = (ddouble)sum / N;
        ddouble phi = sum == 0 ? 0d : ddouble.Pi * j / (2d * sum);
        ddouble rho = u * ddouble.Sqrt(2d - u * u);

        return new Vector3D(i == 0 ? 0d : rho * ddouble.Cos(phi), j == 0 ? 0d : rho * ddouble.Sin(phi),
                            k == 0 ? 0d : 1d - u * u);
    }

    public Vector3D[] Expand(Vector3D[] representatives) =>
        Vertices.Select(v => LatticeSymmetry.Permute(representatives[v.Slot], v.Axes)).ToArray();

    public Vector3D[,] ToGrid(Vector3D[] points) {
        Vector3D[,] grid = GridArrayUtil.CreateZeroFilled(N + 1, N + 1);
        for (int v = 0; v < Keys.Length; v++) {
            grid[Keys[v].I, Keys[v].J] = points[v];
        }
        return grid;
    }

    public bool IsFeasible(Vector3D[] points, ddouble detFloor, out ddouble minDet) {
        minDet = ddouble.PositiveInfinity;

        for (int v = 0; v < Keys.Length; v++) {
            (int i, int j) = Keys[v];
            Vector3D p = points[v];

            if (!MatchesIndex(p.X, i) || !MatchesIndex(p.Y, j) || !MatchesIndex(p.Z, N - i - j)) {
                return false;
            }
        }

        foreach (Face f in faces) {
            ddouble det = Vector3D.Dot(points[f.A], Vector3D.Cross(points[f.B], points[f.C]));

            if (!(det > detFloor)) {
                return false;
            }

            minDet = ddouble.Min(minDet, det);
        }

        foreach ((int x, int y, int[] sequence) in boundaries) {
            for (int j = 1; j < sequence.Length; j++) {
                Vector3D prev = points[sequence[j - 1]], next = points[sequence[j]];

                // On the first-quadrant arc, a positive cross product means increasing angle.
                if (!(Component(prev, x) * Component(next, y) > Component(prev, y) * Component(next, x))) {
                    return false;
                }
            }
        }
        return true;
    }

    public ddouble[] ShortestEdgeLengths(Vector3D[] points) {
        ddouble[] lengths = new ddouble[Representatives.Length];
        Array.Fill(lengths, ddouble.PositiveInfinity);

        foreach ((int a, int b) in edges) {
            ddouble length = (points[a] - points[b]).Norm;
            int sa = Vertices[a].Slot, sb = Vertices[b].Slot;

            lengths[sa] = ddouble.Min(lengths[sa], length);
            lengths[sb] = ddouble.Min(lengths[sb], length);
        }

        return lengths;
    }

    public static ddouble Component(Vector3D p, int axis) => axis switch { 0 => p.X, 1 => p.Y, _ => p.Z };

    private static Vector3D ToVector(ddouble[] xyz) => new(xyz[0], xyz[1], xyz[2]);
    private static bool MatchesIndex(ddouble value, int index) =>
        index == 0 ? value == 0 : value > 0 && ddouble.IsFinite(value);
}
