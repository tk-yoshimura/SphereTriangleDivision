using DoubleDouble;
using System.Globalization;
using System.Text.Json;

namespace SphereTriangleDivisionHP;

internal static class DivisionResultJson {
    public static DivisionResult Load(string path) {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(path));

        JsonElement root = doc.RootElement;

        if (root.TryGetProperty("schema", out JsonElement schema)) {
            if (schema.GetString() != "octant-mesh-coordinates/v1") {
                throw new JsonException("Unrecognized mesh coordinate schema.");
            }

            return LoadCompact(root);
        }

        int n = ReadSubdivision(root, "N");
        Dictionary<(int, int, int), Vector3D> canonical = [];

        foreach (JsonElement point in root.GetProperty("points").EnumerateArray()) {
            int i = point.GetProperty("i").GetInt32();
            int j = point.GetProperty("j").GetInt32();
            int k = n - i - j;

            if (i < 0 || j < 0 || k < 0 || i > n || j > n) {
                throw new JsonException("Point index is outside the triangular lattice.");
            }

            Vector3D xyz = ReadVector(point.GetProperty("xyz"));
            xyz = ApplyIndexAveraging(xyz, i, j, k);

            ((int ci, int cj, int ck) key, Vector3D canonicalVec) = LatticeSymmetry.CanonicalizeTriplet(i, j, k, xyz);
            canonical[key] = canonicalVec;
        }

        return Expand(n, canonical);
    }

    private static DivisionResult LoadCompact(JsonElement root) {
        int n = ReadSubdivision(root, "n");

        if (root.GetProperty("symmetry").GetString() != "s3" || ReadQDouble(root.GetProperty("radius")) != 1) {
            throw new JsonException("Compact input must declare s3 symmetry on the unit sphere.");
        }

        bool omitCorners = root.GetProperty("omit_fixed_corners").GetBoolean();
        JsonElement coordinates = root.GetProperty("coordinates");
        Dictionary<(int, int, int), Vector3D> canonical = [];
        int row = 0;

        foreach ((int i, int j) in LatticeGrid.BuildPointKeys(n)) {
            int k = n - i - j;

            if (i > j || j > k) {
                continue;
            }

            if (omitCorners && k == n) {
                canonical.Add((i, j, k), new Vector3D(0d, 0d, 1d));
                continue;
            }

            if (row >= coordinates.GetArrayLength()) {
                throw new JsonException("Compact coordinate count is inconsistent with the subdivision.");
            }

            canonical.Add((i, j, k), ReadVector(coordinates[row++]));
        }

        if (row != coordinates.GetArrayLength() || row != root.GetProperty("representative_count").GetInt32() ||
            ((long)n + 1) * (n + 2L) / 2 != root.GetProperty("vertex_count").GetInt32()) {

            throw new JsonException("Compact coordinate counts are inconsistent with the subdivision.");
        }

        return Expand(n, canonical);
    }

    private static int ReadSubdivision(JsonElement root, string property) {
        int n = root.GetProperty(property).GetInt32();

        if (n < 1) {
            throw new JsonException("The subdivision count must be positive.");
        }

        return n;
    }

    private static DivisionResult Expand(int n, Dictionary<(int, int, int), Vector3D> canonical) {
        Vector3D[,] positions = GridArrayUtil.CreateZeroFilled(n + 1, n + 1);

        foreach (((int i, int j, int k) key, Vector3D xyz) in canonical) {
            int[] idx = [key.i, key.j, key.k];

            foreach (int[] p in LatticeSymmetry.Permutations) {
                int pi = idx[p[0]];
                int pj = idx[p[1]];

                positions[pi, pj] = LatticeSymmetry.Permute(xyz, p);
            }
        }

        return new DivisionResult(n, positions);
    }

    public static void Save(string path, int n, Vector3D[,] positions) {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);

        Dictionary<(int, int, int), Vector3D> canonical = [];

        foreach (LatticeKey key in LatticeGrid.BuildPointKeys(n)) {
            Vector3D xyz = positions[key.I, key.J];
            int k = n - key.I - key.J;

            ((int ci, int cj, int ck) canonicalKey, Vector3D canonicalVec) =
                LatticeSymmetry.CanonicalizeTriplet(key.I, key.J, k, xyz);

            if (!canonical.ContainsKey(canonicalKey)) {
                canonical[canonicalKey] = canonicalVec;
            }
        }

        var pointLines = canonical
            .OrderBy(p => p.Key.Item1)
            .ThenBy(p => p.Key.Item2)
            .ThenBy(p => p.Key.Item3)
            .Select(pair => {
                int i = pair.Key.Item1;
                int j = pair.Key.Item2;
                int k = pair.Key.Item3;

                if (i > j) {
                    return null;
                }
                if (j == k && i != j) {
                    return null;
                }

                Vector3D v = pair.Value;
                return $$"""
                {
                  "i": {{i}},
                  "j": {{j}},
                  "xyz": [
                    {{FormatDDouble(v.X)}},
                    {{FormatDDouble(v.Y)}},
                    {{FormatDDouble(v.Z)}}
                  ]
                }
                """;
            })
            .Where(text => text is not null)
            .Cast<string>()
            .ToList();

        string json = $$"""
            {
              "N": {{n}},
              "points": [
            {{string.Join(",\n", pointLines.Select(IndentPointJson))}}
              ]
            }
            """;

        File.WriteAllText(path, json.ReplaceLineEndings(Environment.NewLine) + Environment.NewLine);
    }

    private static Vector3D ApplyIndexAveraging(Vector3D v, int i, int j, int k) {
        qdouble x = v.X, y = v.Y, z = v.Z;

        if (i == j && j == k) {
            x = y = z = qdouble.Sqrt(3d) / 3d;
        }
        else if (i == j) {
            x = y = k > 0 ? (x + y) / 2d : qdouble.Sqrt(2d) / 2d;
        }
        else if (j == k) {
            y = z = i > 0 ? (y + z) / 2d : qdouble.Sqrt(2d) / 2d;
        }
        else if (i == k) {
            x = z = j > 0 ? (x + z) / 2d : qdouble.Sqrt(2d) / 2d;
        }

        return new Vector3D(x, y, z);
    }

    private static qdouble ReadQDouble(JsonElement elem) =>
        elem.ValueKind switch {
            JsonValueKind.Number => qdouble.Parse(elem.GetRawText(), CultureInfo.InvariantCulture),
            JsonValueKind.String => qdouble.Parse(elem.GetString()!, CultureInfo.InvariantCulture),
            _ => throw new JsonException($"unsupported number token: {elem.ValueKind}")
        };

    private static Vector3D ReadVector(JsonElement xyz) {
        if (xyz.GetArrayLength() != 3) {
            throw new JsonException("A point must contain three coordinates.");
        }
        return new Vector3D(ReadQDouble(xyz[0]), ReadQDouble(xyz[1]), ReadQDouble(xyz[2]));
    }

    private static string FormatDDouble(qdouble coordinate) {
        ddouble value = (ddouble)coordinate;
        if (value == 0) {
            return "0.0";
        }
        if (value == 1) {
            return "1.0";
        }

        return value.ToString();
    }

    private static string IndentPointJson(string text) =>
        string.Join('\n', text.ReplaceLineEndings("\n").Split('\n').Select(line => $"    {line}"));
}
