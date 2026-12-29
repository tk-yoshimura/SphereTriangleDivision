using MultiPrecision;
using MultiPrecisionAlgebra;
using System.Globalization;
using System.Text.Json;

namespace SphereTriangleDivisionMP;

internal static class DivisionResultJson {
    public static DivisionResult Load(string path) {
        using FileStream input = File.OpenRead(path);
        using JsonDocument doc = JsonDocument.Parse(input);

        JsonElement root = doc.RootElement;

        if (root.TryGetProperty("schema", out JsonElement schema)) {
            if (schema.GetString() != "octant-mesh-coordinates/v1") {
                throw new JsonException("Unrecognized mesh coordinate schema.");
            }

            return LoadCompact(root);
        }

        int n = ReadSubdivision(root, "N");
        Dictionary<(int, int, int), Vector<Pow2.N16>> canonical = [];

        foreach (JsonElement point in root.GetProperty("points").EnumerateArray()) {
            int i = point.GetProperty("i").GetInt32();
            int j = point.GetProperty("j").GetInt32();
            if (i < 0 || j < 0 || i > n || j > n - i) {
                throw new JsonException("Point index is outside the triangular lattice.");
            }

            int k = n - i - j;
            Vector<Pow2.N16> xyz = ReadVector(point.GetProperty("xyz"));
            xyz = ApplyIndexAveraging(xyz, i, j, k);

            var (key, canonicalVec) = LatticeSymmetry.CanonicalizeTriplet(i, j, k, xyz);
            if (!canonical.TryAdd(key, canonicalVec)) {
                Vector<Pow2.N16> previous = canonical[key];
                if (previous.X != canonicalVec.X || previous.Y != canonicalVec.Y || previous.Z != canonicalVec.Z) {
                    throw new JsonException($"Conflicting coordinates for the vertex orbit {key}.");
                }
            }
        }

        return Expand(n, canonical);
    }

    private static DivisionResult LoadCompact(JsonElement root) {
        int n = ReadSubdivision(root, "n");

        if (root.GetProperty("symmetry").GetString() != "s3" || ReadNumber(root.GetProperty("radius")) != 1) {
            throw new JsonException("Compact input must declare s3 symmetry on the unit sphere.");
        }

        bool omitCorners = root.GetProperty("omit_fixed_corners").GetBoolean();
        JsonElement coordinates = root.GetProperty("coordinates");
        Dictionary<(int, int, int), Vector<Pow2.N16>> canonical = [];
        int row = 0;

        foreach ((int i, int j) in LatticeGrid.BuildPointKeys(n)) {
            int k = n - i - j;

            if (i > j || j > k) {
                continue;
            }

            if (omitCorners && k == n) {
                canonical.Add((i, j, k), new Vector<Pow2.N16>(0d, 0d, 1d));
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

    internal static DivisionResult Expand(int n, Dictionary<(int, int, int), Vector<Pow2.N16>> canonical) {
        Vector<Pow2.N16>[,] positions = GridArrayUtil.CreateZeroFilled(n + 1, n + 1);

        foreach (((int i, int j, int k) key, Vector<Pow2.N16> xyz) in canonical) {
            int[] idx = [key.i, key.j, key.k];

            foreach (int[] p in LatticeSymmetry.Permutations) {
                int pi = idx[p[0]];
                int pj = idx[p[1]];

                positions[pi, pj] = LatticeSymmetry.Permute(xyz, p);
            }
        }

        return new DivisionResult(n, positions);
    }

    public static void Save(string path, SymmetricLattice lattice, Vector<Pow2.N16>[,] positions) {
        string directory = Path.GetDirectoryName(path)!;
        Directory.CreateDirectory(directory);
        string temporary = Path.Combine(directory, $".{Path.GetFileName(path)}.{Guid.NewGuid():N}.tmp");
        var representatives = lattice.Representatives
            .Select(rep => LatticeSymmetry.CanonicalizeTriplet(
                rep.Key.I, rep.Key.J, lattice.N - rep.Key.I - rep.Key.J, positions[rep.Key.I, rep.Key.J]))
            .OrderBy(point => point.Item1);

        try {
            using (FileStream output = new(temporary, FileMode.CreateNew)) {
                using Utf8JsonWriter writer = new(output, new JsonWriterOptions { Indented = true });
                writer.WriteStartObject();
                writer.WriteNumber("N", lattice.N);
                writer.WriteStartArray("points");
                foreach (((int i, int j, int _), Vector<Pow2.N16> xyz) in representatives) {
                    writer.WriteStartObject();
                    writer.WriteNumber("i", i);
                    writer.WriteNumber("j", j);
                    writer.WritePropertyName("xyz");
                    writer.WriteRawValue($"[{FormatNumber(xyz.X)}, {FormatNumber(xyz.Y)}, {FormatNumber(xyz.Z)}]");
                    writer.WriteEndObject();
                }
                writer.WriteEndArray();
                writer.WriteEndObject();
                writer.Flush();
                output.WriteByte((byte)'\n');
            }
            File.Move(temporary, path, overwrite: true);
        }
        finally {
            File.Delete(temporary);
        }
    }

    internal static Vector<Pow2.N16> ApplyIndexAveraging(Vector<Pow2.N16> v, int i, int j, int k) {
        MultiPrecision<Pow2.N16> x = v.X, y = v.Y, z = v.Z;

        if (i == j && j == k) {
            x = y = z = MultiPrecision<Pow2.N16>.Sqrt(3d) / 3d;
        }
        else if (i == j) {
            x = y = k > 0 ? (x + y) / 2d : MultiPrecision<Pow2.N16>.Sqrt(2d) / 2d;
        }
        else if (j == k) {
            y = z = i > 0 ? (y + z) / 2d : MultiPrecision<Pow2.N16>.Sqrt(2d) / 2d;
        }
        else if (i == k) {
            x = z = j > 0 ? (x + z) / 2d : MultiPrecision<Pow2.N16>.Sqrt(2d) / 2d;
        }

        return new Vector<Pow2.N16>(x, y, z);
    }

    private static MultiPrecision<Pow2.N16> ReadNumber(JsonElement elem) {
        // Parse the original JSON token so the saved decimal digits survive loading.
        MultiPrecision<Pow2.N16> value = elem.ValueKind switch {
            JsonValueKind.Number => MultiPrecision<Pow2.N16>.Parse(elem.GetRawText(), CultureInfo.InvariantCulture),
            JsonValueKind.String => MultiPrecision<Pow2.N16>.Parse(elem.GetString()!, CultureInfo.InvariantCulture),
            _ => throw new JsonException($"Unsupported number token: {elem.ValueKind}.")
        };
        if (!MultiPrecision<Pow2.N16>.IsFinite(value)) {
            throw new JsonException("Mesh coordinates must be finite.");
        }
        return value;
    }

    private static Vector<Pow2.N16> ReadVector(JsonElement xyz) {
        if (xyz.GetArrayLength() != 3) {
            throw new JsonException("A point must contain three coordinates.");
        }
        return new Vector<Pow2.N16>(ReadNumber(xyz[0]), ReadNumber(xyz[1]), ReadNumber(xyz[2]));
    }

    private static string FormatNumber(MultiPrecision<Pow2.N16> value) {
        // e149 keeps 150 significant digits in the numeric token, without going through double.
        return value == 0 ? "0.0" : value == 1 ? "1.0" : value.ToString("e149", CultureInfo.InvariantCulture);
    }
}
