using System.Text.Json;

namespace GenerateApproxCoefR2;

internal sealed record RawSample(string? I, string? J, string X, string Y, string Z);
internal sealed record CompactMesh(string Symmetry, string Radius, bool OmitCorners, string RepresentativeCount, string VertexCount);
internal sealed record RawMesh(string Path, int ExpectedN, string N, RawSample[] Samples, CompactMesh? Compact);

internal static class SampleLoader {
    public static IEnumerable<RawMesh> Load(SearchOptions options) {
        for (int n = options.MinN; n <= options.MaxN; n++) {
            yield return Load(options.InputDirectory, n);
        }
    }

    public static RawMesh Load(string directory, int n) => Read(Path.Combine(directory, $"division_result_{n}.json"), n);

    private static RawMesh Read(string path, int expectedN) {
        using FileStream input = File.OpenRead(path);
        using JsonDocument document = JsonDocument.Parse(input);
        JsonElement root = document.RootElement;

        if (!root.TryGetProperty("schema", out JsonElement schema)) {
            RawSample[] samples = [.. root.GetProperty("points").EnumerateArray().Select(point =>
                ReadSample(point.GetProperty("xyz"), NumberText(point, "i"), NumberText(point, "j")))];
            return new RawMesh(path, expectedN, NumberText(root, "N"), samples, null);
        }

        if (schema.GetString() != "octant-mesh-coordinates/v1") {
            throw new JsonException($"Unrecognized mesh coordinate schema in {path}.");
        }
        CompactMesh compact = new(root.GetProperty("symmetry").GetString()!, NumberText(root, "radius"),
            root.GetProperty("omit_fixed_corners").GetBoolean(), NumberText(root, "representative_count"),
            NumberText(root, "vertex_count"));
        RawSample[] coordinates = [.. root.GetProperty("coordinates").EnumerateArray().Select(xyz => ReadSample(xyz))];
        return new RawMesh(path, expectedN, NumberText(root, "n"), coordinates, compact);
    }

    private static RawSample ReadSample(JsonElement xyz, string? i = null, string? j = null) {
        if (xyz.GetArrayLength() != 3) {
            throw new JsonException("A point must contain three coordinates.");
        }
        return new RawSample(i, j, NumberText(xyz[0]), NumberText(xyz[1]), NumberText(xyz[2]));
    }

    private static string NumberText(JsonElement obj, string property) => NumberText(obj.GetProperty(property));

    private static string NumberText(JsonElement element) => element.ValueKind switch {
        JsonValueKind.Number => element.GetRawText(),
        JsonValueKind.String => element.GetString()!,
        _ => throw new JsonException($"Expected a numeric token, got {element.ValueKind}."),
    };
}
