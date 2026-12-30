using System.Diagnostics;

namespace GenerateApproxCoefR3;

internal sealed class RunLog : IDisposable {
    private readonly Stopwatch clock = Stopwatch.StartNew();
    private readonly StreamWriter writer;

    public RunLog(string output) {
        DirectoryPath = Path.GetFullPath(Path.Combine(output, $"run-{DateTime.UtcNow:yyyyMMdd-HHmmss}-{Guid.NewGuid():N}"));
        Directory.CreateDirectory(DirectoryPath);
        writer = File.CreateText(Path.Combine(DirectoryPath, "progress.log"));
        writer.AutoFlush = true;
    }

    public string DirectoryPath { get; }

    public void Write(string message) {
        string line = FormattableString.Invariant($@"[{clock.Elapsed:hh\:mm\:ss}] {message}");
        Console.WriteLine(line);
        writer.WriteLine(line);
    }

    public void Dispose() => writer.Dispose();
}
