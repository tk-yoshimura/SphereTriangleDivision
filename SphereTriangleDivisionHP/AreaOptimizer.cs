using DoubleDouble;
using Face = SphereTriangleDivisionHP.SymmetricLattice.Face;
using FaceOrbit = SphereTriangleDivisionHP.SymmetricLattice.FaceOrbit;

namespace SphereTriangleDivisionHP;

internal static class AreaOptimizer {
    public static readonly qdouble DefaultDamping = 1d / (qdouble)1000;
    public static readonly qdouble DefaultGradientTolerance = "1e-45";
    private static readonly qdouble cv_tolerance = "1e-47";
    private static readonly qdouble scale_floor = "1e-30";
    private static readonly qdouble min_damping = "1e-12";
    private static readonly qdouble det_floor_fraction = "1e-8";
    private static readonly qdouble armijo = "1e-4";
    private static readonly qdouble near_full_step = "0.99";

    private readonly record struct TriangleGeometry(Vector3D U, Vector3D V, Vector3D Cross, qdouble Norm);
    private sealed record Evaluation(TriangleGeometry[] Triangles, qdouble[] Residual, qdouble Cv, qdouble Variance);
    private sealed record Linearization((Vector3D First, Vector3D Second)[] Tangents, qdouble[,] Gram,
        qdouble[] UncenteredGradient, qdouble[] Centering, qdouble ResidualSum, qdouble[] Gradient, qdouble Scale);

    public static OptimizationResult Optimize(SymmetricLattice lattice, Vector3D[,]? input, Config config) {
        Vector3D[] reps = [], points = [];
        Evaluation? evaluation = null;
        qdouble detFloor = 0;

        Vector3D[] candidateReps = lattice.Initialize(input);
        Vector3D[] candidate = lattice.Expand(candidateReps);

        lattice.IsFeasible(candidate, 0, out qdouble minDet);

        Evaluation tested = Evaluate(lattice, candidate);

        if (evaluation is null || tested.Variance < evaluation.Variance) {
            (reps, points, evaluation, detFloor) = (candidateReps, candidate, tested, minDet * det_floor_fraction);
        }

        if (evaluation is null) {
            throw new ArgumentException("No feasible axis-permutation-symmetric initial mesh.");
        }

        qdouble initialCv = evaluation.Cv, mu = config.Damping;

        Console.WriteLine($"DOF={lattice.Dimension}/{lattice.TriangleKeys.Length - 1}, " +
                          $"representative faces={lattice.FaceOrbits.Length}/{lattice.TriangleKeys.Length}");

        for (int iteration = 0; ; iteration++) {
            Linearization lin = Linearize(lattice, reps, points, evaluation);
            qdouble residualNorm = qdouble.Sqrt(Dot(evaluation.Residual, evaluation.Residual));
            qdouble gradientNorm = lin.Gradient.Select(qdouble.Abs).DefaultIfEmpty(qdouble.Zero).Max() /
                qdouble.Max(1, qdouble.Sqrt(lin.Scale) * residualNorm);

            if (config.VerboseEvery > 0 && iteration % config.VerboseEvery == 0) {
                Console.WriteLine($"{iteration,4}  planar CV={(double)(100 * evaluation.Cv):G12}%  scaled gradient={(double)gradientNorm:G6}");
            }

            string? reason = lattice.Dimension == 0 ? "No free symmetry-constrained vertices"
                : evaluation.Cv <= cv_tolerance ? "Area CV tolerance reached"
                : gradientNorm <= config.GradientTolerance ? "Scaled gradient tolerance reached"
                : null;

            if (reason is not null) {
                return Result(true, reason);
            }

            if (iteration == config.Iterations) {
                return Result(false, "Maximum iterations reached");
            }

            if (!TryStep(lattice, lin, evaluation, points, reps, detFloor, ref mu, out Vector3D[] nextReps)) {
                return Result(false, "Line search stalled");
            }

            reps = nextReps;
            points = lattice.Expand(reps);
            evaluation = Evaluate(lattice, points);

            OptimizationResult Result(bool converged, string message) =>
                new(lattice.ToGrid(points), iteration, converged, message, initialCv, evaluation.Cv, gradientNorm);
        }
    }

    private static Evaluation Evaluate(SymmetricLattice lattice, Vector3D[] points) {
        FaceOrbit[] orbits = lattice.FaceOrbits;
        int m = lattice.TriangleKeys.Length;
        TriangleGeometry[] geometry = new TriangleGeometry[orbits.Length];
        qdouble areaSum = 0;

        for (int i = 0; i < orbits.Length; i++) {
            Face f = orbits[i].Face;
            Vector3D a = points[f.A], u = points[f.B] - a, v = points[f.C] - a;
            Vector3D cross = Vector3D.Cross(u, v);
            qdouble norm = cross.Norm;

            geometry[i] = new TriangleGeometry(u, v, cross, norm);
            areaSum += orbits[i].Weight * norm * 0.5d;
        }

        qdouble mean = areaSum / m;
        qdouble[] residual = new qdouble[orbits.Length];

        for (int i = 0; i < orbits.Length; i++) {
            residual[i] = m * orbits[i].RootWeight * (0.5d * geometry[i].Norm - mean);
        }

        qdouble variance = Dot(residual, residual) / ((qdouble)m * m * m);

        return new Evaluation(geometry, residual, qdouble.Sqrt(variance) / mean, variance);
    }

    private static Linearization Linearize(SymmetricLattice lattice, Vector3D[] reps, Vector3D[] points, Evaluation eval) {
        int m = lattice.TriangleKeys.Length, d = lattice.Dimension;

        var tangents = lattice.Representatives.Select((r, i) => TangentBasis(r, reps[i])).ToArray();
        var expandedTangents = lattice.Vertices.Select(v => (
            LatticeSymmetry.Permute(tangents[v.Slot].First, v.Axes),
            LatticeSymmetry.Permute(tangents[v.Slot].Second, v.Axes))).ToArray();

        qdouble[,] gram = new qdouble[d, lattice.Bandwidth + 1];
        qdouble[] uncenteredGradient = new qdouble[d], centering = new qdouble[d];
        // qdouble is a reference type. Unused entries in the lower band are zero.
        Array.Fill(uncenteredGradient, qdouble.Zero);
        Array.Fill(centering, qdouble.Zero);
        for (int row = 0; row < d; row++) {
            for (int offset = 0; offset <= Math.Min(row, lattice.Bandwidth); offset++) {
                gram[row, offset] = qdouble.Zero;
            }
        }

        qdouble residualSum = 0;
        int[] columns = new int[6];
        qdouble[] derivatives = new qdouble[6];

        for (int i = 0; i < lattice.FaceOrbits.Length; i++) {
            FaceOrbit orbit = lattice.FaceOrbits[i];
            Face f = orbit.Face;
            Vector3D a = points[f.A], b = points[f.B], c = points[f.C];
            TriangleGeometry tri = eval.Triangles[i];
            Vector3D normal = tri.Cross / tri.Norm;
            qdouble scale = 0.5d * m * orbit.RootWeight;
            int count = 0;

            AddVertex(f.A, b - c);
            AddVertex(f.B, c - a);
            AddVertex(f.C, a - b);

            qdouble residual = eval.Residual[i];
            residualSum += orbit.RootWeight * residual;

            for (int j = 0; j < count; j++) {
                int col = columns[j];
                uncenteredGradient[col] += derivatives[j] * residual;
                centering[col] += derivatives[j] * orbit.RootWeight;

                for (int k = 0; k <= j; k++) {
                    gram[Math.Max(col, columns[k]), Math.Abs(col - columns[k])] += derivatives[j] * derivatives[k];
                }
            }

            void AddVertex(int v, Vector3D oppositeEdge) {
                SymmetricLattice.Representative r = lattice.Representatives[lattice.Vertices[v].Slot];

                if (r.Dimension == 0) {
                    return;
                }

                Vector3D derivative = scale * Vector3D.Cross(oppositeEdge, normal);
                var (first, second) = expandedTangents[v];

                Add(r.Column, Vector3D.Dot(derivative, first));

                if (r.Dimension == 2) {
                    Add(r.Column + 1, Vector3D.Dot(derivative, second));
                }
            }

            void Add(int col, qdouble value) {
                // Two vertices in one face can contribute to the same orbit column.
                int index = Array.IndexOf(columns, col, 0, count);

                if (index >= 0) {
                    derivatives[index] += value;
                }
                else {
                    columns[count] = col;
                    derivatives[count++] = value;
                }
            }
        }

        qdouble[] gradient = new qdouble[d];
        qdouble maxDiagonal = scale_floor;

        for (int j = 0; j < d; j++) {
            gradient[j] = uncenteredGradient[j] - centering[j] * (residualSum / m);
            maxDiagonal = qdouble.Max(maxDiagonal, gram[j, 0] - centering[j] * centering[j] / m);
        }

        return new Linearization(tangents, gram, uncenteredGradient, centering, residualSum, gradient, maxDiagonal);
    }

    private static (Vector3D First, Vector3D Second) TangentBasis(SymmetricLattice.Representative r, Vector3D point) {
        if (r.Dimension == 0) {
            return (Vector3D.Zero, Vector3D.Zero);
        }

        if (r.Dimension == 1) {
            int[] a = r.Groups[0], b = r.Groups[1];
            qdouble na = qdouble.Sqrt(a.Length), nb = qdouble.Sqrt(b.Length);
            qdouble x = SymmetricLattice.Component(point, a[0]) * na;
            qdouble y = SymmetricLattice.Component(point, b[0]) * nb;
            qdouble length = qdouble.Sqrt(x * x + y * y);
            qdouble[] tangent = [qdouble.Zero, qdouble.Zero, qdouble.Zero];

            foreach (int axis in a) {
                tangent[axis] = -y / (na * length);
            }

            foreach (int axis in b) {
                tangent[axis] = x / (nb * length);
            }

            return (new Vector3D(tangent[0], tangent[1], tangent[2]), Vector3D.Zero);
        }

        Vector3D axisVector = point.X <= point.Y && point.X <= point.Z ? new Vector3D(1d, 0d, 0d)
            : point.Y <= point.Z ? new Vector3D(0d, 1d, 0d) : new Vector3D(0d, 0d, 1d);
        Vector3D first = SphericalGeometry.Normalize(Vector3D.Cross(axisVector, point));

        return (first, Vector3D.Cross(point, first));
    }

    private static bool TryStep(SymmetricLattice lattice, Linearization lin, Evaluation evaluation, Vector3D[] points,
                                Vector3D[] reps, qdouble detFloor, ref qdouble mu, out Vector3D[] nextReps) {
        nextReps = reps;

        qdouble[] edgeLengths = lattice.ShortestEdgeLengths(points);

        for (int retry = 0; retry < 12; retry++, mu *= 10) {
            if (!TryDirection(lattice.TriangleKeys.Length, lin, mu * lin.Scale, out qdouble[] direction)) {
                continue;
            }

            qdouble slope = Dot(lin.Gradient, direction);

            if (!(slope < 0) || !qdouble.IsFinite(slope)) {
                continue;
            }

            Vector3D[] tangent = new Vector3D[reps.Length];
            qdouble alpha = 1;

            for (int i = 0; i < tangent.Length; i++) {
                var (first, second) = lin.Tangents[i];
                SymmetricLattice.Representative r = lattice.Representatives[i];

                tangent[i] = r.Dimension == 0 ? Vector3D.Zero : direction[r.Column] * first;

                if (r.Dimension == 2) {
                    tangent[i] += direction[r.Column + 1] * second;
                }

                qdouble length = tangent[i].Norm;

                if (length > 0) {
                    alpha = qdouble.Min(alpha, 0.25d * edgeLengths[i] / length);
                }
            }

            for (int trial = 0; trial < 45; trial++, alpha *= 0.5d) {
                Vector3D[] candidate = new Vector3D[reps.Length], displacement = new Vector3D[reps.Length];

                for (int i = 0; i < reps.Length; i++) {
                    Vector3D p = reps[i], step = alpha * tangent[i];

                    if (tangent[i].Norm == 0) {
                        (candidate[i], displacement[i]) = (p, Vector3D.Zero);
                        continue;
                    }

                    candidate[i] = SphericalGeometry.Normalize(p + step);

                    // Rationalize the change in norm before computing the retraction displacement.
                    qdouble squaredChange = 2 * Vector3D.Dot(p, step) + Vector3D.Dot(step, step);
                    qdouble norm = qdouble.Sqrt(1 + squaredChange);

                    displacement[i] = (step - (squaredChange / (norm + 1)) * p) / norm;
                }

                if (lattice.IsFeasible(lattice.Expand(candidate), detFloor, out _) &&
                    ObjectiveChange(lattice, evaluation, lattice.Expand(displacement)) <= armijo * alpha * slope) {
                    nextReps = candidate;

                    if (alpha >= near_full_step) {
                        mu = qdouble.Max(mu / 3, min_damping);
                    }
                    else if (alpha < 0.25d) {
                        mu = qdouble.Min(mu * 3, 1e12);
                    }

                    return true;
                }
            }
        }

        return false;
    }

    private static bool TryDirection(int m, Linearization lin, qdouble damping, out qdouble[] direction) {
        direction = [];

        if (!BandedCholesky.TryFactor(lin.Gram, damping, out qdouble[,] factor)) {
            return false;
        }

        // Eliminate the single centering variable of the bordered system.
        qdouble[] x = BandedCholesky.Solve(factor, [.. lin.UncenteredGradient.Select(g => -g)]);
        qdouble[] y = BandedCholesky.Solve(factor, lin.Centering);
        qdouble schur = m - Dot(lin.Centering, y);

        if (!(schur > 0)) {
            return false;
        }

        qdouble eta = (lin.ResidualSum + Dot(lin.Centering, x)) / schur;

        for (int i = 0; i < x.Length; i++) {
            x[i] += y[i] * eta;
        }

        direction = x;

        return direction.All(qdouble.IsFinite);
    }

    private static qdouble ObjectiveChange(SymmetricLattice lattice, Evaluation evaluation, Vector3D[] displacement) {
        FaceOrbit[] orbits = lattice.FaceOrbits;
        int m = lattice.TriangleKeys.Length;
        qdouble[] areaChanges = new qdouble[orbits.Length];
        qdouble meanChange = 0;

        for (int i = 0; i < orbits.Length; i++) {
            Face f = orbits[i].Face;
            TriangleGeometry t = evaluation.Triangles[i];
            Vector3D du = displacement[f.B] - displacement[f.A], dv = displacement[f.C] - displacement[f.A];
            Vector3D dq = Vector3D.Cross(du, t.V) + Vector3D.Cross(t.U, dv) + Vector3D.Cross(du, dv);

            areaChanges[i] = 0.5d * Vector3D.Dot(dq, 2 * t.Cross + dq) / ((t.Cross + dq).Norm + t.Norm);
            meanChange += orbits[i].Weight * areaChanges[i];
        }

        meanChange /= m;

        qdouble change = 0;

        for (int i = 0; i < orbits.Length; i++) {
            // Expand the difference of squared residuals before rounding either objective.
            qdouble dr = m * orbits[i].RootWeight * (areaChanges[i] - meanChange);

            change += dr * (evaluation.Residual[i] + 0.5d * dr);
        }

        return change;
    }

    private static qdouble Dot(qdouble[] a, qdouble[] b) {
        qdouble sum = 0;

        for (int i = 0; i < a.Length; i++) {
            sum += a[i] * b[i];
        }

        return sum;
    }
}
