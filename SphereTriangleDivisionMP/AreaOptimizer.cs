using MultiPrecision;
using MultiPrecisionAlgebra;
using Face = SphereTriangleDivisionMP.SymmetricLattice<MultiPrecision.Pow2.N32>.Face;
using FaceOrbit = SphereTriangleDivisionMP.SymmetricLattice<MultiPrecision.Pow2.N32>.FaceOrbit;
using SymmetricLattice = SphereTriangleDivisionMP.SymmetricLattice<MultiPrecision.Pow2.N32>;

namespace SphereTriangleDivisionMP;

internal static class AreaOptimizer {
    public static readonly MultiPrecision<Pow2.N32> DefaultDamping = 1 / (MultiPrecision<Pow2.N32>)1000;
    public static readonly MultiPrecision<Pow2.N32> DefaultGradientTolerance = "1e-270";
    private static readonly MultiPrecision<Pow2.N32> cv_tolerance = "1e-280";
    private static readonly MultiPrecision<Pow2.N32> scale_floor = "1e-150";
    private static readonly MultiPrecision<Pow2.N32> min_damping = "1e-60";
    private static readonly MultiPrecision<Pow2.N32> det_floor_fraction = "1e-40";
    private static readonly MultiPrecision<Pow2.N32> armijo = "1e-4";
    private static readonly MultiPrecision<Pow2.N32> near_full_step = "0.99";

    private readonly record struct TriangleGeometry(Vector<Pow2.N32> U, Vector<Pow2.N32> V, Vector<Pow2.N32> Cross, MultiPrecision<Pow2.N32> Norm);
    private sealed record Evaluation(TriangleGeometry[] Triangles, MultiPrecision<Pow2.N32>[] Residual, MultiPrecision<Pow2.N32> Cv);
    private sealed record Linearization((Vector<Pow2.N32> First, Vector<Pow2.N32> Second)[] Tangents, MultiPrecision<Pow2.N32>[,] Gram,
        MultiPrecision<Pow2.N32>[] UncenteredGradient, MultiPrecision<Pow2.N32>[] Centering, MultiPrecision<Pow2.N32> ResidualSum, MultiPrecision<Pow2.N32>[] Gradient, MultiPrecision<Pow2.N32> Scale);

    public static OptimizationResult Optimize(SymmetricLattice lattice, Vector<Pow2.N32>[,]? input, Config config) {
        Vector<Pow2.N32>[] reps = lattice.Initialize(input);
        Vector<Pow2.N32>[] points = lattice.Expand(reps);
        if (!lattice.IsFeasible(points, 0, out MultiPrecision<Pow2.N32> minDet)) {
            throw new ArgumentException("No feasible axis-permutation-symmetric initial mesh.");
        }

        Evaluation evaluation = Evaluate(lattice, points);
        MultiPrecision<Pow2.N32> detFloor = minDet * det_floor_fraction;
        MultiPrecision<Pow2.N32> initialCv = evaluation.Cv, mu = config.Damping;

        Console.WriteLine($"DOF={lattice.Dimension}/{lattice.TriangleKeys.Length - 1}, " +
                          $"representative faces={lattice.FaceOrbits.Length}/{lattice.TriangleKeys.Length}");

        if (lattice.Dimension == 0) {
            return new(lattice.ToGrid(points), 0, true, "No free symmetry-constrained vertices", initialCv, evaluation.Cv, 0, 0);
        }

        MultiPrecision<Pow2.N32> initialGradient = 0;
        for (int iteration = 0; ; iteration++) {
            Linearization lin = Linearize(lattice, reps, points, evaluation);
            MultiPrecision<Pow2.N32> residualNorm = MultiPrecision<Pow2.N32>.Sqrt(Dot(evaluation.Residual, evaluation.Residual));
            MultiPrecision<Pow2.N32> gradientNorm = lin.Gradient.Select(MultiPrecision<Pow2.N32>.Abs).Max() /
                MultiPrecision<Pow2.N32>.Max(1, MultiPrecision<Pow2.N32>.Sqrt(lin.Scale) * residualNorm);

            if (iteration == 0) {
                initialGradient = gradientNorm;
            }

            if (config.VerboseEvery > 0 && iteration % config.VerboseEvery == 0) {
                Console.WriteLine($"{iteration,4}  planar CV={100 * evaluation.Cv:e12}%  scaled gradient={gradientNorm:e5}");
            }

            string? reason = evaluation.Cv <= cv_tolerance ? "Area CV tolerance reached"
                : gradientNorm <= config.GradientTolerance ? "Scaled gradient tolerance reached"
                : null;

            if (reason is not null) {
                return Result(true, reason);
            }

            if (iteration == config.Iterations) {
                return Result(false, "Maximum iterations reached");
            }

            if (!TryStep(lattice, lin, evaluation, points, reps, detFloor, ref mu, out Vector<Pow2.N32>[] nextReps)) {
                return Result(false, "Line search stalled");
            }

            reps = nextReps;
            points = lattice.Expand(reps);
            evaluation = Evaluate(lattice, points);

            OptimizationResult Result(bool converged, string message) =>
                new(lattice.ToGrid(points), iteration, converged, message, initialCv, evaluation.Cv, initialGradient, gradientNorm);
        }
    }

    private static Evaluation Evaluate(SymmetricLattice lattice, Vector<Pow2.N32>[] points) {
        FaceOrbit[] orbits = lattice.FaceOrbits;
        int m = lattice.TriangleKeys.Length;
        TriangleGeometry[] geometry = new TriangleGeometry[orbits.Length];
        MultiPrecision<Pow2.N32> areaSum = 0;

        for (int i = 0; i < orbits.Length; i++) {
            Face f = orbits[i].Face;
            Vector<Pow2.N32> a = points[f.A], u = points[f.B] - a, v = points[f.C] - a;
            Vector<Pow2.N32> cross = Vector<Pow2.N32>.Cross(u, v);
            MultiPrecision<Pow2.N32> norm = cross.Norm;

            geometry[i] = new TriangleGeometry(u, v, cross, norm);
            areaSum += orbits[i].Weight * norm * 0.5d;
        }

        MultiPrecision<Pow2.N32> mean = areaSum / m;
        MultiPrecision<Pow2.N32>[] residual = new MultiPrecision<Pow2.N32>[orbits.Length];

        for (int i = 0; i < orbits.Length; i++) {
            residual[i] = m * orbits[i].RootWeight * (0.5d * geometry[i].Norm - mean);
        }

        MultiPrecision<Pow2.N32> variance = Dot(residual, residual) / ((MultiPrecision<Pow2.N32>)m * m * m);

        return new Evaluation(geometry, residual, MultiPrecision<Pow2.N32>.Sqrt(variance) / mean);
    }

    private static Linearization Linearize(SymmetricLattice lattice, Vector<Pow2.N32>[] reps, Vector<Pow2.N32>[] points, Evaluation eval) {
        int m = lattice.TriangleKeys.Length, d = lattice.Dimension;

        var tangents = lattice.Representatives.Select((r, i) => TangentBasis(r, reps[i])).ToArray();
        var expandedTangents = lattice.Vertices.Select(v => (
            LatticeSymmetry.Permute(tangents[v.Slot].First, v.Axes),
            LatticeSymmetry.Permute(tangents[v.Slot].Second, v.Axes))).ToArray();

        MultiPrecision<Pow2.N32>[,] gram = new MultiPrecision<Pow2.N32>[d, lattice.Bandwidth + 1];
        MultiPrecision<Pow2.N32>[] uncenteredGradient = new MultiPrecision<Pow2.N32>[d], centering = new MultiPrecision<Pow2.N32>[d];
        // MultiPrecision is a reference type. Unused entries in the lower band are zero.
        MultiPrecision<Pow2.N32> zero = MultiPrecision<Pow2.N32>.Zero;
        Array.Fill(uncenteredGradient, zero);
        Array.Fill(centering, zero);
        for (int row = 0; row < d; row++) {
            for (int offset = 0; offset <= Math.Min(row, lattice.Bandwidth); offset++) {
                gram[row, offset] = zero;
            }
        }

        MultiPrecision<Pow2.N32> residualSum = 0;
        int[] columns = new int[6];
        MultiPrecision<Pow2.N32>[] derivatives = new MultiPrecision<Pow2.N32>[6];

        for (int i = 0; i < lattice.FaceOrbits.Length; i++) {
            FaceOrbit orbit = lattice.FaceOrbits[i];
            Face f = orbit.Face;
            Vector<Pow2.N32> a = points[f.A], b = points[f.B], c = points[f.C];
            TriangleGeometry tri = eval.Triangles[i];
            Vector<Pow2.N32> normal = tri.Cross / tri.Norm;
            MultiPrecision<Pow2.N32> scale = 0.5d * m * orbit.RootWeight;
            int count = 0;

            AddVertex(f.A, b - c);
            AddVertex(f.B, c - a);
            AddVertex(f.C, a - b);

            MultiPrecision<Pow2.N32> residual = eval.Residual[i];
            residualSum += orbit.RootWeight * residual;

            for (int j = 0; j < count; j++) {
                int col = columns[j];
                uncenteredGradient[col] += derivatives[j] * residual;
                centering[col] += derivatives[j] * orbit.RootWeight;

                for (int k = 0; k <= j; k++) {
                    gram[Math.Max(col, columns[k]), Math.Abs(col - columns[k])] += derivatives[j] * derivatives[k];
                }
            }

            void AddVertex(int v, Vector<Pow2.N32> oppositeEdge) {
                SymmetricLattice.Representative r = lattice.Representatives[lattice.Vertices[v].Slot];

                if (r.Dimension == 0) {
                    return;
                }

                Vector<Pow2.N32> derivative = scale * Vector<Pow2.N32>.Cross(oppositeEdge, normal);
                var (first, second) = expandedTangents[v];

                Add(r.Column, Vector<Pow2.N32>.Dot(derivative, first));

                if (r.Dimension == 2) {
                    Add(r.Column + 1, Vector<Pow2.N32>.Dot(derivative, second));
                }
            }

            void Add(int col, MultiPrecision<Pow2.N32> value) {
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

        MultiPrecision<Pow2.N32>[] gradient = new MultiPrecision<Pow2.N32>[d];
        MultiPrecision<Pow2.N32> maxDiagonal = scale_floor;

        for (int j = 0; j < d; j++) {
            gradient[j] = uncenteredGradient[j] - centering[j] * (residualSum / m);
            maxDiagonal = MultiPrecision<Pow2.N32>.Max(maxDiagonal, gram[j, 0] - centering[j] * centering[j] / m);
        }

        return new Linearization(tangents, gram, uncenteredGradient, centering, residualSum, gradient, maxDiagonal);
    }

    private static (Vector<Pow2.N32> First, Vector<Pow2.N32> Second) TangentBasis(SymmetricLattice.Representative r, Vector<Pow2.N32> point) {
        if (r.Dimension == 0) {
            return ((0, 0, 0), (0, 0, 0));
        }

        if (r.Dimension == 1) {
            int[] a = r.Groups[0], b = r.Groups[1];
            MultiPrecision<Pow2.N32> na = MultiPrecision<Pow2.N32>.Sqrt(a.Length), nb = MultiPrecision<Pow2.N32>.Sqrt(b.Length);
            MultiPrecision<Pow2.N32> x = SymmetricLattice.Component(point, a[0]) * na;
            MultiPrecision<Pow2.N32> y = SymmetricLattice.Component(point, b[0]) * nb;
            MultiPrecision<Pow2.N32> length = MultiPrecision<Pow2.N32>.Sqrt(x * x + y * y);
            MultiPrecision<Pow2.N32>[] tangent = [0, 0, 0];

            foreach (int axis in a) {
                tangent[axis] = -y / (na * length);
            }

            foreach (int axis in b) {
                tangent[axis] = x / (nb * length);
            }

            return (new Vector<Pow2.N32>(tangent[0], tangent[1], tangent[2]), (0, 0, 0));
        }

        Vector<Pow2.N32> axisVector = point.X <= point.Y && point.X <= point.Z ? new Vector<Pow2.N32>(1d, 0d, 0d)
            : point.Y <= point.Z ? new Vector<Pow2.N32>(0d, 1d, 0d) : new Vector<Pow2.N32>(0d, 0d, 1d);
        Vector<Pow2.N32> first = SphericalGeometry.Normalize(Vector<Pow2.N32>.Cross(axisVector, point));

        return (first, Vector<Pow2.N32>.Cross(point, first));
    }

    private static bool TryStep(SymmetricLattice lattice, Linearization lin, Evaluation evaluation, Vector<Pow2.N32>[] points,
                                Vector<Pow2.N32>[] reps, MultiPrecision<Pow2.N32> detFloor, ref MultiPrecision<Pow2.N32> mu, out Vector<Pow2.N32>[] nextReps) {
        nextReps = reps;

        MultiPrecision<Pow2.N32>[] edgeLengths = lattice.ShortestEdgeLengths(points);

        for (int retry = 0; retry < 12; retry++, mu *= 10) {
            if (!TryDirection(lattice.TriangleKeys.Length, lin, mu * lin.Scale, out MultiPrecision<Pow2.N32>[] direction)) {
                continue;
            }

            MultiPrecision<Pow2.N32> slope = Dot(lin.Gradient, direction);

            if (!(slope < 0) || !MultiPrecision<Pow2.N32>.IsFinite(slope)) {
                continue;
            }

            Vector<Pow2.N32>[] tangent = Enumerable.Repeat<Vector<Pow2.N32>>((0, 0, 0), reps.Length).ToArray();
            MultiPrecision<Pow2.N32> alpha = 1;

            for (int i = 0; i < tangent.Length; i++) {
                var (first, second) = lin.Tangents[i];
                SymmetricLattice.Representative r = lattice.Representatives[i];

                tangent[i] = r.Dimension == 0 ? (0, 0, 0) : direction[r.Column] * first;

                if (r.Dimension == 2) {
                    tangent[i] += direction[r.Column + 1] * second;
                }

                MultiPrecision<Pow2.N32> length = tangent[i].Norm;

                if (length > 0) {
                    alpha = MultiPrecision<Pow2.N32>.Min(alpha, 0.25d * edgeLengths[i] / length);
                }
            }

            for (int trial = 0; trial < 45; trial++, alpha *= 0.5d) {
                Vector<Pow2.N32>[] candidate = Enumerable.Repeat<Vector<Pow2.N32>>((0, 0, 0), reps.Length).ToArray();
                Vector<Pow2.N32>[] displacement = Enumerable.Repeat<Vector<Pow2.N32>>((0, 0, 0), reps.Length).ToArray();

                for (int i = 0; i < reps.Length; i++) {
                    Vector<Pow2.N32> p = reps[i], step = alpha * tangent[i];

                    if (tangent[i].Norm == 0) {
                        (candidate[i], displacement[i]) = (p, (0, 0, 0));
                        continue;
                    }

                    candidate[i] = SphericalGeometry.Normalize(p + step);

                    // Rationalize the change in norm before computing the retraction displacement.
                    MultiPrecision<Pow2.N32> squaredChange = 2 * Vector<Pow2.N32>.Dot(p, step) + Vector<Pow2.N32>.Dot(step, step);
                    MultiPrecision<Pow2.N32> norm = MultiPrecision<Pow2.N32>.Sqrt(1 + squaredChange);

                    displacement[i] = (step - (squaredChange / (norm + 1)) * p) / norm;
                }

                if (lattice.IsFeasible(lattice.Expand(candidate), detFloor, out _) &&
                    ObjectiveChange(lattice, evaluation, lattice.Expand(displacement)) <= armijo * alpha * slope) {
                    nextReps = candidate;

                    if (alpha >= near_full_step) {
                        mu = MultiPrecision<Pow2.N32>.Max(mu / 3, min_damping);
                    }
                    else if (alpha < 0.25d) {
                        mu = MultiPrecision<Pow2.N32>.Min(mu * 3, 1e12);
                    }

                    return true;
                }
            }
        }

        return false;
    }

    private static bool TryDirection(int m, Linearization lin, MultiPrecision<Pow2.N32> damping, out MultiPrecision<Pow2.N32>[] direction) {
        direction = [];

        if (!BandedCholesky.TryFactor(lin.Gram, damping, out MultiPrecision<Pow2.N32>[,] factor)) {
            return false;
        }

        // Eliminate the single centering variable of the bordered system.
        MultiPrecision<Pow2.N32>[] x = BandedCholesky.Solve(factor, [.. lin.UncenteredGradient.Select(g => -g)]);
        MultiPrecision<Pow2.N32>[] y = BandedCholesky.Solve(factor, lin.Centering);
        MultiPrecision<Pow2.N32> schur = m - Dot(lin.Centering, y);

        if (!(schur > 0)) {
            return false;
        }

        MultiPrecision<Pow2.N32> eta = (lin.ResidualSum + Dot(lin.Centering, x)) / schur;

        for (int i = 0; i < x.Length; i++) {
            x[i] += y[i] * eta;
        }

        direction = x;

        return direction.All(MultiPrecision<Pow2.N32>.IsFinite);
    }

    private static MultiPrecision<Pow2.N32> ObjectiveChange(SymmetricLattice lattice, Evaluation evaluation, Vector<Pow2.N32>[] displacement) {
        FaceOrbit[] orbits = lattice.FaceOrbits;
        int m = lattice.TriangleKeys.Length;
        MultiPrecision<Pow2.N32>[] areaChanges = new MultiPrecision<Pow2.N32>[orbits.Length];
        MultiPrecision<Pow2.N32> meanChange = 0;

        for (int i = 0; i < orbits.Length; i++) {
            Face f = orbits[i].Face;
            TriangleGeometry t = evaluation.Triangles[i];
            Vector<Pow2.N32> du = displacement[f.B] - displacement[f.A], dv = displacement[f.C] - displacement[f.A];
            Vector<Pow2.N32> dq = Vector<Pow2.N32>.Cross(du, t.V) + Vector<Pow2.N32>.Cross(t.U, dv) + Vector<Pow2.N32>.Cross(du, dv);

            areaChanges[i] = 0.5d * Vector<Pow2.N32>.Dot(dq, 2 * t.Cross + dq) / ((t.Cross + dq).Norm + t.Norm);
            meanChange += orbits[i].Weight * areaChanges[i];
        }

        meanChange /= m;

        MultiPrecision<Pow2.N32> change = 0;

        for (int i = 0; i < orbits.Length; i++) {
            // Expand the difference of squared residuals before rounding either objective.
            MultiPrecision<Pow2.N32> dr = m * orbits[i].RootWeight * (areaChanges[i] - meanChange);

            change += dr * (evaluation.Residual[i] + 0.5d * dr);
        }

        return change;
    }

    private static MultiPrecision<Pow2.N32> Dot(MultiPrecision<Pow2.N32>[] a, MultiPrecision<Pow2.N32>[] b) {
        MultiPrecision<Pow2.N32> sum = 0;

        for (int i = 0; i < a.Length; i++) {
            sum += a[i] * b[i];
        }

        return sum;
    }
}
