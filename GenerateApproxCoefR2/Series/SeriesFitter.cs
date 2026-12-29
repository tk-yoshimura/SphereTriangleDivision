namespace GenerateApproxCoefR2;

internal static class SeriesFitter {
    public static SeriesModel Fit(SeriesModel initial, SeriesSample[] samples, int iterations) {
        SeriesModel model = initial;
        double damping = 1e-3;
        for (int iteration = 0; iteration < iterations; iteration++) {
            Linearization linear = new(model, samples);
            bool accepted = false;
            for (int attempt = 0; attempt < 5; attempt++) {
                double[] step = linear.Step(damping);
                double[] values = new double[step.Length];
                for (int i = 0; i < step.Length; i++) {
                    values[i] = model.Coefficients[i] + step[i];
                }
                SeriesModel candidate = new(model.Layout, values);
                double loss = Loss(candidate, samples);
                if (loss < linear.Loss && candidate.DenominatorBounds() is not null) {
                    model = candidate;
                    damping = Math.Max(1e-10, damping / 3);
                    accepted = true;
                    if (linear.Loss - loss <= 1e-9*linear.Loss) {
                        return model;
                    }
                    break;
                }
                damping *= 10;
            }
            if (!accepted) {
                break;
            }
        }
        return model;
    }

    private static double Loss(SeriesModel model, SeriesSample[] samples) {
        double loss = 0;
        foreach (SeriesSample sample in samples) {
            var (x, y) = model.Predict(sample);
            double rx = x - sample.TargetX, ry = y - sample.TargetY;
            loss += rx*rx + ry*ry;
        }
        return loss;
    }

    private sealed class Linearization {
        private readonly SeriesSample[] samples;
        private readonly JacobianBlock[] blocks;
        private readonly Derivative[] derivatives;
        private readonly double[] scale, rhs;

        public Linearization(SeriesModel model, SeriesSample[] samples) {
            this.samples = samples;
            blocks = model.Layout.Blocks;
            int size = model.Layout.Count;
            derivatives = new Derivative[samples.Length*blocks.Length];
            double[] gradient = new double[size], diagonal = new double[size];
            for (int s = 0; s < samples.Length; s++) {
                SeriesSample sample = samples[s];
                Span<Derivative> row = derivatives.AsSpan(s*blocks.Length, blocks.Length);
                var (x, y) = model.Predict(sample, row);
                double errorX = x - sample.TargetX, errorY = y - sample.TargetY;
                Loss += errorX*errorX + errorY*errorY;
                for (int b = 0; b < blocks.Length; b++) {
                    JacobianBlock block = blocks[b];
                    Derivative d = row[b];
                    double g = d.X*errorX + d.Y*errorY;
                    double norm = d.X*d.X + d.Y*d.Y;
                    for (int i = 0; i < block.Count; i++) {
                        double a = sample.Basis[block.BasisStart + i];
                        gradient[block.Start + i] += g*a;
                        diagonal[block.Start + i] += norm*a*a;
                    }
                }
            }
            scale = new double[size];
            rhs = new double[size];
            for (int i = 0; i < size; i++) {
                scale[i] = diagonal[i] > 0 ? 1 / Math.Sqrt(diagonal[i]) : 0;
                rhs[i] = -scale[i]*gradient[i];
            }
        }

        public double Loss { get; }

        public double[] Step(double damping) {
            // Solve the diagonally scaled, damped normal system without forming J or J^T J.
            int size = rhs.Length;
            double[] step = new double[size], product = new double[size], unscaled = new double[size];
            double[] residual = (double[])rhs.Clone(), direction = (double[])rhs.Clone();
            double squared = Dot(residual, residual);
            double stop = squared*1e-8;
            for (int iteration = 0; iteration < Math.Min(48, size) && squared > stop; iteration++) {
                Multiply(direction, product, unscaled, damping);
                double curvature = Dot(direction, product);
                if (!(curvature > 0) || !double.IsFinite(curvature)) {
                    break;
                }
                double alpha = squared / curvature;
                for (int i = 0; i < size; i++) {
                    step[i] += alpha*direction[i];
                    residual[i] -= alpha*product[i];
                }
                double next = Dot(residual, residual);
                double beta = next / squared;
                for (int i = 0; i < size; i++) {
                    direction[i] = residual[i] + beta*direction[i];
                }
                squared = next;
            }
            for (int i = 0; i < size; i++) {
                step[i] *= scale[i];
            }
            return step;
        }

        private void Multiply(double[] direction, double[] product, double[] unscaled, double damping) {
            Array.Clear(product);
            for (int i = 0; i < direction.Length; i++) {
                unscaled[i] = scale[i]*direction[i];
            }
            for (int s = 0; s < samples.Length; s++) {
                double[] basis = samples[s].Basis;
                int offset = s*blocks.Length;
                double x = 0, y = 0;
                for (int b = 0; b < blocks.Length; b++) {
                    JacobianBlock block = blocks[b];
                    Derivative d = derivatives[offset + b];
                    double sum = 0;
                    for (int i = 0; i < block.Count; i++) {
                        sum += unscaled[block.Start + i]*basis[block.BasisStart + i];
                    }
                    x += sum*d.X;
                    y += sum*d.Y;
                }
                for (int b = 0; b < blocks.Length; b++) {
                    JacobianBlock block = blocks[b];
                    Derivative d = derivatives[offset + b];
                    double sum = x*d.X + y*d.Y;
                    for (int i = 0; i < block.Count; i++) {
                        product[block.Start + i] += sum*basis[block.BasisStart + i];
                    }
                }
            }
            for (int i = 0; i < direction.Length; i++) {
                product[i] = scale[i]*product[i] + damping*direction[i];
            }
        }

        private static double Dot(double[] a, double[] b) {
            double sum = 0;
            for (int i = 0; i < a.Length; i++) {
                sum += a[i]*b[i];
            }
            return sum;
        }
    }
}
