using DoubleDouble;

namespace SphereTriangleDivisionHP;

internal sealed class Vector3D(qdouble x, qdouble y, qdouble z) {
    public static Vector3D Zero { get; } = new(qdouble.Zero, qdouble.Zero, qdouble.Zero);

    public qdouble X { get; } = x;
    public qdouble Y { get; } = y;
    public qdouble Z { get; } = z;
    public qdouble Norm => qdouble.Hypot(qdouble.Hypot(X, Y), Z);

    public static Vector3D operator +(Vector3D a, Vector3D b) =>
        new(a.X + b.X, a.Y + b.Y, a.Z + b.Z);

    public static Vector3D operator -(Vector3D a, Vector3D b) =>
        new(a.X - b.X, a.Y - b.Y, a.Z - b.Z);

    public static Vector3D operator *(qdouble scale, Vector3D v) =>
        new(scale * v.X, scale * v.Y, scale * v.Z);

    public static Vector3D operator /(Vector3D v, qdouble scale) =>
        new(v.X / scale, v.Y / scale, v.Z / scale);

    public static qdouble Dot(Vector3D a, Vector3D b) =>
        a.X * b.X + a.Y * b.Y + a.Z * b.Z;

    public static Vector3D Cross(Vector3D a, Vector3D b) =>
        new(a.Y * b.Z - a.Z * b.Y, a.Z * b.X - a.X * b.Z, a.X * b.Y - a.Y * b.X);
}
