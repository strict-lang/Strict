# Strict.Math
Datatypes to make it easier to work with mathematics, algebra, equations, 2D and 3D trigonometry.
`Vector2(x, y).Atan` is the arc tangent of y / x in degrees from +Y towards +X (`Vector2(1, 0).Atan is 90`), the arc tangent of any number is `Number.Atan` in degrees (`Degrees(60).Tan.Atan is 60`). Vector2 direction constants use screen coordinates (Y down). Positive rotation maps
(1, 0) to (0, 1); games using Y up must convert at the screen boundary.

The package also covers 3D transforms, precision arithmetic, seeded randomness and batch evaluation.

See [development notes](../Development.md#math).
