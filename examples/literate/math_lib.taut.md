# Literate Math Module (`math_lib.taut.md`)

Files named `*.taut.md` are **importable Literate Taut modules**: other `.taut` or `.md` files can
`import math_lib` and call their exported verified functions!

```taut
pub pure fn clamp_percent(x Int) Int
    ensures 0 <= result && result <= 100
{
    if x < 0 { 0 } else if x > 100 { 100 } else { x }
}

@test
fn clamp_percent_bounds() {
    assert clamp_percent(-5) == 0
    assert clamp_percent(42) == 42
    assert clamp_percent(150) == 100
}
```
