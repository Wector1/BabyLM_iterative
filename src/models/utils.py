from __future__ import annotations


def _parse_custom_repetition(factor: str, num_layers: int) -> list[int]:
    groups: list[tuple[int, int, int]] = []
    covered: set[int] = set()
    for part in factor.split(","):
        part = part.strip()
        pieces = part.split(":")
        if len(pieces) < 2 or len(pieces) > 3:
            raise ValueError(
                f"Invalid custom repetition group '{part}', expected 's:e' or 's:e:r'"
            )
        s, e = int(pieces[0]), int(pieces[1])
        r = int(pieces[2]) if len(pieces) == 3 else 1
        if s > e:
            raise ValueError(
                f"Invalid custom repetition group '{part}': start ({s}) > end ({e})"
            )
        if r < 1:
            raise ValueError(
                f"Invalid custom repetition group '{part}': repetitions ({r}) must be >= 1"
            )
        for i in range(s, e + 1):
            if i in covered:
                raise ValueError(
                    f"Layer {i} appears in multiple custom repetition groups"
                )
            covered.add(i)
        groups.append((s, e, r))

    indices: list[int] = []
    group_map: dict[int, tuple[int, int, int]] = {}
    for s, e, r in groups:
        group_map[s] = (s, e, r)

    for i in range(num_layers):
        if i in group_map:
            s, e, r = group_map[i]
            indices.extend([j for _ in range(r) for j in range(s, e + 1)])
        elif i not in covered:
            indices.append(i)

    return indices


def build_repetition_indices(
    num_layers: int, factor: int | str, schema: str = "layer_repetition"
) -> list[int]:
    if schema == "custom_repetition":
        if not isinstance(factor, str):
            raise ValueError(
                f"custom_repetition schema requires factor to be a string, got {type(factor).__name__}"
            )
        return _parse_custom_repetition(factor, num_layers)

    if not isinstance(factor, int):
        raise ValueError(
            f"Non-custom schemas require factor to be an int, got {type(factor).__name__}"
        )
    if factor < 1:
        raise ValueError(f"repetition factor must be >= 1, got {factor}")
    if factor == 1:
        return list(range(num_layers))
    if schema == "layer_repetition":
        return [i for i in range(num_layers) for _ in range(factor)]
    if schema == "model_repetition":
        return [i for _ in range(factor) for i in range(num_layers)]
    raise ValueError(
        f"Unknown repetition schema: '{schema}'. "
        f"Supported schemas: 'layer_repetition', 'model_repetition', 'custom_repetition'"
    )
