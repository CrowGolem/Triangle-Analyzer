from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# USER SETTINGS
# ============================================================

EXCEL_FILEPATH = r"C:\Users\user\OneDrive\Desktop\triangle.xlsx"
SHEET_NAME = "triangle_zoom,c9"
TIME_COLUMN = "time"
VOLTAGE_COLUMN = "V"
TIME_UNIT = "s"  # "s", "ms", "us", or "ns"

NOISE_MULTIPLIER = 8.0
MIN_JUMP_FRACTION = 0.002

# Lower values expand detected steep regions farther toward the true bottom.
ORIGINAL_STEEP_REGION_FRACTION = 0.25

MIN_INTERVAL_WIDTH_US = 0.0
MAX_INTERVAL_WIDTH_US = float("inf")

# Keep this unchanged because the rising-side averaging already works.
HORIZONTAL_THRESHOLD_FRACTION = 1.0

ENABLE_MISSING_INTERVAL_RECOVERY = True
MISSING_INTERVAL_GAP_FACTOR = 1.60
MAX_INSERTED_STARTS_PER_GAP = 10
RECOVERY_SEARCH_FRACTION = 0.40
RECOVERY_EDGE_THRESHOLD_FRACTION = 0.45
RECOVERY_STEEP_REGION_FRACTION = 0.35
MIN_RECOVERY_SCORE = 0.30
MAX_BOUNDARY_RECOVERY_INTERVALS = 12
BOUNDARY_FLAT_WINDOW_SAMPLES = 9
BOUNDARY_FLAT_THRESHOLD_FRACTION = 0.35
BOUNDARY_FLAT_FRACTION = 0.85

MIN_EDGES_BETWEEN_TIPS = 3
SHOW_INTERVAL_LABELS = False

TIME_TO_SECONDS = {
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
}


# ============================================================
# LOAD DATA
# ============================================================

def load_excel_data():
    filepath = Path(EXCEL_FILEPATH).expanduser()

    if not filepath.exists():
        raise FileNotFoundError(f"Excel file was not found:\n{filepath}")

    if TIME_UNIT not in TIME_TO_SECONDS:
        raise ValueError("TIME_UNIT must be 's', 'ms', 'us', or 'ns'.")

    workbook = pd.ExcelFile(filepath)

    if SHEET_NAME not in workbook.sheet_names:
        sheets = "\n".join(
            f"  - {name}"
            for name in workbook.sheet_names
        )

        raise ValueError(
            f"Worksheet '{SHEET_NAME}' was not found.\n\n"
            f"Available worksheets:\n{sheets}"
        )

    df = pd.read_excel(
        filepath,
        sheet_name=SHEET_NAME,
    )

    missing = [
        name
        for name in (
            TIME_COLUMN,
            VOLTAGE_COLUMN,
        )
        if name not in df.columns
    ]

    if missing:
        columns = "\n".join(
            f"  - {name}"
            for name in df.columns
        )

        raise ValueError(
            f"Missing column(s): {missing}\n\n"
            f"Available columns:\n{columns}"
        )

    data = df[
        [
            TIME_COLUMN,
            VOLTAGE_COLUMN,
        ]
    ].copy()

    data[TIME_COLUMN] = pd.to_numeric(
        data[TIME_COLUMN],
        errors="coerce",
    )

    data[VOLTAGE_COLUMN] = pd.to_numeric(
        data[VOLTAGE_COLUMN],
        errors="coerce",
    )

    data = data.dropna()

    if len(data) < 3:
        raise ValueError(
            "Not enough valid numeric data was found."
        )

    time_seconds = (
        data[TIME_COLUMN].to_numpy(dtype=float)
        * TIME_TO_SECONDS[TIME_UNIT]
    )

    voltage = data[
        VOLTAGE_COLUMN
    ].to_numpy(dtype=float)

    order = np.argsort(
        time_seconds
    )

    time_seconds = time_seconds[
        order
    ]

    voltage = voltage[
        order
    ]

    keep = np.concatenate(
        (
            [True],
            np.diff(time_seconds) > 0,
        )
    )

    time_seconds = time_seconds[
        keep
    ]

    voltage = voltage[
        keep
    ]

    if len(time_seconds) < 3:
        raise ValueError(
            "Fewer than three unique time values remain."
        )

    return time_seconds, voltage


# ============================================================
# ORIGINAL DETECTION
# ============================================================

def calculate_jump_threshold(voltage):
    differences = np.diff(
        voltage
    )

    absolute = np.abs(
        differences
    )

    signal_range = (
        np.nanpercentile(
            voltage,
            99.5,
        )
        - np.nanpercentile(
            voltage,
            0.5,
        )
    )

    if signal_range <= 0:
        raise ValueError(
            "The voltage signal has no measurable range."
        )

    noise_limit = np.nanpercentile(
        absolute,
        80,
    )

    noise_values = absolute[
        absolute <= noise_limit
    ]

    if len(noise_values):
        noise_median = float(
            np.median(
                noise_values
            )
        )

        noise_mad = float(
            np.median(
                np.abs(
                    noise_values
                    - noise_median
                )
            )
        )

    else:
        noise_median = 0.0
        noise_mad = 0.0

    noise_sigma = (
        1.4826
        * noise_mad
    )

    noise_threshold = (
        noise_median
        + NOISE_MULTIPLIER
        * max(
            noise_sigma,
            np.finfo(float).eps,
        )
    )

    range_threshold = (
        MIN_JUMP_FRACTION
        * signal_range
    )

    return float(
        max(
            noise_threshold,
            range_threshold,
        )
    )


def group_adjacent_indices(
    indices,
    maximum_gap=1,
):
    if len(indices) == 0:
        return []

    split_points = (
        np.where(
            np.diff(indices)
            > maximum_gap
        )[0]
        + 1
    )

    return [
        group
        for group in np.split(
            indices,
            split_points,
        )
        if len(group)
    ]


def clean_edges(edges):
    edges = sorted(
        edges,
        key=lambda edge: (
            edge[
                "full_interval_start_index"
            ],
            edge.get(
                "interpolated",
                False,
            ),
        ),
    )

    by_index = {}

    for edge in edges:
        index = int(
            edge[
                "full_interval_start_index"
            ]
        )

        if index not in by_index:
            by_index[
                index
            ] = edge

        elif (
            by_index[
                index
            ].get(
                "interpolated",
                False,
            )
            and not edge.get(
                "interpolated",
                False,
            )
        ):
            by_index[
                index
            ] = edge

    return sorted(
        by_index.values(),
        key=lambda edge: edge[
            "full_interval_start_index"
        ],
    )


def detect_original_edges(
    time_seconds,
    voltage,
):
    differences = np.diff(
        voltage
    )

    jump_threshold = calculate_jump_threshold(
        voltage
    )

    candidates = np.where(
        np.abs(
            differences
        )
        >= jump_threshold
    )[0]

    groups = group_adjacent_indices(
        candidates
    )

    steep_threshold = (
        jump_threshold
        * ORIGINAL_STEEP_REGION_FRACTION
    )

    edges = []
    used_regions = set()

    for group in groups:
        strongest = int(
            group[
                np.argmax(
                    np.abs(
                        differences[
                            group
                        ]
                    )
                )
            ]
        )

        region_start = strongest

        while (
            region_start > 0
            and abs(
                differences[
                    region_start - 1
                ]
            )
            >= steep_threshold
        ):
            region_start -= 1

        region_end = strongest

        while (
            region_end
            < len(differences) - 1
            and abs(
                differences[
                    region_end + 1
                ]
            )
            >= steep_threshold
        ):
            region_end += 1

        key = (
            region_start,
            region_end,
        )

        if key in used_regions:
            continue

        used_regions.add(
            key
        )

        total_change = float(
            voltage[
                region_end + 1
            ]
            - voltage[
                region_start
            ]
        )

        if total_change == 0:
            continue

        if total_change > 0:
            direction = "up"
            start_index = (
                region_start
            )

        else:
            direction = "down"
            start_index = (
                region_end + 1
            )

        edges.append(
            {
                "edge_index": strongest,
                "edge_start_index": (
                    region_start
                ),
                "edge_end_index": (
                    region_end + 1
                ),
                "full_interval_start_index": (
                    start_index
                ),
                "direction": direction,
                "time_us": float(
                    time_seconds[
                        start_index
                    ]
                    * 1e6
                ),
                "interpolated": False,
                "recovery_type": "original",
                "recovery_score": np.nan,
            }
        )

    return (
        clean_edges(
            edges
        ),
        jump_threshold,
    )


# ============================================================
# RECOVERY SUPPORT
# ============================================================

def estimate_typical_spacing_from_original(
    time_seconds,
    original_edges,
):
    if len(original_edges) < 3:
        return None

    indices = np.array(
        [
            int(
                edge[
                    "full_interval_start_index"
                ]
            )
            for edge in original_edges
        ]
    )

    spacings = np.diff(
        time_seconds[
            indices
        ]
    )

    spacings = spacings[
        spacings > 0
    ]

    if len(spacings) == 0:
        return None

    limit = np.percentile(
        spacings,
        70,
    )

    normal = spacings[
        spacings <= limit
    ]

    if len(normal) == 0:
        normal = spacings

    typical = float(
        np.median(
            normal
        )
    )

    return (
        typical
        if typical > 0
        else None
    )


def expand_recovery_region(
    differences,
    seed_index,
    jump_threshold,
):
    threshold = (
        jump_threshold
        * RECOVERY_STEEP_REGION_FRACTION
    )

    start = int(
        seed_index
    )

    end = int(
        seed_index
    )

    while (
        start > 0
        and abs(
            differences[
                start - 1
            ]
        )
        >= threshold
    ):
        start -= 1

    while (
        end
        < len(differences) - 1
        and abs(
            differences[
                end + 1
            ]
        )
        >= threshold
    ):
        end += 1

    return (
        start,
        end,
    )


def make_recovered_edge(
    time_seconds,
    voltage,
    region_start,
    region_end,
    recovery_type,
    recovery_score,
):
    total_change = float(
        voltage[
            region_end + 1
        ]
        - voltage[
            region_start
        ]
    )

    if total_change == 0:
        return None

    if total_change > 0:
        direction = "up"
        start_index = (
            region_start
        )

    else:
        direction = "down"
        start_index = (
            region_end + 1
        )

    return {
        "edge_index": (
            region_start
        ),
        "edge_start_index": (
            region_start
        ),
        "edge_end_index": (
            region_end + 1
        ),
        "full_interval_start_index": (
            start_index
        ),
        "direction": direction,
        "time_us": float(
            time_seconds[
                start_index
            ]
            * 1e6
        ),
        "interpolated": True,
        "recovery_type": (
            recovery_type
        ),
        "recovery_score": float(
            recovery_score
        ),
    }


def find_waveform_supported_recovery(
    time_seconds,
    voltage,
    expected_time,
    minimum_index,
    maximum_index,
    typical_spacing,
    jump_threshold,
    recovery_type,
):
    if maximum_index <= minimum_index:
        return None

    half_width = (
        typical_spacing
        * RECOVERY_SEARCH_FRACTION
    )

    search_start = int(
        np.searchsorted(
            time_seconds,
            expected_time
            - half_width,
            side="left",
        )
    )

    search_end = int(
        np.searchsorted(
            time_seconds,
            expected_time
            + half_width,
            side="right",
        )
    )

    search_start = max(
        search_start,
        minimum_index,
    )

    search_end = min(
        search_end,
        maximum_index + 1,
    )

    if search_end <= search_start:
        return None

    differences = np.diff(
        voltage
    )

    seed_threshold = (
        jump_threshold
        * RECOVERY_EDGE_THRESHOLD_FRACTION
    )

    seeds = np.where(
        np.abs(
            differences
        )
        >= seed_threshold
    )[0]

    seeds = seeds[
        (
            seeds
            >= max(
                0,
                search_start - 1,
            )
        )
        & (
            seeds
            <= min(
                len(differences) - 1,
                search_end,
            )
        )
    ]

    if len(seeds) == 0:
        return None

    safe_threshold = max(
        jump_threshold,
        np.finfo(float).eps,
    )

    best = None
    used = set()

    for seed in seeds:
        (
            region_start,
            region_end,
        ) = expand_recovery_region(
            differences,
            seed,
            jump_threshold,
        )
        key = (
            region_start,
            region_end,
        )

        if key in used:
            continue

        used.add(
            key
        )

        if (
            region_start
            < minimum_index - 1
            or region_end + 1
            > maximum_index + 1
        ):
            continue

        total_change = float(
            voltage[
                region_end + 1
            ]
            - voltage[
                region_start
            ]
        )

        if total_change == 0:
            continue

        start_index = (
            region_start
            if total_change > 0
            else region_end + 1
        )

        flat_start = (
            region_end + 1
        )

        flat_end = min(
            len(voltage),
            flat_start + 6,
        )

        flat_voltage = voltage[
            flat_start:
            flat_end
        ]

        if len(flat_voltage) < 2:
            continue

        flat_change = float(
            np.mean(
                np.abs(
                    np.diff(
                        flat_voltage
                    )
                )
            )
        )

        flat_std = float(
            np.std(
                flat_voltage
            )
        )

        edge_score = (
            abs(
                total_change
            )
            / safe_threshold
        )

        flatness_score = 1.0 / (
            1.0
            + flat_change
            / safe_threshold
        )

        stability_score = 1.0 / (
            1.0
            + flat_std
            / safe_threshold
        )

        timing_error = abs(
            float(
                time_seconds[
                    start_index
                ]
            )
            - expected_time
        )

        timing_score = 1.0 / (
            1.0
            + 4.0
            * timing_error
            / max(
                typical_spacing,
                np.finfo(float).eps,
            )
        )

        score = (
            edge_score
            * flatness_score
            * stability_score
            * timing_score
        )

        if (
            best is None
            or score > best["score"]
        ):
            best = {
                "score": float(
                    score
                ),
                "region_start": (
                    region_start
                ),
                "region_end": (
                    region_end
                ),
            }

    if (
        best is None
        or best["score"]
        < MIN_RECOVERY_SCORE
    ):
        return None

    return make_recovered_edge(
        time_seconds,
        voltage,
        best[
            "region_start"
        ],
        best[
            "region_end"
        ],
        recovery_type,
        best[
            "score"
        ],
    )


def recover_internal_missing_starts(
    time_seconds,
    voltage,
    original_edges,
    jump_threshold,
):
    if not ENABLE_MISSING_INTERVAL_RECOVERY:
        return list(
            original_edges
        )

    typical = (
        estimate_typical_spacing_from_original(
            time_seconds,
            original_edges,
        )
    )

    if typical is None:
        return list(
            original_edges
        )

    final_edges = list(
        original_edges
    )

    for position in range(
        len(original_edges) - 1
    ):
        current = original_edges[
            position
        ]

        following = original_edges[
            position + 1
        ]

        current_index = int(
            current[
                "full_interval_start_index"
            ]
        )

        following_index = int(
            following[
                "full_interval_start_index"
            ]
        )

        current_time = float(
            time_seconds[
                current_index
            ]
        )

        following_time = float(
            time_seconds[
                following_index
            ]
        )

        gap = (
            following_time
            - current_time
        )

        if (
            gap
            < typical
            * MISSING_INTERVAL_GAP_FACTOR
        ):
            continue

        estimated_count = int(
            np.round(
                gap / typical
            )
        )

        missing_count = min(
            estimated_count - 1,
            MAX_INSERTED_STARTS_PER_GAP,
        )

        if missing_count < 1:
            continue

        local_spacing = (
            gap
            / estimated_count
        )

        previous_index = (
            current_index
        )

        for missing_number in range(
            1,
            missing_count + 1,
        ):
            expected_time = (
                current_time
                + missing_number
                * local_spacing
            )

            remaining = (
                missing_count
                - missing_number
            )

            maximum_index = (
                following_index
                - remaining
                - 1
            )

            candidate = (
                find_waveform_supported_recovery(
                    time_seconds,
                    voltage,
                    expected_time,
                    previous_index + 1,
                    maximum_index,
                    typical,
                    jump_threshold,
                    "internal_waveform_recovery",
                )
            )

            if candidate is None:
                continue

            candidate_index = int(
                candidate[
                    "full_interval_start_index"
                ]
            )

            if not (
                current_index
                < candidate_index
                < following_index
            ):
                continue

            final_edges.append(
                candidate
            )

            previous_index = (
                candidate_index
            )

    return clean_edges(
        final_edges
    )


def calculate_boundary_flat_mask(
    voltage,
    jump_threshold,
):
    changes = np.abs(
        np.diff(
            voltage
        )
    )

    flat_threshold = (
        jump_threshold
        * BOUNDARY_FLAT_THRESHOLD_FRACTION
    )

    flat_changes = (
        changes
        < flat_threshold
    )

    mask = np.ones(
        len(voltage),
        dtype=bool,
    )

    mask[:-1] &= (
        flat_changes
    )

    mask[1:] &= (
        flat_changes
    )

    return mask


def local_flat_fraction(
    flat_mask,
    center_index,
):
    half_window = max(
        1,
        BOUNDARY_FLAT_WINDOW_SAMPLES
        // 2,
    )

    start = max(
        0,
        center_index
        - half_window,
    )

    end = min(
        len(flat_mask),
        center_index
        + half_window
        + 1,
    )

    if end <= start:
        return 1.0

    return float(
        np.mean(
            flat_mask[
                start:
                end
            ]
        )
    )


def recover_boundary_missing_starts(
    time_seconds,
    voltage,
    original_edges,
    current_edges,
    jump_threshold,
):
    if not ENABLE_MISSING_INTERVAL_RECOVERY:
        return current_edges

    typical = (
        estimate_typical_spacing_from_original(
            time_seconds,
            original_edges,
        )
    )

    if typical is None:
        return current_edges

    flat_mask = calculate_boundary_flat_mask(
        voltage,
        jump_threshold,
    )

    final_edges = list(
        current_edges
    )

    # Search backward.
    first_index = int(
        original_edges[0][
            "full_interval_start_index"
        ]
    )

    first_time = float(
        time_seconds[
            first_index
        ]
    )

    previous_index = (
        first_index
    )

    for count in range(
        1,
        MAX_BOUNDARY_RECOVERY_INTERVALS
        + 1,
    ):
        expected_time = (
            first_time
            - count
            * typical
        )

        if expected_time <= time_seconds[0]:
            break

        expected_index = int(
            np.searchsorted(
                time_seconds,
                expected_time,
            )
        )

        expected_index = int(
            np.clip(
                expected_index,
                1,
                previous_index - 1,
            )
        )

        if (
            local_flat_fraction(
                flat_mask,
                expected_index,
            )
            >= BOUNDARY_FLAT_FRACTION
        ):
            break

        candidate = (
            find_waveform_supported_recovery(
                time_seconds,
                voltage,
                expected_time,
                1,
                previous_index - 1,
                typical,
                jump_threshold,
                "boundary_waveform_recovery",
            )
        )

        if candidate is None:
            break

        candidate_index = int(
            candidate[
                "full_interval_start_index"
            ]
        )

        if candidate_index >= previous_index:
            break

        final_edges.append(
            candidate
        )

        previous_index = (
            candidate_index
        )

    # Search forward.
    last_index = int(
        original_edges[-1][
            "full_interval_start_index"
        ]
    )

    last_time = float(
        time_seconds[
            last_index
        ]
    )

    previous_index = (
        last_index
    )

    for count in range(
        1,
        MAX_BOUNDARY_RECOVERY_INTERVALS
        + 1,
    ):
        expected_time = (
            last_time
            + count
            * typical
        )

        if expected_time >= time_seconds[-1]:
            break

        expected_index = int(
            np.searchsorted(
                time_seconds,
                expected_time,
            )
        )

        expected_index = int(
            np.clip(
                expected_index,
                previous_index + 1,
                len(voltage) - 2,
            )
        )

        if (
            local_flat_fraction(
                flat_mask,
                expected_index,
            )
            >= BOUNDARY_FLAT_FRACTION
        ):
            break

        candidate = (
            find_waveform_supported_recovery(
                time_seconds,
                voltage,
                expected_time,
                previous_index + 1,
                len(voltage) - 2,
                typical,
                jump_threshold,
                "boundary_waveform_recovery",
            )
        )

        if candidate is None:
            break

        candidate_index = int(
            candidate[
                "full_interval_start_index"
            ]
        )

        if candidate_index <= previous_index:
            break

        final_edges.append(
            candidate
        )

        previous_index = (
            candidate_index
        )

    return clean_edges(
        final_edges
    )


# ============================================================
# INTERVAL AVERAGING
# ============================================================

def find_horizontal_region(
    voltage,
    interval_start_index,
    interval_end_index,
    jump_threshold,
    direction,
):
    """
    Rising intervals retain the previous behavior.

    Falling intervals use every point from the detected bottom/start
    through the end of the flat plateau, including both endpoints.
    """

    start = int(
        interval_start_index
    )

    end = int(
        interval_end_index
    )

    if end < start:
        return None

    interval_voltage = voltage[
        start:
        end + 1
    ]

    if len(interval_voltage) == 0:
        return None

    if len(interval_voltage) == 1:
        return {
            "flat_start_index": (
                start
            ),
            "flat_end_index": (
                end
            ),
            "average_voltage_V": float(
                interval_voltage[0]
            ),
        }

    local_differences = np.abs(
        np.diff(
            interval_voltage
        )
    )

    horizontal_threshold = (
        jump_threshold
        * HORIZONTAL_THRESHOLD_FRACTION
    )

    if direction == "up":
        # Preserve the rising-side method that was already working.
        candidates = np.where(
            local_differences
            < horizontal_threshold
        )[0]

        if len(candidates) == 0:
            flat_start = start

        else:
            flat_start = (
                start
                + int(
                    candidates[0]
                )
                + 1
            )

        flat_end = end

        if flat_end < flat_start:
            flat_start = start

    elif direction == "down":
        # Start exactly at the detected bottom point.
        flat_start = start

        # Stop at the final plateau point before the next steep section.
        steep_positions = np.where(
            local_differences
            >= horizontal_threshold
        )[0]

        if len(steep_positions) == 0:
            flat_end = end

        else:
            flat_end = (
                start
                + int(
                    steep_positions[0]
                )
            )

        if flat_end < flat_start:
            flat_end = flat_start

    else:
        raise ValueError(
            f"Unknown interval direction: "
            f"{direction}"
        )

    flat_voltage = voltage[
        flat_start:
        flat_end + 1
    ]

    if len(flat_voltage) == 0:
        return None

    return {
        "flat_start_index": int(
            flat_start
        ),
        "flat_end_index": int(
            flat_end
        ),
        "average_voltage_V": float(
            np.mean(
                flat_voltage
            )
        ),
    }


def detect_intervals(
    time_seconds,
    voltage,
    edges,
    jump_threshold,
):
    edges = clean_edges(
        edges
    )

    rows = []

    for position in range(
        len(edges) - 1
    ):
        current = edges[
            position
        ]

        following = edges[
            position + 1
        ]

        start_index = int(
            current[
                "full_interval_start_index"
            ]
        )

        next_start_index = int(
            following[
                "full_interval_start_index"
            ]
        )

        if next_start_index <= start_index:
            continue

        width_us = (
            time_seconds[
                next_start_index
            ]
            - time_seconds[
                start_index
            ]
        ) * 1e6

        if not (
            MIN_INTERVAL_WIDTH_US
            <= width_us
            <= MAX_INTERVAL_WIDTH_US
        ):
            continue

        end_index = (
            next_start_index - 1
        )
        horizontal = find_horizontal_region(
            voltage,
            start_index,
            end_index,
            jump_threshold,
            current[
                "direction"
            ],
        )

        if horizontal is None:
            continue

        rows.append(
            {
                "interval_number": (
                    len(rows) + 1
                ),
                "direction": current[
                    "direction"
                ],
                "is_tip_interval": (
                    current[
                        "direction"
                    ]
                    != following[
                        "direction"
                    ]
                ),
                "start_was_recovered": bool(
                    current.get(
                        "interpolated",
                        False,
                    )
                ),
                "next_start_was_recovered": bool(
                    following.get(
                        "interpolated",
                        False,
                    )
                ),
                "recovery_type": current.get(
                    "recovery_type",
                    "original",
                ),
                "recovery_score": current.get(
                    "recovery_score",
                    np.nan,
                ),
                "start_index": (
                    start_index
                ),
                "end_index": (
                    end_index
                ),
                "next_start_index": (
                    next_start_index
                ),
                "start_time_us": float(
                    time_seconds[
                        start_index
                    ]
                    * 1e6
                ),
                "next_start_time_us": float(
                    time_seconds[
                        next_start_index
                    ]
                    * 1e6
                ),
                "width_us": float(
                    width_us
                ),
                "flat_start_index": (
                    horizontal[
                        "flat_start_index"
                    ]
                ),
                "flat_end_index": (
                    horizontal[
                        "flat_end_index"
                    ]
                ),
                "average_voltage_V": (
                    horizontal[
                        "average_voltage_V"
                    ]
                ),
            }
        )

    intervals = pd.DataFrame(
        rows
    )

    if intervals.empty:
        return intervals

    intervals[
        "signed_jump_mV"
    ] = np.nan

    intervals[
        "jump_mV"
    ] = np.nan

    for position in range(
        len(intervals) - 1
    ):
        current_average = float(
            intervals.loc[
                position,
                "average_voltage_V",
            ]
        )

        next_average = float(
            intervals.loc[
                position + 1,
                "average_voltage_V",
            ]
        )

        signed_jump = (
            next_average
            - current_average
        ) * 1000

        intervals.loc[
            position,
            "signed_jump_mV",
        ] = signed_jump

        intervals.loc[
            position,
            "jump_mV",
        ] = abs(
            signed_jump
        )

    return intervals


# ============================================================
# TIPS AND SUMMARY
# ============================================================

def detect_triangle_tips(
    time_seconds,
    voltage,
    edges,
):
    edges = clean_edges(
        edges
    )

    tips = []

    last_tip_position = (
        -MIN_EDGES_BETWEEN_TIPS
    )

    for position in range(
        len(edges) - 1
    ):
        current = edges[
            position
        ]

        following = edges[
            position + 1
        ]

        if (
            current[
                "direction"
            ]
            == following[
                "direction"
            ]
        ):
            continue

        if (
            position
            - last_tip_position
            < MIN_EDGES_BETWEEN_TIPS
        ):
            continue

        region_start = int(
            current[
                "full_interval_start_index"
            ]
        )

        region_end = int(
            following[
                "full_interval_start_index"
            ]
        )

        if region_end <= region_start:
            continue

        region_voltage = voltage[
            region_start:
            region_end + 1
        ]

        if (
            current[
                "direction"
            ]
            == "up"
            and following[
                "direction"
            ]
            == "down"
        ):
            tip_type = "top"

            local_position = int(
                np.argmax(
                    region_voltage
                )
            )

        else:
            tip_type = "bottom"

            local_position = int(
                np.argmin(
                    region_voltage
                )
            )

        tip_index = (
            region_start
            + local_position
        )

        tips.append(
            {
                "tip_number": (
                    len(tips) + 1
                ),
                "tip_type": (
                    tip_type
                ),
                "index": (
                    tip_index
                ),
                "time_us": float(
                    time_seconds[
                        tip_index
                    ]
                    * 1e6
                ),
                "voltage_V": float(
                    voltage[
                        tip_index
                    ]
                ),
            }
        )

        last_tip_position = (
            position
        )

    return pd.DataFrame(
        tips
    )


def calculate_summary(
    intervals,
    tips,
    original_count,
    final_count,
):
    if intervals.empty:
        raise RuntimeError(
            "No valid intervals were detected."
        )

    valid_jumps = intervals[
        "jump_mV"
    ].dropna()

    if len(intervals) > 1:
        width_std = float(
            intervals[
                "width_us"
            ].std(
                ddof=1
            )
        )

    else:
        width_std = np.nan

    if len(valid_jumps):
        jump_mean = float(
            valid_jumps.mean()
        )

    else:
        jump_mean = np.nan

    if len(valid_jumps) > 1:
        jump_std = float(
            valid_jumps.std(
                ddof=1
            )
        )

    else:
        jump_std = np.nan

    if tips.empty:
        top_count = 0
        bottom_count = 0

    else:
        top_count = int(
            (
                tips[
                    "tip_type"
                ]
                == "top"
            ).sum()
        )

        bottom_count = int(
            (
                tips[
                    "tip_type"
                ]
                == "bottom"
            ).sum()
        )

    return {
        "interval_count": (
            len(intervals)
        ),
        "original_start_count": (
            original_count
        ),
        "recovered_start_count": (
            final_count
            - original_count
        ),
        "internal_recovery_count": int(
            (
                intervals[
                    "recovery_type"
                ]
                == "internal_waveform_recovery"
            ).sum()
        ),
        "boundary_recovery_count": int(
            (
                intervals[
                    "recovery_type"
                ]
                == "boundary_waveform_recovery"
            ).sum()
        ),
        "average_width_us": float(
            intervals[
                "width_us"
            ].mean()
        ),
        "width_std_us": (
            width_std
        ),
        "average_jump_mV": (
            jump_mean
        ),
        "jump_std_mV": (
            jump_std
        ),
        "tip_count": (
            len(tips)
        ),
        "top_tip_count": (
            top_count
        ),
        "bottom_tip_count": (
            bottom_count
        ),
    }


def print_summary(
    summary,
    jump_threshold,
):
    print(
        "\n"
        + "=" * 70
    )

    print(
        "TRIANGLE INTERVAL ANALYSIS"
    )

    print(
        "=" * 70
    )

    print(
        f"Excel file: "
        f"{EXCEL_FILEPATH}"
    )

    print(
        f"Worksheet: "
        f"{SHEET_NAME}"
    )

    print(
        f"Time column: "
        f"{TIME_COLUMN}"
    )

    print(
        f"Voltage column: "
        f"{VOLTAGE_COLUMN}"
    )

    print(
        "-" * 70
    )

    print(
        f"Original detected starts: "
        f"{summary['original_start_count']}"
    )

    print(
        f"Recovered starts added: "
        f"{summary['recovered_start_count']}"
    )

    print(
        f"Internal recovered starts: "
        f"{summary['internal_recovery_count']}"
    )

    print(
        f"Boundary recovered starts: "
        f"{summary['boundary_recovery_count']}"
    )

    print(
        f"Final interval count: "
        f"{summary['interval_count']}"
    )

    print(
        f"Average interval width: "
        f"{summary['average_width_us']:.3f} µs"
    )

    print(
        f"Interval-width standard deviation: "
        f"{summary['width_std_us']:.3f} µs"
    )

    print(
        f"Average interval jump: "
        f"{summary['average_jump_mV']:.3f} mV"
    )

    print(
        f"Interval-jump standard deviation: "
        f"{summary['jump_std_mV']:.3f} mV"
    )

    print(
        "-" * 70
    )

    print(
        f"Detected triangle tips: "
        f"{summary['tip_count']}"
    )

    print(
        f"Top tips: "
        f"{summary['top_tip_count']}"
    )

    print(
        f"Bottom tips: "
        f"{summary['bottom_tip_count']}"
    )

    print(
        f"Main edge threshold: "
        f"{jump_threshold * 1000:.6f} mV"
    )

    print(
        "=" * 70
    )


# ============================================================
# PLOT
# ============================================================

def plot_results(
    time_seconds,
    voltage,
    intervals,
    tips,
):
    time_us = (
        time_seconds
        * 1e6
    )

    figure, axis = plt.subplots(
        figsize=(15, 8)
    )

    axis.plot(
        time_us,
        voltage,
        linewidth=1.0,
        label="Voltage signal",
    )

    if not intervals.empty:
        original_rows = intervals[
            ~intervals[
                "start_was_recovered"
            ]
        ]

        recovered_rows = intervals[
            intervals[
                "start_was_recovered"
            ]
        ]

        if not original_rows.empty:
            indices = original_rows[
                "start_index"
            ].astype(
                int
            ).to_numpy()

            axis.scatter(
                time_us[
                    indices
                ],
                voltage[
                    indices
                ],
                marker="o",
                s=28,
                label="Original detected start",
                zorder=6,
            )

        if not recovered_rows.empty:
            indices = recovered_rows[
                "start_index"
            ].astype(
                int
            ).to_numpy()

            axis.scatter(
                time_us[
                    indices
                ],
                voltage[
                    indices
                ],
                marker="D",
                s=52,
                label="Recovered missing start",
                zorder=8,
            )

        flat_label_added = False
        recovered_line_label_added = False

        for _, interval in intervals.iterrows():
            start = int(
                interval[
                    "start_index"
                ]
            )

            next_start = int(
                interval[
                    "next_start_index"
                ]
            )

            flat_start = int(
                interval[
                    "flat_start_index"
                ]
            )

            flat_end = int(
                interval[
                    "flat_end_index"
                ]
            )

            average = float(
                interval[
                    "average_voltage_V"
                ]
            )

            recovered = bool(
                interval[
                    "start_was_recovered"
                ]
            )

            line_label = None

            if (
                recovered
                and not recovered_line_label_added
            ):
                line_label = (
                    "Interval beginning at recovered start"
                )

                recovered_line_label_added = True

            axis.hlines(
                y=average,
                xmin=time_us[
                    start
                ],
                xmax=time_us[
                    next_start
                ],
                linewidth=2.2,
                alpha=0.75,
                linestyles=(
                    "dotted"
                    if recovered
                    else "solid"
                ),
                label=line_label,
            )

            flat_label = None

            if not flat_label_added:
                flat_label = (
                    "Points used for interval average"
                )

                flat_label_added = True

            axis.plot(
                time_us[
                    flat_start:
                    flat_end + 1
                ],
                voltage[
                    flat_start:
                    flat_end + 1
                ],
                linewidth=3.0,
                alpha=0.80,
                label=flat_label,
            )

            if SHOW_INTERVAL_LABELS:
                center = (
                    time_us[
                        start
                    ]
                    + time_us[
                        next_start
                    ]
                ) / 2

                jump_text = ""

                if not pd.isna(
                    interval[
                        "jump_mV"
                    ]
                ):
                    jump_text = (
                        f"\n"
                        f"{interval['jump_mV']:.2f} mV"
                    )

                axis.annotate(
                    (
                        f"{interval['width_us']:.1f} µs"
                        f"{jump_text}"
                    ),
                    xy=(
                        center,
                        average,
                    ),
                    xytext=(
                        0,
                        8,
                    ),
                    textcoords=(
                        "offset points"
                    ),
                    ha="center",
                    fontsize=7,
                )

    if not tips.empty:
        top_tips = tips[
            tips[
                "tip_type"
            ]
            == "top"
        ]

        bottom_tips = tips[
            tips[
                "tip_type"
            ]
            == "bottom"
        ]

        if not top_tips.empty:
            indices = top_tips[
                "index"
            ].astype(
                int
            ).to_numpy()

            axis.scatter(
                time_us[
                    indices
                ],
                voltage[
                    indices
                ],
                marker="*",
                s=170,
                label="Top triangle tip",
                zorder=9,
            )

        if not bottom_tips.empty:
            indices = bottom_tips[
                "index"
            ].astype(
                int
            ).to_numpy()

            axis.scatter(
                time_us[
                    indices
                ],
                voltage[
                    indices
                ],
                marker="X",
                s=100,
                label="Bottom triangle tip",
                zorder=9,
            )

    axis.set_title(
        f"Original detections with missing-interval recovery — "
        f"{SHEET_NAME}"
    )

    axis.set_xlabel(
        "Time (µs)"
    )

    axis.set_ylabel(
        "Voltage (V)"
    )

    axis.grid(
        True,
        alpha=0.25,
    )

    handles, labels = (
        axis.get_legend_handles_labels()
    )

    unique_legend = {}

    for handle, label in zip(
        handles,
        labels,
    ):
        if (
            label
            and label not in unique_legend
        ):
            unique_legend[
                label
            ] = handle

    axis.legend(
        unique_legend.values(),
        unique_legend.keys(),
        loc="best",
    )

    figure.tight_layout()

    plt.show()


# ============================================================
# MAIN
# ============================================================

def main():
    time_seconds, voltage = (
        load_excel_data()
    )

    original_edges, jump_threshold = (
        detect_original_edges(
            time_seconds,
            voltage,
        )
    )

    if len(original_edges) < 2:
        raise RuntimeError(
            "Fewer than two original interval starts were detected. "
            "Try decreasing NOISE_MULTIPLIER or MIN_JUMP_FRACTION."
        )

    final_edges = recover_internal_missing_starts(
        time_seconds,
        voltage,
        original_edges,
        jump_threshold,
    )

    final_edges = recover_boundary_missing_starts(
        time_seconds,
        voltage,
        original_edges,
        final_edges,
        jump_threshold,
    )

    intervals = detect_intervals(
        time_seconds,
        voltage,
        final_edges,
        jump_threshold,
    )

    tips = detect_triangle_tips(
        time_seconds,
        voltage,
        final_edges,
    )

    summary = calculate_summary(
        intervals,
        tips,
        len(original_edges),
        len(final_edges),
    )

    print_summary(
        summary,
        jump_threshold,
    )

    plot_results(
        time_seconds,
        voltage,
        intervals,
        tips,
    )


if __name__ == "__main__":
    main()