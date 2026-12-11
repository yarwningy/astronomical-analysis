
import json
import time
import traceback

import cv2
import numpy as np
import sep

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from astropy.io import fits
from astropy.time import Time
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class Settings:

    input_folder: Path = Path(__file__).resolve().parent / "images"
    output_file: Path = Path(__file__).resolve().parent / "output.json"

    # Source detection
    detection_sigma: float = 3.5
    minimum_detection_area: int = 5
    minimum_source_snr: float = 5.0
    maximum_axis_ratio: float = 2.5
    maximum_sources: int = 15000

    # Full-resolution tiled processing
    tile_size: int = 1024
    tile_overlap: int = 64

    # Background estimation
    background_mesh: int = 64
    background_filter: int = 3

    # Image comparison
    matching_radius: float = 4.0
    minimum_matches: int = 10
    minimum_brightening: float = 2.0
    minimum_candidate_snr: float = 7.0

    # Registration
    registration_scale: float = 0.25
    minimum_registration_response: float = 0.05

    # Candidate verification
    confirmation_frames: int = 2

    image_extensions: tuple = (
        ".fits", ".fit", ".fts",
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff"
    )


settings = Settings()


def load_image(path: Path):

    if path.suffix.lower() in (".fits", ".fit", ".fts"):

        with fits.open(path, memmap=False) as hdul:

            for hdu in hdul:

                if hdu.data is not None:

                    image = np.asarray(hdu.data, dtype=np.float32)
                    header = hdu.header.copy()
                    break

            else:
                raise ValueError("No image data found")

    else:

        from PIL import Image, ImageOps

        with Image.open(path) as img:

            image = np.asarray(
                ImageOps.exif_transpose(img).convert("L"),
                dtype=np.float32
            )

        header = fits.Header()

    if image.ndim == 3:

        # Convert RGB images to grayscale.
        if image.shape[-1] in (3, 4):
            image = cv2.cvtColor(
                image[..., :3],
                cv2.COLOR_RGB2GRAY
            )

        else:
            image = np.mean(image, axis=0)

    if image.ndim != 2:
        raise ValueError(f"Invalid image dimensions: {image.shape}")

    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    return np.ascontiguousarray(image), header


def get_observation_time(path: Path, header):

    date_obs = header.get("DATE-OBS")

    if date_obs:

        try:
            return Time(str(date_obs)).to_datetime().isoformat()

        except (ValueError, TypeError):
            pass

    return datetime.fromtimestamp(
        path.stat().st_mtime
    ).isoformat()


def detect_sources(image: np.ndarray):

    start = time.perf_counter()

    height, width = image.shape

    tile_size = settings.tile_size
    overlap = settings.tile_overlap

    total_tiles = (
        (width + tile_size - 1) // tile_size
        *
        (height + tile_size - 1) // tile_size
    )

    records = []

    print(
        f"  Full-resolution processing: {width}x{height}",
        flush=True
    )

    print(
        f"  Processing {total_tiles} overlapping tiles...",
        flush=True
    )

    tile_number = 0

    for core_y in range(0, height, tile_size):

        for core_x in range(0, width, tile_size):

            tile_number += 1

            # Expand each tile to avoid missing border sources.
            x1 = max(0, core_x - overlap)
            y1 = max(0, core_y - overlap)

            x2 = min(width, core_x + tile_size + overlap)
            y2 = min(height, core_y + tile_size + overlap)

            tile = np.ascontiguousarray(
                image[y1:y2, x1:x2],
                dtype=np.float32
            )

            print(
                f"  Tile {tile_number}/{total_tiles} "
                f"({core_x}, {core_y})...",
                flush=True
            )

            # Estimate local background and noise.
            background = sep.Background(
                tile,
                bw=settings.background_mesh,
                bh=settings.background_mesh,
                fw=settings.background_filter,
                fh=settings.background_filter
            )

            corrected = np.ascontiguousarray(
                tile - background.back(),
                dtype=np.float32
            )

            rms = np.ascontiguousarray(
                background.rms(),
                dtype=np.float32
            )

            # Extract astronomical sources.
            sources = sep.extract(
                corrected,
                thresh=settings.detection_sigma,
                err=rms,
                minarea=settings.minimum_detection_area,
                deblend_nthresh=16,
                deblend_cont=0.005,
                clean=True
            )

            for source in sources:

                local_x = float(source["x"])
                local_y = float(source["y"])

                global_x = local_x + x1
                global_y = local_y + y1

                # Keep each source in exactly one tile.
                if not (
                    core_x <= global_x < min(core_x + tile_size, width)
                    and
                    core_y <= global_y < min(core_y + tile_size, height)
                ):
                    continue

                flux = float(source["flux"])

                a = float(source["a"])
                b = float(source["b"])

                npix = int(source["npix"])

                if flux <= 0 or a <= 0 or b <= 0 or npix <= 0:
                    continue

                # SEP extract does not provide fluxerr by default.
                # Estimate the measurement noise from the local RMS.
                xi = int(np.clip(round(local_x), 0, tile.shape[1] - 1))
                yi = int(np.clip(round(local_y), 0, tile.shape[0] - 1))

                local_noise = float(rms[yi, xi])

                flux_error = local_noise * np.sqrt(npix)

                if not np.isfinite(flux_error) or flux_error <= 0:
                    continue

                snr = flux / flux_error

                if snr < settings.minimum_source_snr:
                    continue

                axis_ratio = a / b

                records.append({

                    "x": round(global_x, 2),
                    "y": round(global_y, 2),

                    "flux": flux,
                    "snr": float(snr),

                    "point_like": (
                        axis_ratio <= settings.maximum_axis_ratio
                    ),

                    "flag": int(source["flag"])
                })

            print(
                f"    Found {len(records)} usable sources "
                f"({time.perf_counter() - start:.1f}s)",
                flush=True
            )

    # Keep the strongest sources.
    records.sort(
        key=lambda source: source["snr"],
        reverse=True
    )

    records = records[:settings.maximum_sources]

    summary = {

        "sources": len(records),

        "maximum_snr": round(
            max((s["snr"] for s in records), default=0), 2
        ),

        "processing_resolution": f"{width}x{height}",

        "tiles_processed": total_tiles
    }

    print(
        f"  Full image completed in "
        f"{time.perf_counter() - start:.2f}s",
        flush=True
    )

    print(
        f"  Total detected sources: {len(records)}",
        flush=True
    )

    return summary, records


def prepare_registration_image(image: np.ndarray):

    scale = settings.registration_scale

    small = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    low, high = np.percentile(small, [1, 99])

    if high <= low:
        return None

    normalized = np.clip(
        (small - low) / (high - low),
        0,
        1
    )

    # Reduce large-scale brightness variations.
    normalized = cv2.GaussianBlur(
        normalized.astype(np.float32),
        (0, 0),
        2
    )

    return np.ascontiguousarray(
        normalized,
        dtype=np.float32
    )


def register_images(previous: np.ndarray, current: np.ndarray):

    previous_small = prepare_registration_image(previous)
    current_small = prepare_registration_image(current)

    if previous_small is None or current_small is None:
        return None

    if previous_small.shape != current_small.shape:
        return None

    if np.std(previous_small) < 1e-8:
        return None

    if np.std(current_small) < 1e-8:
        return None

    try:

        shift, response = cv2.phaseCorrelate(
            previous_small,
            current_small
        )

        if (
            not np.isfinite(response)
            or response < settings.minimum_registration_response
        ):
            return None

        if not np.all(np.isfinite(shift)):
            return None

        scale = settings.registration_scale

        # Transform current coordinates into previous coordinates.
        return np.array([
            [1.0, 0.0, -shift[0] / scale],
            [0.0, 1.0, -shift[1] / scale]
        ], dtype=np.float32)

    except cv2.error:
        return None

def compare_sources(previous_sources, current_sources, transform):

    if not previous_sources or not current_sources:
        return None

    previous_positions = np.array([
        [s["x"], s["y"]]
        for s in previous_sources
    ], dtype=np.float32)

    current_positions = np.array([
        [s["x"], s["y"], 1.0]
        for s in current_sources
    ], dtype=np.float32)

    # Align current source coordinates with the previous image.
    transformed = current_positions @ transform.T

    tree = cKDTree(previous_positions)

    distances, indices = tree.query(
        transformed,
        distance_upper_bound=settings.matching_radius
    )

    # Ensure one-to-one source matching.
    possible_matches = sorted(
        (
            (float(distance), i, int(index))
            for i, (distance, index) in enumerate(zip(distances, indices))
            if np.isfinite(distance)
            and index < len(previous_sources)
        )
    )

    matches = []
    used_current = set()
    used_previous = set()

    for distance, current_index, previous_index in possible_matches:

        if (
            current_index in used_current
            or previous_index in used_previous
        ):
            continue

        matches.append((current_index, previous_index))

        used_current.add(current_index)
        used_previous.add(previous_index)

    if len(matches) < settings.minimum_matches:
        return None

    # Estimate global brightness changes using the median.
    flux_ratios = [

        current_sources[ci]["flux"]
        / previous_sources[pi]["flux"]

        for ci, pi in matches

        if previous_sources[pi]["flux"] > 0
    ]

    if not flux_ratios:
        return None

    global_ratio = float(np.median(flux_ratios))

    if not np.isfinite(global_ratio) or global_ratio <= 0:
        return None

    candidates = []

    # Find previously detected stars that suddenly brighten.
    for ci, pi in matches:

        current = current_sources[ci]
        previous = previous_sources[pi]

        relative_change = (
            current["flux"]
            / previous["flux"]
            / global_ratio
        )

        if (
            relative_change >= settings.minimum_brightening
            and current["snr"] >= settings.minimum_candidate_snr
            and current["point_like"]
        ):

            candidates.append({

                "type": "brightened_star",

                "x": round(current["x"], 1),
                "y": round(current["y"], 1),

                "snr": round(current["snr"], 1),

                "brightening": round(relative_change, 2)
            })

    # Find sources that were not detected in the previous image.
    for index, current in enumerate(current_sources):

        if index in used_current:
            continue

        if (
            current["snr"] >= settings.minimum_candidate_snr
            and current["point_like"]
        ):

            candidates.append({

                "type": "new_source",

                "x": round(current["x"], 1),
                "y": round(current["y"], 1),

                "snr": round(current["snr"], 1),

                "brightening": None
            })

    return {

        "matched_sources": len(matches),

        "global_flux_ratio": round(global_ratio, 3),

        "candidates": candidates
    }


def update_candidate_tracks(
    tracks,
    candidates,
    transform,
    frame_number
):

    # Move existing tracks into the current image coordinates.
    inverse = cv2.invertAffineTransform(transform)

    for track in tracks:

        position = np.array([
            track["x"],
            track["y"],
            1.0
        ])

        current_position = inverse @ position

        track["x"] = float(current_position[0])
        track["y"] = float(current_position[1])

    # Match new candidates against existing tracks.
    for candidate in candidates:

        position = np.array([
            candidate["x"],
            candidate["y"]
        ])

        existing = next(
            (
                track for track in tracks

                if np.linalg.norm(
                    position - np.array([
                        track["x"],
                        track["y"]
                    ])
                ) <= settings.matching_radius
            ),
            None
        )

        if existing is None:

            tracks.append({

                "x": candidate["x"],
                "y": candidate["y"],

                "type": candidate["type"],

                "snr": candidate["snr"],
                "brightening": candidate["brightening"],

                "hits": 1,

                "first_frame": frame_number,
                "last_frame": frame_number
            })

        else:

            # Count at most one detection per frame.
            if existing["last_frame"] != frame_number:

                existing["hits"] += 1
                existing["last_frame"] = frame_number

            existing["snr"] = max(
                existing["snr"],
                candidate["snr"]
            )

            if candidate["brightening"] is not None:

                existing["brightening"] = candidate["brightening"]

    # Remove candidates not detected in consecutive frames.
    tracks[:] = [
        track for track in tracks
        if frame_number - track["last_frame"] < 2
    ]

    confirmed = []

    for track in tracks:

        if track["hits"] >= settings.confirmation_frames:

            confirmed.append({

                "type": track["type"],

                "x": round(track["x"], 1),
                "y": round(track["y"], 1),

                "snr": round(track["snr"], 1),

                "brightening": track["brightening"],

                "detections": track["hits"],

                "status": "repeated_transient_candidate"
            })

    return confirmed


def get_image_files():

    if not settings.input_folder.is_dir():
        raise FileNotFoundError(settings.input_folder)

    files = [

        path for path in settings.input_folder.rglob("*")

        if path.is_file()
        and path.suffix.lower() in settings.image_extensions
    ]

    return sorted(
        files,
        key=lambda path: path.stat().st_mtime
    )


def save_results(results):

    successful = sum(
        result["status"] == "successful"
        for result in results
    )

    failed = len(results) - successful

    output = {

        "analysis_date": datetime.now().isoformat(),

        "analysis_type": "astronomical_transient_screening",

        "total_images": len(results),

        "successful": successful,

        "failed": failed,

        "candidate_count": sum(
            len(result.get("candidates", []))
            for result in results
        ),

        "images": results
    }

    temporary = settings.output_file.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=2,
            allow_nan=False
        )

    temporary.replace(settings.output_file)


def process_images():

    image_files = get_image_files()

    results = []

    previous_frame = None
    previous_sources = None

    tracks = []

    print(f"\nFound {len(image_files)} images.\n", flush=True)

    for number, path in enumerate(image_files, start=1):

        start = time.perf_counter()

        print(
            f"[{number}/{len(image_files)}] {path.name}",
            flush=True
        )

        try:

            print("  Loading image...", flush=True)

            image, header = load_image(path)

            if image.size < 100 or np.std(image) == 0:
                raise ValueError("Invalid image")

            print("  Detecting sources...", flush=True)

            summary, sources = detect_sources(image)

            result = {

                "filename": path.name,

                "timestamp": get_observation_time(path, header),

                "status": "successful",

                "resolution": summary["processing_resolution"],

                "sources": summary["sources"],

                "maximum_snr": summary["maximum_snr"],

                "candidates": []
            }

            # Compare against the previous successful frame.
            if previous_frame is not None:

                print("  Registering images...", flush=True)

                transform = register_images(
                    previous_frame,
                    image
                )

                if transform is not None:

                    print("  Comparing sources...", flush=True)

                    comparison = compare_sources(
                        previous_sources,
                        sources,
                        transform
                    )

                    if comparison is not None:

                        confirmed = update_candidate_tracks(
                            tracks,
                            comparison["candidates"],
                            transform,
                            number
                        )

                        result["matched_sources"] = (
                            comparison["matched_sources"]
                        )

                        result["candidates"] = confirmed

                        print(
                            f"  Matched: {comparison['matched_sources']} | "
                            f"New detections: {len(comparison['candidates'])} | "
                            f"Confirmed: {len(confirmed)}",
                            flush=True
                        )

                    else:

                        tracks.clear()

                        result["comparison"] = "insufficient_matches"

                else:

                    tracks.clear()

                    result["comparison"] = "registration_failed"

            previous_frame = image
            previous_sources = sources

        except Exception as error:

            print(
                f"  ERROR: {error}",
                flush=True
            )

            traceback.print_exc()

            result = {

                "filename": path.name,

                "timestamp": datetime.now().isoformat(),

                "status": "failed",

                "error": str(error),

                "candidates": []
            }

            previous_frame = None
            previous_sources = None

            tracks.clear()

        results.append(result)

        # Save after every image.
        save_results(results)

        print(
            f"  Sources: {result.get('sources', 0)} | "
            f"Time: {time.perf_counter() - start:.2f}s",
            flush=True
        )

    return results


def main():

    print("\nBegin\n", flush=True)

    start = time.perf_counter()

    try:

        results = process_images()

        successful = sum(
            result["status"] == "successful"
            for result in results
        )

        failed = len(results) - successful

        candidates = [
            candidate

            for result in results

            for candidate in result.get("candidates", [])
        ]

        print("\nFinished.")

        print(f"Images: {len(results)}")
        print(f"Successful: {successful}")
        print(f"Failed: {failed}")
        print(f"Transient candidates: {len(candidates)}")

        print(
            f"Runtime: {time.perf_counter() - start:.2f}s"
        )

        print(f"JSON: {settings.output_file}")

    except Exception:

        print("\nFATAL ERROR:")
        traceback.print_exc()


if __name__ == "__main__":
    main()
