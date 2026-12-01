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
    difference_folder: Path = Path(__file__).resolve().parent / "differences"

    # SEP configuration
    detection_sigma: float = 3.5
    minimum_detection_area: int = 5

    background_mesh: int = 64
    background_filter: int = 3

    deblend_thresholds: int = 16
    deblend_contrast: float = 0.005

    # Source filtering
    minimum_source_snr: float = 5.0
    maximum_axis_ratio: float = 2.5

    # Image comparison
    matching_radius: float = 4.0
    minimum_matches: int = 10

    minimum_brightening: float = 2.0
    minimum_candidate_snr: float = 7.0

    # Performance
    registration_scale: float = 0.25
    maximum_sources: int = 15000

    image_extensions: tuple = (
        ".fits", ".fit", ".fts",
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff"
    )

settings = Settings()



def load_image(path):
    from pathlib import Path

    import numpy as np
    from astropy.io import fits
    from PIL import Image, ImageOps

    path = Path(path)
    suffix = path.suffix.lower()

    if suffix in (".fits", ".fit", ".fts"):
        with fits.open(path, memmap=False) as hdul:
            image = None
            header = fits.Header()

            for hdu in hdul:
                if hdu.data is not None:
                    image = np.asarray(hdu.data, dtype=np.float32)
                    header = hdu.header.copy()
                    break

            if image is None:
                raise ValueError(f"No image data found in {path.name}")

    elif suffix in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"):
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("L")
            image = np.asarray(img, dtype=np.float32)

        header = fits.Header()
        header["FILENAME"] = path.name
        header["FILETYPE"] = suffix.lstrip(".").upper()

    else:
        raise ValueError(f"Unsupported image format: {suffix}")

    if image.ndim == 3:
        image = np.mean(image, axis=0)

    if image.ndim != 2:
        raise ValueError(
            f"Expected a 2D image, got shape {image.shape}"
        )

    if not np.all(np.isfinite(image)):
        image = np.nan_to_num(
            image,
            nan=0.0,
            posinf=0.0,
            neginf=0.0
        )

    return image, header

def get_observation_time(path: Path, header: dict):

    date_obs = header.get("DATE-OBS")

    if date_obs:

        try:
            return Time(str(date_obs)).to_datetime().isoformat()
        except Exception:
            pass

    return datetime.fromtimestamp(
        path.stat().st_mtime
    ).isoformat()


# ==========================================
# 3. IMAGE QUALITY
# ==========================================

def analyze_quality(image: np.ndarray):

    return {

        "width": int(image.shape[1]),
        "height": int(image.shape[0]),

        "mean": round(float(np.mean(image)), 3),

        "median": round(float(np.median(image)), 3),

        "noise": round(float(np.std(image)), 3),

        "dynamic_range": round(
            float(np.ptp(image)), 3
        ),

        "valid": bool(
            image.size > 100
            and np.std(image) > 0
        )
    }



def detect_sources(image: np.ndarray):

    print("  Preparing SEP...", flush=True)

    start = time.perf_counter()

    # Reduce resolution before SEP processing.
    # 5472 x 3648 becomes approximately 1368 x 912.
    scale = 0.25

    work = cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    work = np.ascontiguousarray(
        work,
        dtype=np.float32
    )

    print(
        f"  SEP working resolution: {work.shape[1]} x {work.shape[0]}",
        flush=True
    )

    print("  Estimating background...", flush=True)

    background_start = time.perf_counter()

    background = sep.Background(
        work,
        bw=settings.background_mesh,
        bh=settings.background_mesh,
        fw=settings.background_filter,
        fh=settings.background_filter
    )

    corrected = np.ascontiguousarray(
        work - background.back(),
        dtype=np.float32
    )

    rms = np.ascontiguousarray(
        background.rms(),
        dtype=np.float32
    )

    print(
        f"  Background completed in "
        f"{time.perf_counter() - background_start:.2f}s",
        flush=True
    )

    print("  Extracting sources...", flush=True)

    extraction_start = time.perf_counter()

    sources = sep.extract(
        corrected,
        thresh=settings.detection_sigma,
        err=rms,
        minarea=settings.minimum_detection_area,
        deblend_nthresh=8,
        deblend_cont=settings.deblend_contrast,
        clean=True
    )

    print(
        f"  SEP extraction completed in "
        f"{time.perf_counter() - extraction_start:.2f}s",
        flush=True
    )

    records = []

    for source in sources:

        x_small = float(source["x"])
        y_small = float(source["y"])

        flux = float(source["flux"])

        if flux <= 0:
            continue

        a = float(source["a"])
        b = float(source["b"])

        if b <= 0:
            continue

        axis_ratio = a / b

        xi = int(round(x_small))
        yi = int(round(y_small))

        x1 = max(0, xi - 2)
        x2 = min(work.shape[1], xi + 3)

        y1 = max(0, yi - 2)
        y2 = min(work.shape[0], yi + 3)

        local_rms = rms[y1:y2, x1:x2]

        noise = float(
            np.sqrt(np.sum(local_rms ** 2))
        )

        snr = flux / noise if noise > 0 else 0.0

        if snr < settings.minimum_source_snr:
            continue

        records.append({

            "x": round(x_small / scale, 2),
            "y": round(y_small / scale, 2),

            "flux": round(flux, 3),
            "snr": round(snr, 2),

            "fwhm": round(
                2.355 * np.sqrt(a * b) / scale,
                2
            ),

            "axis_ratio": round(axis_ratio, 2),

            "point_like": bool(
                axis_ratio <= settings.maximum_axis_ratio
            ),

            "flag": int(source["flag"])
        })

    records.sort(
        key=lambda item: item["snr"],
        reverse=True
    )

    records = records[:settings.maximum_sources]

    summary = {

        "detected_sources": len(records),

        "point_sources": sum(
            item["point_like"] for item in records
        ),

        "background": round(
            float(background.globalback), 3
        ),

        "background_noise": round(
            float(background.globalrms), 3
        ),

        "maximum_snr": round(
            max(
                (item["snr"] for item in records),
                default=0
            ), 2
        ),

        "detection_scale": scale
    }

    print(
        f"  Total source detection time: "
        f"{time.perf_counter() - start:.2f}s",
        flush=True
    )

    return summary, records


# ==========================================
# 5. IMAGE REGISTRATION
# ==========================================

def prepare_registration_image(image: np.ndarray):

    small = cv2.resize(
        image,
        None,
        fx=settings.registration_scale,
        fy=settings.registration_scale,
        interpolation=cv2.INTER_AREA
    )

    low, high = np.percentile(
        small,
        [1, 99]
    )

    if high <= low:
        return np.zeros(
            small.shape,
            dtype=np.float32
        )

    normalized = np.clip(
        (small - low) / (high - low),
        0,
        1
    )

    return normalized.astype(np.float32)



def register_images(previous: np.ndarray, current: np.ndarray):

    print("  Preparing registration images...", flush=True)

    try:
        previous_small = prepare_registration_image(previous)
        current_small = prepare_registration_image(current)

        # Phase correlation requires matching dimensions.
        if previous_small.shape != current_small.shape:
            print(
                f"  Registration skipped: dimensions differ "
                f"{previous_small.shape} vs {current_small.shape}",
                flush=True
            )
            return None

        previous_small = np.ascontiguousarray(
            previous_small,
            dtype=np.float32
        )

        current_small = np.ascontiguousarray(
            current_small,
            dtype=np.float32
        )

        # Reject invalid images.
        if not np.all(np.isfinite(previous_small)):
            return None

        if not np.all(np.isfinite(current_small)):
            return None

        if np.std(previous_small) < 1e-8:
            return None

        if np.std(current_small) < 1e-8:
            return None

        print("  Running phase correlation...", flush=True)

        shift, response = cv2.phaseCorrelate(
            current_small,
            previous_small
        )

        if not np.isfinite(response) or response < 0.05:
            print("  Registration response too weak.", flush=True)
            return None

        if not np.all(np.isfinite(shift)):
            return None

        scale = settings.registration_scale

        dx = shift[0] / scale
        dy = shift[1] / scale

        transform = np.array([
            [1.0, 0.0, dx],
            [0.0, 1.0, dy]
        ], dtype=np.float32)

        print(
            f"  Registration successful "
            f"(response={response:.4f})",
            flush=True
        )

        return transform

    except cv2.error as error:

        print(
            f"  OpenCV registration error: {error}",
            flush=True
        )

        return None

    except Exception as error:

        print(
            f"  Registration error: {error}",
            flush=True
        )

        return None


# ==========================================
# 6. SOURCE COMPARISON
# ==========================================

def compare_sources(
    previous_sources: list,
    current_sources: list,
    transform: np.ndarray
):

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

    transformed = current_positions @ transform.T

    tree = cKDTree(previous_positions)

    distances, indices = tree.query(
        transformed,
        distance_upper_bound=settings.matching_radius
    )

    matches = []

    used_previous = set()

    for i, (distance, index) in enumerate(
        zip(distances, indices)
    ):

        if (
            np.isfinite(distance)
            and index < len(previous_sources)
            and index not in used_previous
        ):

            matches.append((i, int(index)))

            used_previous.add(int(index))

    if len(matches) < settings.minimum_matches:
        return None

    # Correct global brightness changes between frames.
    flux_ratios = []

    for current_index, previous_index in matches:

        current_flux = current_sources[current_index]["flux"]
        previous_flux = previous_sources[previous_index]["flux"]

        if previous_flux > 0 and current_flux > 0:

            flux_ratios.append(
                current_flux / previous_flux
            )

    global_ratio = (
        float(np.median(flux_ratios))
        if flux_ratios else 1.0
    )

    if global_ratio <= 0:
        global_ratio = 1.0

    brightened = []

    matched_current = set()

    for current_index, previous_index in matches:

        current = current_sources[current_index]
        previous = previous_sources[previous_index]

        matched_current.add(current_index)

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

            brightened.append({

                "x": current["x"],
                "y": current["y"],

                "previous_flux": previous["flux"],
                "current_flux": current["flux"],

                "previous_snr": previous["snr"],
                "current_snr": current["snr"],

                "relative_brightening": round(
                    relative_change, 3
                )
            })

    new_sources = [

        source

        for i, source in enumerate(current_sources)

        if (
            i not in matched_current
            and source["snr"] >= settings.minimum_candidate_snr
            and source["point_like"]
        )
    ]

    return {

        "matched_sources": len(matches),

        "global_flux_ratio": round(
            global_ratio, 4
        ),

        "brightened_sources": brightened,

        "new_sources": new_sources
    }


# ==========================================
# 7. CANDIDATE CLASSIFICATION
# ==========================================

def classify_candidates(comparison: dict):

    candidates = []

    if not comparison:
        return candidates

    for source in comparison["brightened_sources"]:

        score = 0
        reasons = []

        if source["relative_brightening"] >= 2.0:
            score += 3
            reasons.append("Significant brightening")

        if source["relative_brightening"] >= 4.0:
            score += 2
            reasons.append("Very strong brightening")

        if source["current_snr"] >= 10:
            score += 2
            reasons.append("Strong signal")

        if source["current_snr"] >= 20:
            score += 1
            reasons.append("Very high signal")

        candidates.append({

            "type": "brightened_star",

            "source": source,

            "score": score,

            "classification": (
                "high_priority"
                if score >= 6
                else "possible_transient"
            ),

            "reasons": reasons
        })

    for source in comparison["new_sources"]:

        score = 2

        if source["snr"] >= 15:
            score += 2

        candidates.append({

            "type": "new_source",

            "source": source,

            "score": score,

            "classification": "possible_transient",

            "reasons": [
                "Previously unmatched point source"
            ]
        })

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return candidates

def create_difference_image(
    previous: np.ndarray,
    current: np.ndarray,
    transform: np.ndarray,
    filename: str
):

    height, width = previous.shape

    aligned = cv2.warpAffine(
        current,
        transform,
        (width, height),
        flags=cv2.INTER_LINEAR
    )

    difference = aligned - previous

    difference = np.maximum(
        difference,
        0
    )

    display = np.log1p(difference)

    maximum = float(np.max(display))

    if maximum <= 0:
        return None

    display = (
        display / maximum * 255
    ).astype(np.uint8)

    path = (
        settings.difference_folder
        / f"{Path(filename).stem}_difference.png"
    )

    if not cv2.imwrite(str(path), display):
        return None

    return path.name




def get_image_files():

    if not settings.input_folder.is_dir():

        raise FileNotFoundError(
            f"[images] Directory not found: {settings.input_folder}"
        )

    print("\n[images] Searching for astronomical images...", flush=True)

    files = []

    for image_path in settings.input_folder.rglob("*"):

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in settings.image_extensions:
            continue

        files.append(image_path)

    if not files:

        print("[images] No supported images found.", flush=True)

        print(
            "[images] Expected folder:",
            settings.input_folder,
            flush=True
        )

        print(
            "[images] Supported extensions:",
            ", ".join(settings.image_extensions),
            flush=True
        )

        return []

    files.sort(
        key=lambda path: path.stat().st_mtime
    )

    print(
        f"[images] Found {len(files)} images.",
        flush=True
    )

    for image_path in files[:5]:

        print(
            f"  -> {image_path.relative_to(settings.input_folder)}",
            flush=True
        )

    if len(files) > 5:

        print(
            f"  -> ... and {len(files) - 5} more",
            flush=True
        )

    return files



# ==========================================
# 10. JSON OUTPUT
# ==========================================

def save_results(results: list):

    successful = sum(
        item["processing_status"] == "successful"
        for item in results
    )

    failed = len(results) - successful

    output = {

        "analysis_date": datetime.now().isoformat(),

        "analysis_type": "astronomical_transient_screening",

        "total_images": len(results),

        "successfully_analysed": successful,

        "failed_images": failed,

        "confirmed_novae": 0,

        "candidates_found": sum(
            len(
                item.get("transient_analysis", {}).get(
                    "candidates", []
                )
            )
            for item in results
            if item.get("transient_analysis")
        ),

        "images": results
    }

    temporary = settings.output_file.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            allow_nan=False
        )

    temporary.replace(settings.output_file)


# ==========================================
# 11. PROCESS SINGLE IMAGE
# ==========================================

def process_image(path: Path):

    print(f"\nProcessing: {path.name}", flush=True)

    start = time.perf_counter()

    image, header = load_image(path)

    print(
        f"  Resolution: {image.shape[1]} x {image.shape[0]}",
        flush=True
    )

    quality = analyze_quality(image)

    if not quality["valid"]:
        raise ValueError("Invalid image")

    summary, sources = detect_sources(image)

    result = {

        "filename": path.name,

        "timestamp": get_observation_time(
            path,
            header
        ),

        "processing_status": "successful",

        "image_quality": quality,

        "observation_metadata": {

            "exposure_time": header.get("EXPTIME"),

            "filter": header.get("FILTER"),

            "telescope": header.get("TELESCOP"),

            "object": header.get("OBJECT")
        },

        "source_analysis": summary,

        "transient_analysis": None
    }

    print(
        f"  Sources: {summary['detected_sources']}",
        flush=True
    )

    print(
        f"  Processing time: {time.perf_counter() - start:.2f}s",
        flush=True
    )

    return result, image, sources


# ==========================================
# 12. MAIN PROCESSING LOOP
# ==========================================

def process_images():

    settings.difference_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    image_files = get_image_files()

    results = []

    previous_frame = None
    previous_sources = None

    print("\n================================")
    print("ASTRONOMICAL TRANSIENT ANALYSIS")
    print("================================")

    print(
        f"Images found: {len(image_files)}",
        flush=True
    )

    for number, path in enumerate(
        image_files,
        start=1
    ):

        print(
            f"\n[{number}/{len(image_files)}]",
            flush=True
        )

        try:

            result, current_frame, current_sources = process_image(path)

            # Compare with previous successful frame.

            if previous_frame is not None:

                print(
                    "  Registering images...",
                    flush=True
                )

                transform = register_images(
                    previous_frame,
                    current_frame
                )

                if transform is not None:

                    print(
                        "  Comparing astronomical sources...",
                        flush=True
                    )

                    comparison = compare_sources(
                        previous_sources,
                        current_sources,
                        transform
                    )

                    if comparison is not None:

                        candidates = classify_candidates(
                            comparison
                        )

                        difference_file = create_difference_image(
                            previous_frame,
                            current_frame,
                            transform,
                            path.name
                        )

                        result["transient_analysis"] = {

                            "comparable": True,

                            "matched_sources": comparison[
                                "matched_sources"
                            ],

                            "global_flux_ratio": comparison[
                                "global_flux_ratio"
                            ],

                            "brightened_source_count": len(
                                comparison["brightened_sources"]
                            ),

                            "new_source_count": len(
                                comparison["new_sources"]
                            ),

                            "candidates": candidates,

                            "difference_image": difference_file
                        }

                        print(
                            "  Brightened:",
                            len(comparison["brightened_sources"]),
                            flush=True
                        )

                        print(
                            "  New sources:",
                            len(comparison["new_sources"]),
                            flush=True
                        )

                        print(
                            "  Candidates:",
                            len(candidates),
                            flush=True
                        )

                        for candidate in candidates:

                            print(
                                f"  [{candidate['classification']}] "
                                f"{candidate['type']} "
                                f"Score: {candidate['score']}",
                                flush=True
                            )

                    else:

                        result["transient_analysis"] = {
                            "comparable": False,
                            "reason": "Insufficient matching sources"
                        }

                else:

                    result["transient_analysis"] = {
                        "comparable": False,
                        "reason": "Image registration failed"
                    }

            # Keep only the previous frame in memory.

            previous_frame = current_frame
            previous_sources = current_sources

            results.append(result)

        except Exception as error:

            print(
                f"\nERROR: {path.name}",
                flush=True
            )

            traceback.print_exc()

            results.append({

                "filename": path.name,

                "timestamp": datetime.now().isoformat(),

                "processing_status": "failed",

                "error": str(error)
            })

        # Save progress after every image.

        save_results(results)

        print(
            f"  Progress saved: {number}/{len(image_files)}",
            flush=True
        )

    return results


# ==========================================
# 13. PROGRAM ENTRY
# ==========================================

def main():

    print("\nStarting astronomical analysis...")

    start = time.perf_counter()

    try:

        results = process_images()

        print("Finished\n")

        print("Images:", len(results))

        print(
            "Successful:",
            sum(
                item["processing_status"] == "successful"
                for item in results
            )
        )

        print(
            "Failed:",
            sum(
                item["processing_status"] == "failed"
                for item in results
            )
        )

        candidates = [

            candidate

            for item in results

            if item.get("transient_analysis")

            for candidate in item["transient_analysis"].get(
                "candidates", []
            )
        ]

        print(
            "Potential transient candidates:",
            len(candidates)
        )

        print(
            "Total runtime:",
            round(time.perf_counter() - start, 2),
            "seconds"
        )

        print(
            "JSON:",
            settings.output_file
        )

        print(
            "Differences:",
            settings.difference_folder
        )

    except Exception:

        print("\nFATAL ERROR:")

        traceback.print_exc()


if __name__ == "__main__":

    main()