
import json
import math
import shutil
import time
import traceback
import os

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

@dataclass(frozen=True)
class Settings:

    base_folder: Path = Path(__file__).resolve().parent

    input_json: Path = Path(__file__).resolve().parent / "output.json"

    image_folder: Path = Path(__file__).resolve().parent / "images"

    results_folder: Path = Path(__file__).resolve().parent / "results"

    ranking_file: Path = Path(__file__).resolve().parent / "results" / "ranking.json"

    # Maximum number of images to copy.
    top_images: int = 20

    # Minimum signal-to-noise ratio.
    minimum_snr: float = 7.0

    # Minimum brightness increase.
    minimum_brightening: float = 1.5

    # Prefer point-like objects.
    prefer_point_sources: bool = True

    # Include images without transient candidates.
    include_source_only_images: bool = False

    # Source-only score multiplier.
    source_only_score_multiplier: float = 0.15

    # Terminal colors.
    use_colors: bool = True

    # Delete previous copied images.
    overwrite_results: bool = True


settings = Settings()


# ============================================================
# LOGGING
# ============================================================

PURPLE = "\033[38;5;141m"
RESET = "\033[0m"


def enable_terminal_colors():

    if settings.use_colors:

        try:
            os.system("")
        except Exception:
            pass


def log(message):

    timestamp = datetime.now().strftime("%H:%M")

    if settings.use_colors:

        print(
            f"[{PURPLE}{timestamp}{RESET}] {message}",
            flush=True
        )

    else:

        print(
            f"[{timestamp}] {message}",
            flush=True
        )


# ============================================================
# SAFE VALUE CONVERSION
# ============================================================

def safe_float(value, default=0.0):

    try:

        result = float(value)

        if math.isfinite(result):
            return result

    except (TypeError, ValueError, OverflowError):
        pass

    return default


def safe_bool(value):

    if isinstance(value, bool):
        return value

    if isinstance(value, str):

        return value.lower() in (
            "true", "yes", "1"
        )

    return bool(value)


def clamp(value, minimum, maximum):

    return max(
        minimum,
        min(maximum, value)
    )


# ============================================================
# JSON LOADING
# ============================================================

def load_json():

    if not settings.input_json.is_file():

        raise FileNotFoundError(
            f"JSON file not found: {settings.input_json}"
        )

    log("Loading detection database...")

    with settings.input_json.open(
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):

        raise ValueError(
            "Invalid JSON structure."
        )

    images = data.get("images")

    if not isinstance(images, list):

        raise ValueError(
            "JSON does not contain a valid images list."
        )

    log(f"Loaded {len(images)} image records.")

    return data, images


# ============================================================
# SOURCE COLLECTION
# ============================================================

def collect_source_records(value):

    found = []

    def walk(item):

        if isinstance(item, dict):

            has_coordinates = (
                "x" in item and "y" in item
            )

            has_measurements = (
                "snr" in item
                or "flux" in item
                or "brightening" in item
            )

            if has_coordinates and has_measurements:
                found.append(item)

            for child in item.values():

                if isinstance(child, (dict, list)):
                    walk(child)

        elif isinstance(item, list):

            for child in item:
                walk(child)

    walk(value)

    return found


# ============================================================
# SOURCE CATALOGUE CHECK
# ============================================================

def check_catalogues(images):

    total_sources = 0
    images_with_catalogues = 0

    for image in images:

        if not isinstance(image, dict):
            continue

        sources = collect_source_records(image)

        if sources:

            images_with_catalogues += 1
            total_sources += len(sources)

    log(
        f"Images containing individual source records: "
        f"{images_with_catalogues}/{len(images)}"
    )

    log(
        f"Individual source records available: {total_sources}"
    )

    if total_sources == 0:

        log(
            "WARNING: No complete source catalogues found. "
            "Only saved transient candidates can be ranked."
        )

    return total_sources

# ============================================================
# CANDIDATE SCORING
# ============================================================

def score_candidate(candidate):

    snr = safe_float(
        candidate.get("snr")
    )

    flux = safe_float(
        candidate.get("flux")
    )

    brightening = safe_float(
        candidate.get("brightening")
    )

    point_like = safe_bool(
        candidate.get("point_like", False)
    )

    candidate_type = str(
        candidate.get("type", "unknown")
    )

    if snr < settings.minimum_snr:
        return None

    if (
        candidate_type == "brightened_star"
        and brightening < settings.minimum_brightening
    ):
        return None

    # Signal-to-noise score.
    snr_score = clamp(
        snr / 10.0,
        0.0,
        5.0
    )

    # Brightness-change score.
    brightness_score = 0.0

    if brightening > 0:

        brightness_score = clamp(
            math.log2(max(brightening, 1.0)) * 2.0,
            0.0,
            10.0
        )

    # Point-source preference.
    shape_score = 0.0

    if settings.prefer_point_sources and point_like:
        shape_score = 3.0

    # Candidate type bonus.
    type_score = {

        "brightened_star": 4.0,

        "new_source": 3.0

    }.get(candidate_type, 0.0)

    total = (
        snr_score
        + brightness_score
        + shape_score
        + type_score
    )

    return {

        "score": round(total, 3),

        "snr": round(snr, 2),

        "flux": round(flux, 2),

        "brightening": round(brightening, 3),

        "point_like": point_like,

        "type": candidate_type
    }


# ============================================================
# IMAGE EVALUATION
# ============================================================

def evaluate_image(image_record):

    filename = image_record.get(
        "filename",
        "unknown"
    )

    candidates = image_record.get(
        "candidates",
        []
    )

    if not isinstance(candidates, list):
        candidates = []

    evaluated_candidates = []

    # Evaluate saved transient candidates.
    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        scored = score_candidate(candidate)

        if scored is None:
            continue

        scored["x"] = candidate.get("x")
        scored["y"] = candidate.get("y")

        evaluated_candidates.append(scored)

    # Find any additional saved source catalogues.
    all_sources = collect_source_records(image_record)

    source_only = False

    # Optionally evaluate ordinary sources.
    if not evaluated_candidates:

        if settings.include_source_only_images:

            source_only = True

            for source in all_sources:

                scored = score_candidate(source)

                if scored is None:
                    continue

                scored["x"] = source.get("x")
                scored["y"] = source.get("y")

                scored["score"] *= (
                    settings.source_only_score_multiplier
                )

                scored["score"] = round(
                    scored["score"], 3
                )

                evaluated_candidates.append(scored)

    if not evaluated_candidates:

        return {

            "filename": filename,

            "score": 0.0,

            "candidate_count": 0,

            "source_count": len(all_sources),

            "best_candidate": None,

            "all_candidates": [],

            "source_only": False,

            "selected": False
        }

    evaluated_candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    best = evaluated_candidates[0]

    count_bonus = min(
        len(evaluated_candidates) * 0.1,
        2.0
    )

    final_score = best["score"] + count_bonus

    if source_only:

        final_score *= (
            settings.source_only_score_multiplier
        )

    return {

        "filename": filename,

        "score": round(final_score, 3),

        "candidate_count": len(evaluated_candidates),

        "source_count": len(all_sources),

        "best_candidate": best,

        "all_candidates": evaluated_candidates,

        "source_only": source_only,

        "selected": False
    }


# ============================================================
# EVALUATE EVERY IMAGE
# ============================================================

def evaluate_all_images(images):

    log("Beginning complete source evaluation...")

    results = []

    total = len(images)

    for index, image_record in enumerate(
        images,
        start=1
    ):

        if not isinstance(image_record, dict):
            continue

        filename = image_record.get(
            "filename",
            "unknown"
        )

        log(
            f"Evaluating image {index}/{total}: {filename}"
        )

        try:

            evaluation = evaluate_image(image_record)

            evaluation["timestamp"] = image_record.get(
                "timestamp"
            )

            evaluation["status"] = image_record.get(
                "status",
                "unknown"
            )

            results.append(evaluation)

        except Exception as error:

            log(
                f"ERROR evaluating {filename}: {error}"
            )

            results.append({

                "filename": filename,

                "score": 0.0,

                "candidate_count": 0,

                "source_count": 0,

                "best_candidate": None,

                "all_candidates": [],

                "selected": False,

                "error": str(error)
            })

    log(
        f"Evaluation completed: {len(results)} images."
    )

    return results


# ============================================================
# FINAL RANKING
# ============================================================

def rank_images(evaluations):

    log("Sorting all evaluated images...")

    ranked = sorted(
        evaluations,
        key=lambda item: item["score"],
        reverse=True
    )

    eligible = [

        item for item in ranked

        if item["score"] > 0

    ]

    selected = eligible[:settings.top_images]

    for item in selected:
        item["selected"] = True

    log(
        f"Found {len(eligible)} images with promising signals."
    )

    log(
        f"Selected top {len(selected)} images."
    )

    return ranked, selected


# ============================================================
# FIND ORIGINAL IMAGE
# ============================================================

def find_original_image(filename, image_record=None):

    if isinstance(image_record, dict):

        for key in (
            "path",
            "image_path",
            "filepath"
        ):

            value = image_record.get(key)

            if value:

                candidate = Path(value)

                if candidate.is_file():
                    return candidate

    direct = settings.image_folder / filename

    if direct.is_file():
        return direct

    if not settings.image_folder.is_dir():
        return None

    matches = list(
        settings.image_folder.rglob(filename)
    )

    if matches:
        return matches[0]

    return None


# ============================================================
# COPY SELECTED IMAGES
# ============================================================

def copy_selected_images(selected, original_records):

    settings.results_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    log("Preparing results folder...")

    if settings.overwrite_results:

        for path in settings.results_folder.iterdir():

            if path.is_file() and path.suffix.lower() in (
                ".fits", ".fit", ".fts",
                ".jpg", ".jpeg", ".png",
                ".bmp", ".tif", ".tiff"
            ):

                path.unlink()

    records_by_filename = {}

    for record in original_records:

        if isinstance(record, dict):

            filename = record.get("filename")

            if filename:
                records_by_filename[filename] = record

    copied = []

    log("Copying highest-ranked images...")

    for index, item in enumerate(
        selected,
        start=1
    ):

        filename = item["filename"]

        log(
            f"Copying {index}/{len(selected)}: {filename}"
        )

        original_record = records_by_filename.get(
            filename
        )

        source = find_original_image(
            filename,
            original_record
        )

        if source is None:

            log(
                f"WARNING: Original image not found: {filename}"
            )

            item["copy_status"] = "missing_original"

            continue

        destination_name = (
            f"{index:03d}_{source.name}"
        )

        destination = (
            settings.results_folder / destination_name
        )

        try:

            shutil.copy2(
                source,
                destination
            )

            item["copy_status"] = "copied"

            item["copied_as"] = destination_name

            copied.append(destination)

            log(
                f"Copied successfully: {destination_name}"
            )

        except OSError as error:

            item["copy_status"] = "copy_failed"

            item["copy_error"] = str(error)

            log(
                f"ERROR copying {filename}: {error}"
            )

    return copied


# ============================================================
# SAVE RANKING
# ============================================================

def save_ranking(ranked, selected, copied):

    output = {

        "analysis_date": datetime.now().isoformat(),

        "analysis_type": "astronomical_candidate_ranking",

        "input_file": str(settings.input_json),

        "total_images_evaluated": len(ranked),

        "total_images_selected": len(selected),

        "total_images_copied": len(copied),

        "settings": {

            "top_images": settings.top_images,

            "minimum_snr": settings.minimum_snr,

            "minimum_brightening": settings.minimum_brightening,

            "prefer_point_sources": settings.prefer_point_sources,

            "include_source_only_images": (
                settings.include_source_only_images
            )
        },

        "selected_images": selected,

        "complete_ranking": ranked
    }

    settings.results_folder.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary = settings.ranking_file.with_suffix(".tmp")

    with temporary.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=2,
            allow_nan=False
        )

    temporary.replace(settings.ranking_file)

    log("Ranking database saved.")


# ============================================================
# SUMMARY
# ============================================================

def print_summary(ranked, selected, copied, start):

    print()

    log("==============================")
    log("       ANALYSIS FINISHED")
    log("==============================")

    log(f"Images evaluated: {len(ranked)}")

    log(f"Images selected: {len(selected)}")

    log(f"Images copied: {len(copied)}")

    log(
        f"Runtime: {time.perf_counter() - start:.2f}s"
    )

    log(
        f"Results folder: {settings.results_folder}"
    )

    log(
        f"Ranking file: {settings.ranking_file}"
    )

    print()

    log("TOP RESULTS:")

    for index, item in enumerate(
        selected,
        start=1
    ):

        best = item.get("best_candidate") or {}

        log(
            f"#{index} {item['filename']} | "
            f"Score: {item['score']} | "
            f"SNR: {best.get('snr', 0)} | "
            f"Brightening: {best.get('brightening', 0)}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    start = time.perf_counter()

    enable_terminal_colors()

    print()

    log("Starting astronomical result analysis...")

    # Load JSON.
    data, images = load_json()

    # Check whether individual catalogues exist.
    check_catalogues(images)

    # Evaluate every image before ranking.
    evaluations = evaluate_all_images(images)

    # Rank after complete evaluation.
    ranked, selected = rank_images(evaluations)

    # Copy selected originals.
    copied = copy_selected_images(
        selected,
        images
    )

    # Save ranking.
    save_ranking(
        ranked,
        selected,
        copied
    )

    # Display summary.
    print_summary(
        ranked,
        selected,
        copied,
        start
    )


# ============================================================
# VS CODE ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        log("Program stopped by user.")

    except Exception as error:

        log(f"FATAL ERROR: {error}")

        traceback.print_exc()

    finally:

        print()

        try:
            input("Press ENTER to close...")
        except EOFError:
            pass
