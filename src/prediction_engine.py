
"""
PriceWise - Prediction Engine
Week 3: Streamlit Application Development

Handles model loading, metadata, input validation,
feature engineering and housing value prediction.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "price_model.joblib"

METADATA_PATH = MODEL_DIR / "model_metadata.json"

FEATURE_RANGES_PATH = MODEL_DIR / "feature_ranges.json"

REFERENCE_PATH = MODEL_DIR / "reference_predictions.csv"

TARGET_MULTIPLIER = 100_000

ORIGINAL_FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude"
]

FEATURE_LABELS = {
    "MedInc": "Median Income",
    "HouseAge": "Median House Age",
    "AveRooms": "Average Rooms",
    "AveBedrms": "Average Bedrooms",
    "Population": "Population",
    "AveOccup": "Average Occupancy",
    "Latitude": "Latitude",
    "Longitude": "Longitude",
    "BedroomRoomRatio": "Bedroom-to-Room Ratio"
}


# ============================================================
# 2. CUSTOM EXCEPTIONS
# ============================================================

class PriceWiseError(Exception):
    """Base exception for PriceWise."""
    pass


class ArtifactError(PriceWiseError):
    """Raised when a required model artifact cannot be loaded."""
    pass


class InputValidationError(PriceWiseError):
    """Raised when user inputs are invalid."""
    pass


class PredictionError(PriceWiseError):
    """Raised when the model cannot generate a prediction."""
    pass


# ============================================================
# 3. JSON ARTIFACT LOADING
# ============================================================

def load_json_file(file_path):

    file_path = Path(file_path)

    if not file_path.is_file():
        raise ArtifactError(
            f"Required file is missing: {file_path.name}"
        )

    try:
        with file_path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")

        return data

    except Exception as error:
        raise ArtifactError(
            f"Unable to read {file_path.name}: {error}"
        ) from error


def load_metadata(metadata_path=METADATA_PATH):

    return load_json_file(metadata_path)


def load_feature_ranges(ranges_path=FEATURE_RANGES_PATH):

    ranges = load_json_file(ranges_path)

    for feature in ORIGINAL_FEATURES:

        if feature not in ranges:
            raise ArtifactError(
                f"Training ranges missing for {feature}."
            )

        try:
            minimum = float(ranges[feature]["min"])
            maximum = float(ranges[feature]["max"])
            median = float(ranges[feature]["median"])

            if not all(
                math.isfinite(value)
                for value in [minimum, maximum, median]
            ):
                raise ValueError("Non-finite training range.")

            if not minimum <= median <= maximum:
                raise ValueError("Inconsistent training range.")

        except (KeyError, TypeError, ValueError) as error:
            raise ArtifactError(
                f"Invalid training ranges for {feature}."
            ) from error

    return ranges


# ============================================================
# 4. TRAINED MODEL LOADING
# ============================================================

def load_model(model_path=MODEL_PATH):

    model_path = Path(model_path)

    if not model_path.is_file():
        raise ArtifactError(
            "Trained model file is missing: "
            f"{model_path.name}. "
            "Restore the Week 2 model before continuing."
        )

    try:
        model = joblib.load(model_path)

    except Exception as error:
        raise ArtifactError(
            f"Unable to load the trained model: {error}"
        ) from error

    if not callable(getattr(model, "predict", None)):
        raise ArtifactError(
            "The loaded object is not a valid prediction model."
        )

    if not hasattr(model, "feature_names_in_"):
        raise ArtifactError(
            "The model does not contain training feature names."
        )

    return model


# ============================================================
# 5. ARTIFACT COMPATIBILITY
# ============================================================

def verify_model_compatibility(model, metadata):

    try:
        required_features = metadata["features"]["required_features"]

        uses_engineered = metadata["features"][
            "uses_engineered_features"
        ]

        multiplier = float(
            metadata["dataset"]["target_multiplier"]
        )

    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactError(
            "Model metadata is incomplete or invalid."
        ) from error

    actual_features = list(model.feature_names_in_)

    expected_features = ORIGINAL_FEATURES.copy()

    if uses_engineered:
        expected_features.append("BedroomRoomRatio")

    if actual_features != required_features:
        raise ArtifactError(
            "Model feature order does not match metadata."
        )

    if (
        len(actual_features) != len(expected_features)
        or set(actual_features) != set(expected_features)
    ):
        raise ArtifactError(
            "The model requires unsupported or missing features."
        )

    if multiplier != TARGET_MULTIPLIER:
        raise ArtifactError(
            "Unexpected target currency multiplier."
        )

    return True


def load_artifacts(
    model_path=MODEL_PATH,
    metadata_path=METADATA_PATH,
    ranges_path=FEATURE_RANGES_PATH
):

    model = load_model(model_path)

    metadata = load_metadata(metadata_path)

    feature_ranges = load_feature_ranges(ranges_path)

    verify_model_compatibility(model, metadata)

    return model, metadata, feature_ranges


# ============================================================
# 6. DEFAULT INPUT VALUES
# ============================================================

def get_default_inputs(feature_ranges):

    defaults = {}

    for feature in ORIGINAL_FEATURES:

        defaults[feature] = float(
            feature_ranges[feature]["median"]
        )

    return defaults


# ============================================================
# 7. INPUT VALIDATION
# ============================================================

def validate_inputs(
    user_inputs,
    feature_ranges=None,
    enforce_ranges=True
):

    errors = []

    clean_inputs = {}

    if not isinstance(user_inputs, dict):
        return {}, ["Inputs must be supplied as a dictionary."]

    for feature in ORIGINAL_FEATURES:

        label = FEATURE_LABELS[feature]

        if feature not in user_inputs:

            errors.append(f"{label} is required.")
            continue

        try:
            if isinstance(user_inputs[feature], bool):
                raise ValueError("Boolean input is not supported.")

            value = float(user_inputs[feature])

        except (TypeError, ValueError, OverflowError):

            errors.append(
                f"{label} must be a valid number."
            )
            continue

        if not math.isfinite(value):

            errors.append(
                f"{label} must be a finite number."
            )
            continue

        clean_inputs[feature] = value

        if feature_ranges is not None and enforce_ranges:

            minimum = float(
                feature_ranges[feature]["min"]
            )

            maximum = float(
                feature_ranges[feature]["max"]
            )

            if not minimum <= value <= maximum:

                errors.append(
                    f"{label} must be between "
                    f"{minimum:.6g} and {maximum:.6g}."
                )

    if clean_inputs.get("MedInc", 1) <= 0:
        errors.append("Median income must be positive.")

    if clean_inputs.get("HouseAge", 1) <= 0:
        errors.append("House age must be positive.")

    if clean_inputs.get("AveRooms", 1) <= 0:
        errors.append("Average rooms must be greater than zero.")

    if clean_inputs.get("AveBedrms", 0) < 0:
        errors.append("Average bedrooms cannot be negative.")

    if clean_inputs.get("Population", 1) <= 0:
        errors.append("Population must be positive.")

    if clean_inputs.get("AveOccup", 1) <= 0:
        errors.append("Average occupancy must be positive.")

    if (
        "AveRooms" in clean_inputs
        and "AveBedrms" in clean_inputs
    ):

        if clean_inputs["AveBedrms"] > clean_inputs["AveRooms"]:

            errors.append(
                "Average bedrooms cannot exceed average rooms."
            )

    if "Latitude" in clean_inputs:

        if not -90 <= clean_inputs["Latitude"] <= 90:

            errors.append(
                "Latitude must be between -90 and 90."
            )

    if "Longitude" in clean_inputs:

        if not -180 <= clean_inputs["Longitude"] <= 180:

            errors.append(
                "Longitude must be between -180 and 180."
            )

    return clean_inputs, errors


# ============================================================
# 8. FEATURE ENGINEERING AND DATAFRAME PREPARATION
# ============================================================

def prepare_prediction_input(
    user_inputs,
    metadata,
    feature_ranges=None,
    enforce_ranges=True
):

    clean_inputs, errors = validate_inputs(
        user_inputs,
        feature_ranges,
        enforce_ranges
    )

    if errors:
        raise InputValidationError(
            "\n".join(errors)
        )

    feature_config = metadata["features"]

    required_features = feature_config[
        "required_features"
    ]

    if feature_config["uses_engineered_features"]:

        clean_inputs["BedroomRoomRatio"] = (
            clean_inputs["AveBedrms"]
            / clean_inputs["AveRooms"]
        )

    input_df = pd.DataFrame(
        [clean_inputs],
        columns=required_features,
        dtype=float
    )

    if input_df.shape != (1, len(required_features)):

        raise InputValidationError(
            "Unexpected prediction input dimensions."
        )

    if not np.isfinite(input_df.to_numpy()).all():

        raise InputValidationError(
            "Prepared features contain invalid numerical values."
        )

    return input_df


# ============================================================
# 9. SINGLE HOUSING VALUE PREDICTION
# ============================================================

def predict_housing_value(
    user_inputs,
    model,
    metadata,
    feature_ranges=None,
    enforce_ranges=True
):

    input_df = prepare_prediction_input(
        user_inputs,
        metadata,
        feature_ranges,
        enforce_ranges
    )

    if list(input_df.columns) != list(model.feature_names_in_):

        raise PredictionError(
            "Prediction feature order does not match training."
        )

    try:

        raw_prediction = float(
            model.predict(input_df)[0]
        )

        multiplier = float(
            metadata["dataset"]["target_multiplier"]
        )

        prediction_usd = raw_prediction * multiplier

    except Exception as error:

        raise PredictionError(
            f"Prediction failed: {error}"
        ) from error

    if not math.isfinite(prediction_usd):

        raise PredictionError(
            "The model returned a non-finite prediction."
        )

    if prediction_usd <= 0:

        raise PredictionError(
            "The model returned a non-positive housing estimate."
        )

    return {
        "prediction_usd": prediction_usd,
        "raw_prediction": raw_prediction,
        "bedroom_room_ratio": (
            float(input_df["AveBedrms"].iloc[0])
            / float(input_df["AveRooms"].iloc[0])
        ),
        "input_dataframe": input_df
    }


# ============================================================
# 10. COMPARE TWO HOUSES
# ============================================================

def compare_houses(
    house_a_inputs,
    house_b_inputs,
    model,
    metadata,
    feature_ranges=None
):

    house_a = predict_housing_value(
        house_a_inputs,
        model,
        metadata,
        feature_ranges
    )

    house_b = predict_housing_value(
        house_b_inputs,
        model,
        metadata,
        feature_ranges
    )

    price_a = house_a["prediction_usd"]

    price_b = house_b["prediction_usd"]

    difference = price_b - price_a

    percentage_difference = (
        difference / price_a
    ) * 100

    return {
        "house_a": house_a,
        "house_b": house_b,
        "difference_usd": difference,
        "absolute_difference_usd": abs(difference),
        "percentage_difference": percentage_difference,
        "higher_estimate": (
            "House B" if difference > 0
            else "House A" if difference < 0
            else "Equal"
        )
    }


# ============================================================
# 11. TRAINING RANGE WARNINGS
# ============================================================

def get_input_warnings(user_inputs, feature_ranges):

    warnings = []

    for feature in ORIGINAL_FEATURES:

        if feature not in user_inputs:
            continue

        try:
            value = float(user_inputs[feature])
        except (TypeError, ValueError, OverflowError):
            continue

        if not math.isfinite(value):
            continue

        statistics = feature_ranges[feature]

        lower = statistics.get("p01")

        upper = statistics.get("p99")

        if lower is not None and upper is not None:

            if value < float(lower) or value > float(upper):

                warnings.append(
                    f"{FEATURE_LABELS[feature]} is outside "
                    "the central 98% of training observations. "
                    "The estimate may be less reliable."
                )

    return warnings


# ============================================================
# 12. CURRENCY FORMATTING
# ============================================================

def format_currency(value):

    return f"${float(value):,.2f}"


# ============================================================
# 13. STANDALONE SMOKE TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 65)
    print("PRICEWISE - PREDICTION ENGINE TEST")
    print("=" * 65)

    try:

        model, metadata, feature_ranges = load_artifacts()

        print("\nModel loaded successfully.")

        print("Model:", type(model).__name__)

        print(
            "Required features:",
            list(model.feature_names_in_)
        )

        default_inputs = get_default_inputs(feature_ranges)

        print("\nDefault inputs:")

        for feature, value in default_inputs.items():
            print(f"{feature}: {value:.6f}")

        result = predict_housing_value(
            default_inputs,
            model,
            metadata,
            feature_ranges
        )

        print("\nPrepared model input:")

        print(result["input_dataframe"].to_string(index=False))

        print(
            "\nBedroom-to-room ratio:",
            f"{result['bedroom_room_ratio']:.6f}"
        )

        print(
            "Estimated housing value:",
            format_currency(result["prediction_usd"])
        )

        print("\n[PASS] Model loading")

        print("[PASS] Metadata compatibility")

        print("[PASS] Training range loading")

        print("[PASS] Input validation")

        print("[PASS] Feature engineering")

        print("[PASS] Prediction generation")

        print("\nSTATUS: PREDICTION ENGINE READY")

    except PriceWiseError as error:

        print(f"\n[FAIL] {error}")

        raise SystemExit(1)
