
"""
PriceWise - Interactive Housing Value Estimator

SkillMe Machine Learning Internship
Week 3 - Advanced Streamlit Application

Features:
- Single housing value prediction
- Two-house comparison
- Automatic feature engineering
- Historical housing distribution
- Reference prediction verification
- Downloadable prediction reports
- Robust input and artifact validation
"""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.prediction_engine import (
    ORIGINAL_FEATURES,
    FEATURE_LABELS,
    MODEL_PATH,
    METADATA_PATH,
    FEATURE_RANGES_PATH,
    REFERENCE_PATH,
    ArtifactError,
    InputValidationError,
    PredictionError,
    load_artifacts,
    get_default_inputs,
    validate_inputs,
    predict_housing_value,
    compare_houses,
    get_input_warnings,
    format_currency
)


# ============================================================
# 2. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PriceWise | Housing Value Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = Path(__file__).resolve().parent

DISTRIBUTION_PATH = (
    PROJECT_ROOT
    / "models"
    / "housing_price_distribution.csv"
)

GITHUB_URL = (
    "https://github.com/sridurga87/PriceWise"
)

PRIMARY = "#2563EB"
SUCCESS = "#16A34A"
ACCENT = "#F59E0B"
PURPLE = "#9333EA"


# ============================================================
# 3. PROFESSIONAL APPLICATION STYLING
# ============================================================

st.html("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

div[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 14px;
    padding: 16px;
}

div[data-testid="stMetricValue"] {
    font-weight: 700;
}

.pricewise-header {
    background: linear-gradient(
        120deg, #0F172A, #1D4ED8
    );
    padding: 28px;
    border-radius: 18px;
    margin-bottom: 18px;
    color: white;
}

.pricewise-header h1 {
    color: white;
    font-size: 2.7rem;
    margin: 0;
}

.pricewise-header p {
    color: #DBEAFE;
    margin: 8px 0;
}

.pricewise-tag {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border-radius: 20px;
    padding: 6px 12px;
    font-size: 0.85rem;
    margin-top: 8px;
}

</style>
""")


# ============================================================
# 4. APPLICATION HEADER
# ============================================================

st.html("""
<div class="pricewise-header">
    <h1>🏠 PriceWise</h1>
    <p>
        Intelligent Housing Value Estimator
    </p>
    <p>
        Explore housing characteristics, compare
        estimated values and understand model predictions.
    </p>
    <span class="pricewise-tag">
        SkillMe ML Internship | Week 3
    </span>
    <span class="pricewise-tag">
        Optimized Gradient Boosting
    </span>
</div>
""")


# ============================================================
# 5. CACHED ARTIFACT LOADING
# ============================================================

@st.cache_resource(show_spinner=False)
def load_cached_model(
    model_file,
    metadata_file,
    ranges_file,
    artifact_signature
):

    return load_artifacts(
        model_path=model_file,
        metadata_path=metadata_file,
        ranges_path=ranges_file
    )


@st.cache_data(show_spinner=False)
def load_housing_distribution(
    file_path,
    file_signature
):

    distribution = pd.read_csv(file_path)

    column = "Housing Value (USD)"

    if column not in distribution.columns:
        raise ValueError(
            "Housing value column is missing."
        )

    prices = pd.to_numeric(
        distribution[column],
        errors="raise"
    )

    if prices.empty:
        raise ValueError(
            "Housing distribution is empty."
        )

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError(
            "Housing distribution contains invalid values."
        )

    return prices


@st.cache_data(show_spinner=False)
def load_reference_data(
    file_path,
    file_signature
):

    reference = pd.read_csv(file_path)

    required_columns = (
        ORIGINAL_FEATURES
        + ["Expected Prediction (USD)"]
    )

    missing = [
        column
        for column in required_columns
        if column not in reference.columns
    ]

    if missing:
        raise ValueError(
            "Reference columns missing: "
            + ", ".join(missing)
        )

    return reference


def get_file_signature(path):

    information = Path(path).stat()

    return (
        information.st_mtime_ns,
        information.st_size
    )


# ============================================================
# 6. REQUIRED ARTIFACT VERIFICATION
# ============================================================

required_files = [
    MODEL_PATH,
    METADATA_PATH,
    FEATURE_RANGES_PATH
]

missing_files = [
    path.name
    for path in required_files
    if not path.is_file()
]

if missing_files:

    st.error(
        "Required model files are missing: "
        + ", ".join(missing_files)
    )

    st.info(
        "Restore the Week 2 artifacts inside "
        "the models folder and reload PriceWise."
    )

    st.code(
        "models/price_model.joblib\n"
        "models/model_metadata.json\n"
        "models/feature_ranges.json",
        language="text"
    )

    st.stop()


# ============================================================
# 7. LOAD TRAINED MODEL
# ============================================================

try:

    artifact_signature = tuple(
        get_file_signature(path)
        for path in required_files
    )

    with st.spinner(
        "Loading trained PriceWise model..."
    ):

        model, metadata, feature_ranges = (
            load_cached_model(
                str(MODEL_PATH),
                str(METADATA_PATH),
                str(FEATURE_RANGES_PATH),
                artifact_signature
            )
        )

except (ArtifactError, OSError) as error:

    st.error(
        f"Unable to initialize PriceWise: {error}"
    )

    st.stop()


performance = metadata["performance"]

default_inputs = get_default_inputs(
    feature_ranges
)


# ============================================================
# 8. LOAD SUPPORTING DATA
# ============================================================

historical_prices = None

reference_df = None

try:

    historical_prices = (
        load_housing_distribution(
            str(DISTRIBUTION_PATH),
            get_file_signature(
                DISTRIBUTION_PATH
            )
        )
    )

except Exception as error:

    st.warning(
        f"Historical chart unavailable: {error}"
    )


try:

    reference_df = load_reference_data(
        str(REFERENCE_PATH),
        get_file_signature(REFERENCE_PATH)
    )

except Exception as error:

    st.warning(
        f"Reference observations unavailable: {error}"
    )


# ============================================================
# 9. FEATURE DISPLAY SETTINGS
# ============================================================

FEATURE_SETTINGS = {

    "MedInc": {
        "label": "Median household income ($10,000s)",
        "step": 0.1,
        "format": "%.4f",
        "help": "A value of 5 represents $50,000."
    },

    "HouseAge": {
        "label": "Median house age (years)",
        "step": 1.0,
        "format": "%.0f",
        "help": "Median housing age in the block group."
    },

    "AveRooms": {
        "label": "Average rooms per household",
        "step": 0.1,
        "format": "%.4f",
        "help": "Average total rooms per household."
    },

    "AveBedrms": {
        "label": "Average bedrooms per household",
        "step": 0.1,
        "format": "%.4f",
        "help": "Bedrooms must not exceed total rooms."
    },

    "Population": {
        "label": "Block group population",
        "step": 100.0,
        "format": "%.0f",
        "help": "Population of the census block group."
    },

    "AveOccup": {
        "label": "Average household occupancy",
        "step": 0.1,
        "format": "%.4f",
        "help": "Average people per household."
    },

    "Latitude": {
        "label": "Latitude",
        "step": 0.01,
        "format": "%.2f",
        "help": "Latitude within the training range."
    },

    "Longitude": {
        "label": "Longitude",
        "step": 0.01,
        "format": "%.2f",
        "help": "Longitude within the training range."
    }
}


# ============================================================
# 10. SESSION STATE MANAGEMENT
# ============================================================

def initialize_inputs(prefix):

    for feature in ORIGINAL_FEATURES:

        key = f"{prefix}_{feature}"

        if key not in st.session_state:

            st.session_state[key] = float(
                default_inputs[feature]
            )


def reset_inputs(prefix):

    for feature in ORIGINAL_FEATURES:

        st.session_state[
            f"{prefix}_{feature}"
        ] = float(default_inputs[feature])

    st.session_state.pop(
        f"{prefix}_reference",
        None
    )


def load_reference_inputs(prefix, row_index):

    row = reference_df.iloc[row_index]

    inputs = {
        feature: float(row[feature])
        for feature in ORIGINAL_FEATURES
    }

    _, errors = validate_inputs(
        inputs,
        feature_ranges
    )

    if errors:

        st.session_state["reference_message"] = (
            "Reference row cannot be loaded into "
            "the interactive widgets: "
            + "; ".join(errors)
        )

        return

    for feature, value in inputs.items():

        st.session_state[
            f"{prefix}_{feature}"
        ] = value

    st.session_state[
        f"{prefix}_reference"
    ] = {
        "index": row_index,
        "inputs": inputs,
        "expected": float(
            row["Expected Prediction (USD)"]
        )
    }

    st.session_state.pop(
        "reference_message",
        None
    )


for prefix in ["single", "house_a", "house_b"]:

    initialize_inputs(prefix)


# ============================================================
# 11. REUSABLE INPUT WIDGETS
# ============================================================

def create_feature_widget(feature, prefix):

    settings = FEATURE_SETTINGS[feature]

    statistics = feature_ranges[feature]

    minimum = float(statistics["min"])

    maximum = float(statistics["max"])

    key = f"{prefix}_{feature}"

    slider_features = [
        "MedInc",
        "HouseAge",
        "Latitude",
        "Longitude"
    ]

    if feature in slider_features:

        return st.slider(
            label=settings["label"],
            min_value=minimum,
            max_value=maximum,
            step=settings["step"],
            format=settings["format"],
            help=settings["help"],
            key=key
        )

    return st.number_input(
        label=settings["label"],
        min_value=minimum,
        max_value=maximum,
        step=settings["step"],
        format=settings["format"],
        help=settings["help"],
        key=key
    )


def render_input_controls(prefix):

    inputs = {}

    st.markdown("#### Economic characteristics")

    inputs["MedInc"] = create_feature_widget(
        "MedInc",
        prefix
    )

    st.caption(
        "Historical income equivalent: "
        f"${inputs['MedInc'] * 10000:,.0f}"
    )

    st.markdown("#### Housing characteristics")

    for feature in [
        "HouseAge",
        "AveRooms",
        "AveBedrms"
    ]:

        inputs[feature] = (
            create_feature_widget(
                feature,
                prefix
            )
        )

    st.markdown("#### Community characteristics")

    for feature in [
        "Population",
        "AveOccup"
    ]:

        inputs[feature] = (
            create_feature_widget(
                feature,
                prefix
            )
        )

    st.markdown("#### Geographical location")

    for feature in [
        "Latitude",
        "Longitude"
    ]:

        inputs[feature] = (
            create_feature_widget(
                feature,
                prefix
            )
        )

    return inputs


# ============================================================
# 12. PREDICTION AND VALIDATION HELPERS
# ============================================================

def generate_prediction(inputs, label):

    clean_inputs, errors = validate_inputs(
        inputs,
        feature_ranges
    )

    if errors:

        st.warning(
            f"{label}: Prediction paused."
        )

        for error in errors:

            st.warning(error)

        return None

    try:

        return predict_housing_value(
            clean_inputs,
            model,
            metadata,
            feature_ranges
        )

    except InputValidationError as error:

        st.warning(str(error))

    except PredictionError as error:

        st.error(str(error))

    return None


def render_input_warnings(inputs):

    warnings = get_input_warnings(
        inputs,
        feature_ranges
    )

    if warnings:

        with st.expander(
            "Unusual input values",
            expanded=True
        ):

            for warning in warnings:

                st.warning(warning)


# ============================================================
# 13. HISTORICAL DISTRIBUTION CHART
# ============================================================

def create_distribution_chart(
    prices,
    predictions
):

    figure = go.Figure()

    figure.add_trace(
        go.Histogram(
            x=prices,
            nbinsx=45,
            name="Historical housing values",
            marker=dict(
                color=PRIMARY,
                line=dict(
                    color="white",
                    width=0.5
                )
            ),
            opacity=0.75
        )
    )

    counts, _ = np.histogram(
        prices,
        bins=45
    )

    chart_height = max(counts) * 1.12

    historical_median = float(
        prices.median()
    )

    markers = [
        (
            "Historical median",
            historical_median,
            ACCENT,
            "dot"
        )
    ]

    for label, value, color in predictions:

        markers.append(
            (
                label,
                value,
                color,
                "dash"
            )
        )

    for label, value, color, dash in markers:

        figure.add_vline(
            x=value,
            line_width=2.5,
            line_dash=dash,
            line_color=color
        )

        figure.add_trace(
            go.Scatter(
                x=[value, value],
                y=[0, chart_height],
                mode="lines",
                name=(
                    f"{label}: ${value:,.0f}"
                ),
                line=dict(
                    color=color,
                    width=2.5,
                    dash=dash
                ),
                hovertemplate=(
                    f"{label}: ${value:,.2f}"
                    "<extra></extra>"
                )
            )
        )

    figure.update_layout(
        title="Estimated Values vs Historical Distribution",
        xaxis_title="Median Housing Value (USD)",
        yaxis_title="Number of Census Block Groups",
        height=480,
        bargap=0.02,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        ),
        margin=dict(
            l=30,
            r=30,
            t=115,
            b=30
        )
    )

    figure.update_xaxes(
        tickprefix="$",
        tickformat=",.0f"
    )

    return figure


# ============================================================
# 14. PREDICTION REPORT EXPORT
# ============================================================

def create_report(inputs, result, label):

    report = {
        "Configuration": label,
        **inputs,
        "BedroomRoomRatio": result[
            "bedroom_room_ratio"
        ],
        "Estimated Housing Value (USD)": result[
            "prediction_usd"
        ],
        "Model": metadata["model"]["configuration"],
        "Dataset Year": 1990,
        "Observation Type": "Census block group"
    }

    return report


def render_download(reports, filename):

    report_df = pd.DataFrame(reports)

    csv_data = report_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download prediction report (CSV)",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        width="stretch"
    )


# ============================================================
# 15. PREDICTION TRANSPARENCY
# ============================================================

def render_transparency(result, label):

    with st.expander(
        f"{label}: Prepared model input"
    ):

        st.dataframe(
            result["input_dataframe"],
            hide_index=True,
            width="stretch"
        )

        st.code(
            "BedroomRoomRatio = AveBedrms / AveRooms",
            language="python"
        )

        st.write(
            "Raw model prediction:",
            result["raw_prediction"]
        )

        st.write(
            "Target multiplier:",
            metadata["dataset"]["target_multiplier"]
        )

        st.write(
            "Final estimate:",
            format_currency(
                result["prediction_usd"]
            )
        )

        st.caption(
            "Feature order: "
            + " → ".join(
                model.feature_names_in_
            )
        )


# ============================================================
# 16. REFERENCE PREDICTION VERIFICATION
# ============================================================

def render_reference_verification(
    inputs,
    result,
    prefix
):

    reference = st.session_state.get(
        f"{prefix}_reference"
    )

    if reference is None:

        return

    same_inputs = all(
        np.isclose(
            inputs[feature],
            reference["inputs"][feature],
            rtol=0,
            atol=1e-10
        )
        for feature in ORIGINAL_FEATURES
    )

    if not same_inputs:

        st.info(
            "Reference inputs have been modified. "
            "Reload the reference observation "
            "to verify an exact match."
        )

        return

    expected = reference["expected"]

    actual = result["prediction_usd"]

    difference = abs(expected - actual)

    matches = np.isclose(
        expected,
        actual,
        rtol=1e-10,
        atol=1e-6
    )

    st.subheader(
        "Reference Prediction Verification"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Week 2 notebook prediction",
        format_currency(expected)
    )

    col2.metric(
        "Application prediction",
        format_currency(actual)
    )

    col3.metric(
        "Absolute difference",
        f"${difference:.8f}"
    )

    if matches:

        st.success(
            "PASS: Application prediction matches "
            "the saved Week 2 notebook prediction."
        )

    else:

        st.error(
            "Reference prediction mismatch detected."
        )


# ============================================================
# 17. APPLICATION MODE SELECTION
# ============================================================

with st.sidebar:

    st.title("PriceWise Controls")

    mode = st.radio(
        "Application mode",
        [
            "Single prediction",
            "Compare two houses"
        ],
        key="application_mode"
    )

    st.divider()

    if mode == "Single prediction":

        st.button(
            "Reset inputs",
            on_click=reset_inputs,
            args=("single",),
            width="stretch"
        )

        if (
            reference_df is not None
            and not reference_df.empty
        ):

            with st.expander(
                "Load reference observation"
            ):

                selected_row = st.selectbox(
                    "Week 2 test observation",
                    options=list(
                        range(len(reference_df))
                    ),
                    format_func=lambda index: (
                        f"Observation {index + 1}"
                    )
                )

                st.button(
                    "Load reference inputs",
                    on_click=load_reference_inputs,
                    args=(
                        "single",
                        selected_row
                    ),
                    width="stretch"
                )

                if (
                    "reference_message"
                    in st.session_state
                ):

                    st.warning(
                        st.session_state[
                            "reference_message"
                        ]
                    )

        user_inputs = render_input_controls(
            "single"
        )

    else:

        st.info(
            "Configure House A and House B "
            "in the main dashboard."
        )

        st.button(
            "Reset House A",
            on_click=reset_inputs,
            args=("house_a",),
            width="stretch"
        )

        st.button(
            "Reset House B",
            on_click=reset_inputs,
            args=("house_b",),
            width="stretch"
        )

    st.divider()

    st.caption(
        "Input limits are derived from "
        "the Week 2 training dataset."
    )

    st.warning(
        "This application uses historical "
        "1990 California census data. "
        "It does not provide current "
        "real estate market valuations."
    )

    st.markdown(
        f"[View GitHub repository]({GITHUB_URL})"
    )


# ============================================================
# 18. SINGLE PREDICTION MODE
# ============================================================

if mode == "Single prediction":

    st.subheader("Housing Value Prediction")

    result = generate_prediction(
        user_inputs,
        "Housing configuration"
    )

    if result is None:

        st.info(
            "Correct the invalid inputs "
            "to continue."
        )

        st.stop()

    prediction_usd = result[
        "prediction_usd"
    ]

    st.metric(
        "Estimated Median Housing Value",
        format_currency(prediction_usd),
        help=(
            "Historical area-level estimate, "
            "not an individual property valuation."
        )
    )

    st.caption(
        "Predictions recalculate automatically "
        "when input values change."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Bedroom-to-Room Ratio",
        f"{result['bedroom_room_ratio']:.4f}"
    )

    col2.metric(
        "Model Test R²",
        f"{performance['test_r2']:.4f}"
    )

    col3.metric(
        "Model Test MAE",
        format_currency(
            performance["test_mae_usd"]
        )
    )

    render_input_warnings(user_inputs)

    if historical_prices is not None:

        st.divider()

        st.subheader(
            "Historical Housing Market Context"
        )

        figure = create_distribution_chart(
            historical_prices,
            [
                (
                    "Current estimate",
                    prediction_usd,
                    SUCCESS
                )
            ]
        )

        st.plotly_chart(
            figure,
            width="stretch"
        )

        historical_median = float(
            historical_prices.median()
        )

        difference = (
            prediction_usd
            - historical_median
        )

        percentile = float(
            (
                historical_prices
                <= prediction_usd
            ).mean() * 100
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Historical Median",
            format_currency(
                historical_median
            )
        )

        col2.metric(
            "Difference from Median",
            f"${abs(difference):,.0f}",
            delta=(
                "Above median"
                if difference > 0
                else "Below median"
                if difference < 0
                else "Equal to median"
            ),
            delta_color="off"
        )

        col3.metric(
            "Historical Percentile",
            f"{percentile:.1f}%"
        )

        st.caption(
            "Percentile is the percentage of "
            "historical target values less than "
            "or equal to the current estimate."
        )

    render_reference_verification(
        user_inputs,
        result,
        "single"
    )

    render_transparency(
        result,
        "Single prediction"
    )

    render_download(
        [
            create_report(
                user_inputs,
                result,
                "Single prediction"
            )
        ],
        "pricewise_prediction_report.csv"
    )


# ============================================================
# 19. TWO-HOUSE COMPARISON MODE
# ============================================================

else:

    st.subheader(
        "Compare Two Housing Configurations"
    )

    st.caption(
        "Compare estimated historical median "
        "housing values using two independent "
        "sets of input features."
    )

    col_a, col_b = st.columns(2)

    with col_a:

        st.markdown("### House A")

        with st.expander(
            "Configure House A",
            expanded=True
        ):

            house_a_inputs = (
                render_input_controls(
                    "house_a"
                )
            )

        result_a = generate_prediction(
            house_a_inputs,
            "House A"
        )

        if result_a is not None:

            st.metric(
                "House A Estimated Value",
                format_currency(
                    result_a["prediction_usd"]
                )
            )

            st.metric(
                "House A Bedroom-to-Room Ratio",
                f"{result_a['bedroom_room_ratio']:.4f}"
            )

            render_input_warnings(
                house_a_inputs
            )

    with col_b:

        st.markdown("### House B")

        with st.expander(
            "Configure House B",
            expanded=True
        ):

            house_b_inputs = (
                render_input_controls(
                    "house_b"
                )
            )

        result_b = generate_prediction(
            house_b_inputs,
            "House B"
        )

        if result_b is not None:

            st.metric(
                "House B Estimated Value",
                format_currency(
                    result_b["prediction_usd"]
                )
            )

            st.metric(
                "House B Bedroom-to-Room Ratio",
                f"{result_b['bedroom_room_ratio']:.4f}"
            )

            render_input_warnings(
                house_b_inputs
            )

    if result_a is None or result_b is None:

        st.info(
            "Both housing configurations must "
            "be valid before comparing estimates."
        )

        st.stop()

    price_a = result_a["prediction_usd"]

    price_b = result_b["prediction_usd"]

    difference = price_b - price_a

    percentage_difference = (
        difference / price_a
    ) * 100

    st.divider()

    st.subheader("Comparison Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Absolute Value Difference",
        format_currency(abs(difference))
    )

    col2.metric(
        "House B vs House A",
        f"{percentage_difference:+.2f}%"
    )

    higher = (
        "House B"
        if difference > 0
        else "House A"
        if difference < 0
        else "Equal"
    )

    col3.metric(
        "Higher Estimated Value",
        higher
    )

    if difference > 0:

        st.success(
            "House B has a higher estimated value "
            f"by {format_currency(difference)}."
        )

    elif difference < 0:

        st.success(
            "House A has a higher estimated value "
            f"by {format_currency(abs(difference))}."
        )

    else:

        st.info(
            "Both configurations have the "
            "same estimated value."
        )

    comparison_chart = go.Figure(
        data=[
            go.Bar(
                x=["House A", "House B"],
                y=[price_a, price_b],
                marker_color=[
                    SUCCESS,
                    PURPLE
                ],
                text=[
                    format_currency(price_a),
                    format_currency(price_b)
                ],
                textposition="outside"
            )
        ]
    )

    comparison_chart.update_layout(
        title="Estimated Housing Value Comparison",
        yaxis_title="Estimated Value (USD)",
        height=380,
        showlegend=False,
        margin=dict(
            t=60,
            b=30
        )
    )

    comparison_chart.update_yaxes(
        tickprefix="$",
        tickformat=",.0f",
        range=[
            0,
            max(price_a, price_b) * 1.2
        ]
    )

    st.plotly_chart(
        comparison_chart,
        width="stretch"
    )

    if historical_prices is not None:

        st.subheader(
            "Historical Distribution Comparison"
        )

        figure = create_distribution_chart(
            historical_prices,
            [
                (
                    "House A",
                    price_a,
                    SUCCESS
                ),
                (
                    "House B",
                    price_b,
                    PURPLE
                )
            ]
        )

        st.plotly_chart(
            figure,
            width="stretch"
        )

    st.subheader("Feature Comparison")

    comparison_records = []

    for feature in ORIGINAL_FEATURES:

        comparison_records.append({
            "Feature": FEATURE_LABELS[feature],
            "House A": house_a_inputs[feature],
            "House B": house_b_inputs[feature],
            "Difference (B - A)": (
                house_b_inputs[feature]
                - house_a_inputs[feature]
            )
        })

    comparison_records.append({
        "Feature": "Bedroom-to-Room Ratio",
        "House A": result_a[
            "bedroom_room_ratio"
        ],
        "House B": result_b[
            "bedroom_room_ratio"
        ],
        "Difference (B - A)": (
            result_b["bedroom_room_ratio"]
            - result_a["bedroom_room_ratio"]
        )
    })

    st.dataframe(
        pd.DataFrame(
            comparison_records
        ).round(6),
        hide_index=True,
        width="stretch"
    )

    render_transparency(
        result_a,
        "House A"
    )

    render_transparency(
        result_b,
        "House B"
    )

    render_download(
        [
            create_report(
                house_a_inputs,
                result_a,
                "House A"
            ),
            create_report(
                house_b_inputs,
                result_b,
                "House B"
            )
        ],
        "pricewise_comparison_report.csv"
    )


# ============================================================
# 20. MODEL PERFORMANCE DASHBOARD
# ============================================================

st.divider()

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Week 1 Linear Regression MAE",
    format_currency(
        performance["week1_mae_usd"]
    )
)

col2.metric(
    "Week 2 Optimized Model MAE",
    format_currency(
        performance["test_mae_usd"]
    )
)

col3.metric(
    "MAE Reduction",
    f"{performance['improvement_vs_week1_percent']:.2f}%"
)

st.success(
    "The optimized Week 2 model is reused "
    "without additional training."
)

with st.expander(
    "View trained model information"
):

    model_details = {
        "Algorithm": metadata["model"]["algorithm"],
        "Configuration": metadata["model"]["configuration"],
        "Estimator": type(model).__name__,
        "Training observations": metadata[
            "dataset"
        ]["training_observations"],
        "Testing observations": metadata[
            "dataset"
        ]["testing_observations"],
        "Required features": metadata[
            "features"
        ]["number_of_features"],
        "Cross-validation MAE": format_currency(
            performance["cv_mae_usd"]
        ),
        "Test RMSE": format_currency(
            performance["test_rmse_usd"]
        ),
        "Test R²": performance["test_r2"]
    }

    details_df = pd.DataFrame([
        {
            "Property": str(key),
            "Value": str(value)
        }
        for key, value in model_details.items()
    ])

    st.dataframe(
        details_df,
        hide_index=True,
        width="stretch"
    )


# ============================================================
# 21. DATASET INFORMATION AND LIMITATIONS
# ============================================================

with st.expander(
    "Dataset information and limitations"
):

    st.markdown("""
    - The dataset is based on the 1990 California census.
    - Each observation represents a census block group,
      not an individual property.
    - The target is historical median housing value.
    - Historical target values are capped near $500,001.
    - Unusual input combinations may produce
      unreliable estimates.
    - Model predictions are not guaranteed market prices.
    - MAE is an aggregate error metric,
      not an individual prediction interval.
    - R² is not a prediction accuracy percentage.
    - Random train-test splitting does not establish
      geographical generalization.
    - The test set was previously used during Week 1
      and Week 2 educational experiments.
    - The application is intended for educational use.
    """)


# ============================================================
# 22. APPLICATION FOOTER
# ============================================================

st.divider()

st.markdown("""
**PriceWise — House Price Prediction App**

Developed as part of the SkillMe Machine Learning
Internship using Python, Scikit-learn, Streamlit,
Pandas, Plotly and Joblib.
""")

st.caption(
    "Week 3 | Interactive Application Development | "
    "Educational Machine Learning Project"
)

st.markdown(
    f"[GitHub Repository]({GITHUB_URL})"
)
