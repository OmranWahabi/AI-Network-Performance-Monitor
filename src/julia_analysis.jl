using Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using CSV
using DataFrames
using Statistics
using StatsBase

# ============================================================
# Network Anomaly Detector - Julia Statistical Analysis
# ============================================================

const PROJECT_ROOT = normpath(joinpath(@__DIR__, ".."))
const INPUT_FILE = joinpath(PROJECT_ROOT, "data", "network_metrics_with_predictions.csv")
const RESULTS_DIR = joinpath(PROJECT_ROOT, "results")
const OUTPUT_FILE = joinpath(RESULTS_DIR, "julia_analysis_results.csv")

# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

if !isfile(INPUT_FILE)
    error("Input file not found: $INPUT_FILE")
end

mkpath(RESULTS_DIR)

df = CSV.read(INPUT_FILE, DataFrame)

println("=" ^ 60)
println("NETWORK ANOMALY DETECTOR - JULIA ANALYSIS")
println("=" ^ 60)
println("Input file: $INPUT_FILE")
println("Dataset size: ", size(df))
println()

# ------------------------------------------------------------
# Validate required columns
# ------------------------------------------------------------

required_columns = [
    "is_anomaly",
    "predicted_anomaly",
    "anomaly_score",
    "latency_ms",
    "packet_loss_pct",
    "bandwidth_utilization_pct",
    "temperature_c",
    "signal_strength_dbm"
]

for column in required_columns
    if !(column in names(df))
        error("Required column not found: $column")
    end
end

# ------------------------------------------------------------
# Convert columns to numeric vectors
# ------------------------------------------------------------

actual = Int.(df.is_anomaly)
predicted = Int.(df.predicted_anomaly)

# ------------------------------------------------------------
# Confusion matrix
# ------------------------------------------------------------

true_positive = sum((actual .== 1) .& (predicted .== 1))
true_negative = sum((actual .== 0) .& (predicted .== 0))
false_positive = sum((actual .== 0) .& (predicted .== 1))
false_negative = sum((actual .== 1) .& (predicted .== 0))

# ------------------------------------------------------------
# Classification metrics
# ------------------------------------------------------------

precision = true_positive + false_positive == 0 ?
    0.0 :
    true_positive / (true_positive + false_positive)

recall = true_positive + false_negative == 0 ?
    0.0 :
    true_positive / (true_positive + false_negative)

f1_score = precision + recall == 0 ?
    0.0 :
    2 * precision * recall / (precision + recall)

accuracy = (true_positive + true_negative) / length(actual)

false_positive_rate = false_positive + true_negative == 0 ?
    0.0 :
    false_positive / (false_positive + true_negative)

false_negative_rate = false_negative + true_positive == 0 ?
    0.0 :
    false_negative / (false_negative + true_positive)

# ------------------------------------------------------------
# Dataset statistics
# ------------------------------------------------------------

total_records = nrow(df)
actual_anomalies = sum(actual)
predicted_anomalies = sum(predicted)

actual_anomaly_rate = actual_anomalies / total_records
predicted_anomaly_rate = predicted_anomalies / total_records

# ------------------------------------------------------------
# Anomaly score statistics
# ------------------------------------------------------------

score = df.anomaly_score

score_mean = mean(score)
score_std = std(score)
score_min = minimum(score)
score_median = median(score)
score_max = maximum(score)

# ------------------------------------------------------------
# Network metric statistics
# ------------------------------------------------------------

metrics = [
    "latency_ms",
    "packet_loss_pct",
    "bandwidth_utilization_pct",
    "temperature_c",
    "signal_strength_dbm"
]

println("DATASET SUMMARY")
println("-" ^ 60)
println("Total records: ", total_records)
println("Actual anomalies: ", actual_anomalies,
        " (", round(actual_anomaly_rate * 100, digits=2), "%)")
println("Predicted anomalies: ", predicted_anomalies,
        " (", round(predicted_anomaly_rate * 100, digits=2), "%)")
println()

println("CONFUSION MATRIX")
println("-" ^ 60)
println("True Negative : ", true_negative)
println("False Positive: ", false_positive)
println("False Negative: ", false_negative)
println("True Positive : ", true_positive)
println()

println("CLASSIFICATION METRICS")
println("-" ^ 60)
println("Accuracy : ", round(accuracy, digits=4))
println("Precision: ", round(precision, digits=4))
println("Recall   : ", round(recall, digits=4))
println("F1-score : ", round(f1_score, digits=4))
println("FPR      : ", round(false_positive_rate, digits=4))
println("FNR      : ", round(false_negative_rate, digits=4))
println()

println("ANOMALY SCORE")
println("-" ^ 60)
println("Mean   : ", round(score_mean, digits=6))
println("Std    : ", round(score_std, digits=6))
println("Minimum: ", round(score_min, digits=6))
println("Median : ", round(score_median, digits=6))
println("Maximum: ", round(score_max, digits=6))
println()

# ------------------------------------------------------------
# Compare normal vs anomalous observations
# ------------------------------------------------------------

println("NETWORK METRIC COMPARISON")
println("-" ^ 60)

comparison_rows = DataFrame(
    metric = String[],
    normal_mean = Float64[],
    anomaly_mean = Float64[],
    difference = Float64[],
    normal_std = Float64[],
    anomaly_std = Float64[]
)

for metric in metrics
    normal_values = df[df.is_anomaly .== 0, Symbol(metric)]
    anomaly_values = df[df.is_anomaly .== 1, Symbol(metric)]

    normal_mean = mean(normal_values)
    anomaly_mean = mean(anomaly_values)

    normal_std = std(normal_values)
    anomaly_std = std(anomaly_values)

    difference = anomaly_mean - normal_mean

    push!(
        comparison_rows,
        (
            metric,
            normal_mean,
            anomaly_mean,
            difference,
            normal_std,
            anomaly_std
        )
    )

    println(
        metric,
        " | normal mean = ",
        round(normal_mean, digits=4),
        " | anomaly mean = ",
        round(anomaly_mean, digits=4),
        " | difference = ",
        round(difference, digits=4)
    )
end

println()

# ------------------------------------------------------------
# Export results
# ------------------------------------------------------------

results = DataFrame(
    metric = [
        "total_records",
        "actual_anomalies",
        "predicted_anomalies",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positive_rate",
        "false_negative_rate",
        "anomaly_score_mean",
        "anomaly_score_std",
        "anomaly_score_min",
        "anomaly_score_median",
        "anomaly_score_max"
    ],
    value = Float64[
        total_records,
        actual_anomalies,
        predicted_anomalies,
        true_negative,
        false_positive,
        false_negative,
        true_positive,
        accuracy,
        precision,
        recall,
        f1_score,
        false_positive_rate,
        false_negative_rate,
        score_mean,
        score_std,
        score_min,
        score_median,
        score_max
    ]
)

CSV.write(OUTPUT_FILE, results)

comparison_file = joinpath(RESULTS_DIR, "network_metric_comparison.csv")
CSV.write(comparison_file, comparison_rows)

println("RESULTS")
println("-" ^ 60)
println("Metrics saved to:")
println(OUTPUT_FILE)
println()
println("Network comparison saved to:")
println(comparison_file)
println()
println("=" ^ 60)
println("Julia analysis completed successfully.")
println("=" ^ 60)