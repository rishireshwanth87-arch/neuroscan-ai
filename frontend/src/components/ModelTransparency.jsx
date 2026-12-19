import React from "react";
import { Cpu, Database, ShieldAlert, CheckCircle2, Gauge, Microscope } from "lucide-react";

const LABELS = {
    glioma: "Glioma",
    meningioma: "Meningioma",
    pituitary: "Pituitary",
    no_tumor: "No Tumor",
};

export default function ModelTransparency({ modelInfo, loading }) {
    if (loading) {
        return (
            <section className="card">
                <p className="muted">Loading frozen model metadata and canonical evaluation metrics...</p>
            </section>
        );
    }

    if (!modelInfo || (!modelInfo.model_loaded && !modelInfo.static_fallback)) {
        return (
            <section className="card">
                <p className="error-text">Model metadata unavailable. Verify backend artifacts are loaded.</p>
            </section>
        );
    }

    const evalData = modelInfo.evaluation || {};
    const testMetrics = evalData.test_metrics || {};
    const testCal = evalData.test_calibration || {};
    const valCal = modelInfo.validation_calibration || {};
    const baseline = evalData.baseline_comparison || {};
    const gradcamSanity = evalData.gradcam_mask_sanity || {};
    const covRows = evalData.test_accuracy_vs_coverage || [];
    const cm = testMetrics.confusion_matrix || { labels: [], matrix: [] };
    const perClass = testMetrics.per_class || {};
    const byPlane = testMetrics.by_plane || {};

    return (
        <div className="transparency-stack">
            <section className="alert-banner critical" role="note">
                <ShieldAlert size={20} aria-hidden="true" />
                <div>
                    <strong>Educational &amp; Research Prototype — Not a Clinical Diagnostic Tool</strong>
                    <p>
                        {modelInfo.disclaimer} {modelInfo.patient_level_limitation}
                    </p>
                </div>
            </section>

            <div className="kpi-grid">
                <div className="kpi-card">
                    <span className="kpi-label">Canonical Test Accuracy (n={evalData.canonical_test_count})</span>
                    <strong className="kpi-value mono">
                        {testMetrics.accuracy ? `${(testMetrics.accuracy * 100).toFixed(2)}%` : "—"}
                    </strong>
                    <span className="kpi-foot">ResNet18 Transfer Learning (Epoch {modelInfo.best_epoch})</span>
                </div>
                <div className="kpi-card">
                    <span className="kpi-label">Test Macro-F1 / OvR AUC</span>
                    <strong className="kpi-value mono">
                        {testMetrics.macro_f1 ? testMetrics.macro_f1.toFixed(4) : "—"} /{" "}
                        {testMetrics.macro_ovr_auc ? testMetrics.macro_ovr_auc.toFixed(4) : "—"}
                    </strong>
                    <span className="kpi-foot">Balanced across all 4 classes</span>
                </div>
                <div className="kpi-card">
                    <span className="kpi-label">Calibrated Test ECE (15 bins)</span>
                    <strong className="kpi-value mono">
                        {testCal.ece_after !== undefined ? testCal.ece_after.toFixed(4) : "—"}
                    </strong>
                    <span className="kpi-foot">
                        Down from {testCal.ece_before !== undefined ? testCal.ece_before.toFixed(4) : "—"} via
                        Val Temp Scaling (T={modelInfo.temperature})
                    </span>
                </div>
                <div className="kpi-card">
                    <span className="kpi-label">Uncertainty Floor (Val-Derived)</span>
                    <strong className="kpi-value mono">
                        {(modelInfo.uncertainty_threshold * 100).toFixed(0)}%
                    </strong>
                    <span className="kpi-foot">Peak Training VRAM: {modelInfo.peak_vram_mb} MB</span>
                </div>
            </div>

            <div className="two-col-grid">
                <section className="card">
                    <h3 className="card-title">
                        <Cpu size={17} aria-hidden="true" />
                        Model Comparison &amp; Per-Plane Breakdown
                    </h3>
                    <table className="data-table compact">
                        <thead>
                            <tr>
                                <th>Model</th>
                                <th>Val Acc</th>
                                <th>Val Macro-F1</th>
                                <th>Test Acc</th>
                                <th>Test Macro-F1</th>
                            </tr>
                        </thead>
                        <tbody>
                            <tr>
                                <td>
                                    <strong>ResNet18 (Production)</strong>
                                </td>
                                <td className="mono">
                                    {modelInfo.validation_metrics?.accuracy != null
                                        ? `${(modelInfo.validation_metrics.accuracy * 100).toFixed(2)}%`
                                        : "—"}
                                </td>
                                <td className="mono">
                                    {modelInfo.validation_metrics?.macro_f1 != null
                                        ? `${(modelInfo.validation_metrics.macro_f1 * 100).toFixed(2)}%`
                                        : "—"}
                                </td>
                                <td className="mono">
                                    {testMetrics.accuracy != null
                                        ? `${(testMetrics.accuracy * 100).toFixed(2)}%`
                                        : "—"}
                                </td>
                                <td className="mono">
                                    {testMetrics.macro_f1 != null
                                        ? `${(testMetrics.macro_f1 * 100).toFixed(2)}%`
                                        : "—"}
                                </td>
                            </tr>
                            {baseline.test && (
                                <tr>
                                    <td>Simple CNN Baseline</td>
                                    <td className="mono">
                                        {baseline.val?.accuracy != null
                                            ? `${(baseline.val.accuracy * 100).toFixed(2)}%`
                                            : "—"}
                                    </td>
                                    <td className="mono">
                                        {baseline.val?.macro_f1 != null
                                            ? `${(baseline.val.macro_f1 * 100).toFixed(2)}%`
                                            : "—"}
                                    </td>
                                    <td className="mono">
                                        {baseline.test?.accuracy != null
                                            ? `${(baseline.test.accuracy * 100).toFixed(2)}%`
                                            : "—"}
                                    </td>
                                    <td className="mono">
                                        {baseline.test?.macro_f1 != null
                                            ? `${(baseline.test.macro_f1 * 100).toFixed(2)}%`
                                            : "—"}
                                    </td>
                                </tr>
                            )}
                        </tbody>
                    </table>

                    <h4 className="sub-heading">Canonical Test Performance by Anatomical Plane</h4>
                    <div className="plane-pills">
                        {Object.entries(byPlane).map(([plane, m]) => (
                            <div key={plane} className="plane-chip">
                                <span className="plane-name">{plane.toUpperCase()}</span>
                                <span className="mono">
                                    Acc {(m.accuracy * 100).toFixed(2)}% | F1 {m.macro_f1.toFixed(4)} (n={m.count})
                                </span>
                            </div>
                        ))}
                    </div>
                </section>

                <section className="card">
                    <h3 className="card-title">
                        <Gauge size={17} aria-hidden="true" />
                        Per-Class Canonical Test Metrics (n={evalData.canonical_test_count})
                    </h3>
                    <table className="data-table compact">
                        <thead>
                            <tr>
                                <th>Class</th>
                                <th>Precision</th>
                                <th>Recall</th>
                                <th>F1-Score</th>
                                <th>Support</th>
                            </tr>
                        </thead>
                        <tbody>
                            {Object.entries(perClass).map(([cls, m]) => (
                                <tr key={cls}>
                                    <td>
                                        <span className={`class-chip class-${cls}`}>{LABELS[cls] || cls}</span>
                                    </td>
                                    <td className="mono">{m.precision.toFixed(4)}</td>
                                    <td className="mono">{m.recall.toFixed(4)}</td>
                                    <td className="mono">{m.f1.toFixed(4)}</td>
                                    <td className="mono">{m.support}</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </section>
            </div>

            <div className="two-col-grid">
                <section className="card">
                    <h3 className="card-title">
                        <CheckCircle2 size={17} aria-hidden="true" />
                        Canonical Test Confusion Matrix
                    </h3>
                    <p className="card-subtitle">Rows = ground truth class, Columns = predicted class</p>
                    <div className="table-scroll">
                        <table className="data-table compact cm-table">
                            <thead>
                                <tr>
                                    <th>True \ Pred</th>
                                    {cm.labels.map((lbl) => (
                                        <th key={lbl}>{LABELS[lbl] || lbl}</th>
                                    ))}
                                </tr>
                            </thead>
                            <tbody>
                                {cm.matrix.map((row, rIdx) => (
                                    <tr key={cm.labels[rIdx]}>
                                        <th>{LABELS[cm.labels[rIdx]] || cm.labels[rIdx]}</th>
                                        {row.map((val, cIdx) => (
                                            <td
                                                key={cIdx}
                                                className={`mono ${rIdx === cIdx ? "cm-diag" : val > 0 ? "cm-off" : ""}`}
                                            >
                                                {val}
                                            </td>
                                        ))}
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </section>

                <section className="card">
                    <h3 className="card-title">
                        <Database size={17} aria-hidden="true" />
                        Calibration, Coverage &amp; Dataset Hygiene
                    </h3>
                    <p className="card-subtitle">
                        Rule: {modelInfo.threshold_selection_rule}. Val NLL: {valCal.nll_before} &rarr;{" "}
                        {valCal.nll_after}. Calibration does not guarantee OOD reliability.
                    </p>
                    <table className="data-table compact">
                        <thead>
                            <tr>
                                <th>Confidence Threshold</th>
                                <th>Test Coverage</th>
                                <th>Accepted</th>
                                <th>Accuracy on Accepted</th>
                            </tr>
                        </thead>
                        <tbody>
                            {covRows.slice(0, 5).map((r) => (
                                <tr key={r.threshold}>
                                    <td className="mono">{(r.threshold * 100).toFixed(0)}%</td>
                                    <td className="mono">{(r.coverage * 100).toFixed(2)}%</td>
                                    <td className="mono">{r.accepted_count}</td>
                                    <td className="mono">{(r.accuracy_on_accepted * 100).toFixed(2)}%</td>
                                </tr>
                            ))}
                        </tbody>
                    </table>

                    <div className="info-callout subtle">
                        <Microscope size={15} aria-hidden="true" />
                        <span>
                            <strong>
                                Grad-CAM Mask Sanity Check (n={gradcamSanity.evaluated_tumor_images}, BRISC 2025 v2: 4,962
                                train / 886 canonical test):
                            </strong>{" "}
                            Mean energy inside tumor mask ={" "}
                            <code className="mono">
                                {gradcamSanity.mean_energy_in_mask != null
                                    ? `${(gradcamSanity.mean_energy_in_mask * 100).toFixed(1)}%`
                                    : "—"}
                            </code>
                            , pointing hit rate ={" "}
                            <code className="mono">
                                {gradcamSanity.pointing_hit_rate != null
                                    ? `${(gradcamSanity.pointing_hit_rate * 100).toFixed(1)}%`
                                    : "—"}
                            </code>
                            . Confirms cranial focus without background shortcuts; not segmentation.
                        </span>
                    </div>
                </section>
            </div>
        </div>
    );
}

