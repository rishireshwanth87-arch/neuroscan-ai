import React, { useState } from "react";
import { Download, Eye, FileJson, Layers, Loader2, Printer, SlidersHorizontal, Info } from "lucide-react";

export default function GradCamViewer({
    previewB64,
    overlayB64,
    predictedClass,
    camMethod = "gradcam",
    camLayer = "layer4",
    camGridSize = "7x7",
    camLoading = false,
    onCamChange,
    result = null,
}) {
    const [mode, setMode] = useState("blend"); // "blend" | "split"
    const [opacity, setOpacity] = useState(0.75);

    if (!previewB64 || !overlayB64) return null;

    const methodLabel = camMethod === "gradcam++" ? "Grad-CAM++" : "Grad-CAM";
    const gridLabel = camGridSize.replace("x", "×");

    const handleExportJson = () => {
        if (!result) return;
        const payload = {
            exported_at: new Date().toISOString(),
            project: "NeuroScan AI (Educational / Research Prototype)",
            file_sha256_prefix: result.file_sha256_prefix,
            predicted_class: result.predicted_class,
            confidence: result.confidence,
            confidence_tier: result.confidence_tier,
            is_uncertain: result.is_uncertain,
            uncertainty_threshold: result.uncertainty_threshold,
            temperature: result.temperature,
            probabilities: result.probabilities,
            input_metadata: result.input_metadata,
            explainability: {
                method: camMethod,
                layer: camLayer,
                grid_size: camGridSize,
            },
            ood_check: {
                is_ood_suspect: Boolean(result.is_ood_suspect),
                ood_reasons: result.ood_reasons || [],
                modality_check: result.modality_check || null,
            },
            model_arch: result.model_arch,
            device: result.device,
            latency_ms: result.latency_ms,
            disclaimer: result.disclaimer,
        };
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `neuroscan-report-${result.file_sha256_prefix || "scan"}.json`;
        a.click();
        URL.revokeObjectURL(url);
    };

    const handlePrintReport = () => {
        window.print();
    };

    return (
        <section className="card explain-card" aria-label="Grad-CAM Explainability Viewer">
            <div className="card-header-row">
                <div>
                    <h3 className="card-title">
                        <Eye size={17} aria-hidden="true" />
                        {methodLabel} Spatial Saliency
                        {camLoading && <Loader2 size={14} className="spin accent-text" aria-hidden="true" />}
                    </h3>
                    <p className="card-subtitle">
                        ResNet18 <code>{camLayer}[-1]</code> ({gridLabel}) attention for{" "}
                        <strong className="accent-text">{predictedClass.replace("_", " ")}</strong>
                    </p>
                </div>

                <div className="explain-actions no-print">
                    <div className="segmented-control" role="group" aria-label="Grad-CAM view mode">
                        <button
                            type="button"
                            className={`seg-btn ${mode === "blend" ? "active" : ""}`}
                            onClick={() => setMode("blend")}
                        >
                            <SlidersHorizontal size={14} aria-hidden="true" />
                            Interactive Blend
                        </button>
                        <button
                            type="button"
                            className={`seg-btn ${mode === "split" ? "active" : ""}`}
                            onClick={() => setMode("split")}
                        >
                            <Layers size={14} aria-hidden="true" />
                            Side-by-Side
                        </button>
                    </div>
                    <a
                        className="btn btn-secondary btn-sm"
                        href={overlayB64}
                        download={`neuroscan-${camMethod}-${camLayer}-${predictedClass || "overlay"}.png`}
                    >
                        <Download size={14} aria-hidden="true" />
                        Export PNG
                    </a>
                    {result && (
                        <>
                            <button type="button" className="btn btn-secondary btn-sm" onClick={handleExportJson}>
                                <FileJson size={14} aria-hidden="true" />
                                Export JSON
                            </button>
                            <button type="button" className="btn btn-secondary btn-sm" onClick={handlePrintReport}>
                                <Printer size={14} aria-hidden="true" />
                                Print / PDF
                            </button>
                        </>
                    )}
                </div>
            </div>

            {onCamChange && (
                <div className="cam-controls no-print">
                    <div className="cam-control-group">
                        <span className="cam-control-label">Algorithm</span>
                        <div className="segmented-control" role="group" aria-label="Explainability algorithm">
                            <button
                                type="button"
                                className={`seg-btn ${camMethod === "gradcam" ? "active" : ""}`}
                                disabled={camLoading}
                                onClick={() => onCamChange("gradcam", camLayer)}
                            >
                                Grad-CAM
                            </button>
                            <button
                                type="button"
                                className={`seg-btn ${camMethod === "gradcam++" ? "active" : ""}`}
                                disabled={camLoading}
                                onClick={() => onCamChange("gradcam++", camLayer)}
                            >
                                Grad-CAM++
                            </button>
                        </div>
                    </div>

                    <div className="cam-control-group">
                        <span className="cam-control-label">Target Layer</span>
                        <div className="segmented-control" role="group" aria-label="Target convolutional layer">
                            <button
                                type="button"
                                className={`seg-btn ${camLayer === "layer4" ? "active" : ""}`}
                                disabled={camLoading}
                                onClick={() => onCamChange(camMethod, "layer4")}
                            >
                                layer4 (7×7)
                            </button>
                            <button
                                type="button"
                                className={`seg-btn ${camLayer === "layer3" ? "active" : ""}`}
                                disabled={camLoading}
                                onClick={() => onCamChange(camMethod, "layer3")}
                            >
                                layer3 (14×14)
                            </button>
                        </div>
                    </div>
                </div>
            )}

            {mode === "blend" ? (
                <div className="blend-workspace">
                    <div className="blend-stage">
                        <img
                            src={previewB64}
                            alt="Preprocessed 224 by 224 MRI slice"
                            className="stage-img base-img"
                        />
                        <img
                            src={overlayB64}
                            alt={`${methodLabel} saliency heatmap overlay`}
                            className="stage-img overlay-img"
                            style={{ opacity }}
                        />
                        <span className="stage-badge">224 × 224 RGB</span>
                    </div>

                    <div className="opacity-control no-print">
                        <label htmlFor="gradcam-opacity" className="opacity-label">
                            <span>Heatmap Blend Opacity</span>
                            <span className="mono">{Math.round(opacity * 100)}%</span>
                        </label>
                        <input
                            id="gradcam-opacity"
                            type="range"
                            min="0"
                            max="1"
                            step="0.05"
                            value={opacity}
                            onChange={(e) => setOpacity(parseFloat(e.target.value))}
                            className="range-slider"
                        />
                        <div className="range-ticks">
                            <span>0% (Original MRI)</span>
                            <span>50%</span>
                            <span>100% (Full {methodLabel})</span>
                        </div>
                    </div>
                </div>
            ) : (
                <div className="split-grid">
                    <figure className="split-pane">
                        <img src={previewB64} alt="Preprocessed 224 by 224 MRI slice" />
                        <figcaption>Preprocessed Input (224 × 224)</figcaption>
                    </figure>
                    <figure className="split-pane">
                        <img src={overlayB64} alt={`${methodLabel} saliency heatmap overlay`} />
                        <figcaption>
                            {methodLabel} · {camLayer} ({gridLabel})
                        </figcaption>
                    </figure>
                </div>
            )}

            <div className="info-callout subtle">
                <Info size={15} aria-hidden="true" />
                <span>
                    <strong>Explainability Scope:</strong> {methodLabel} highlights {gridLabel} convolutional
                    regions from <code>{camLayer}[-1]</code> influencing the classifier (a shortcut-learning sanity
                    check). It is <strong>not</strong> pixel-level tumor segmentation or clinical localization.
                </span>
            </div>
        </section>
    );
}

