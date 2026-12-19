import React, { useState } from "react";
import { Download, Eye, Layers, SlidersHorizontal, Info } from "lucide-react";

export default function GradCamViewer({ previewB64, overlayB64, predictedClass }) {
    const [mode, setMode] = useState("blend"); // "blend" | "split"
    const [opacity, setOpacity] = useState(0.75);

    if (!previewB64 || !overlayB64) return null;

    return (
        <section className="card explain-card" aria-label="Grad-CAM Explainability Viewer">
            <div className="card-header-row">
                <div>
                    <h3 className="card-title">
                        <Eye size={17} aria-hidden="true" />
                        Grad-CAM Spatial Saliency
                    </h3>
                    <p className="card-subtitle">
                        ResNet18 <code>layer4[-1]</code> gradient attention for{" "}
                        <strong className="accent-text">{predictedClass.replace("_", " ")}</strong>
                    </p>
                </div>

                <div className="explain-actions">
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
                        download={`neuroscan-gradcam-${predictedClass || "overlay"}.png`}
                    >
                        <Download size={14} aria-hidden="true" />
                        Export PNG
                    </a>
                </div>
            </div>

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
                            alt="Grad-CAM saliency heatmap overlay"
                            className="stage-img overlay-img"
                            style={{ opacity }}
                        />
                        <span className="stage-badge">224 × 224 RGB</span>
                    </div>

                    <div className="opacity-control">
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
                            <span>100% (Full Grad-CAM)</span>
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
                        <img src={overlayB64} alt="Grad-CAM saliency heatmap overlay" />
                        <figcaption>Grad-CAM Saliency Overlay</figcaption>
                    </figure>
                </div>
            )}

            <div className="info-callout subtle">
                <Info size={15} aria-hidden="true" />
                <span>
                    <strong>Explainability Scope:</strong> Grad-CAM highlights coarse 7×7 convolutional
                    regions influencing the classifier (a shortcut-learning sanity check). It is{" "}
                    <strong>not</strong> pixel-level tumor segmentation or clinical localization.
                </span>
            </div>
        </section>
    );
}

