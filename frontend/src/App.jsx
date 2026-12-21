import React, { useCallback, useEffect, useRef, useState } from "react";
import {
    Activity,
    AlertTriangle,
    Brain,
    CheckCircle2,
    Cpu,
    FileImage,
    History,
    Info,
    Loader2,
    RotateCcw,
    ShieldAlert,
    Sparkles,
    Upload,
} from "lucide-react";
import GradCamViewer from "./components/GradCamViewer.jsx";
import HistoryPanel from "./components/HistoryPanel.jsx";
import ModelTransparency from "./components/ModelTransparency.jsx";
import staticModelInfo from "./data/staticModelInfo.json";
import staticSamples from "./data/staticSamples.json";

const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");
const apiUrl = (path) => `${API_BASE}${path}`;
const isJsonResponse = (res) =>
    res.ok && (res.headers.get("content-type") || "").toLowerCase().includes("application/json");
const isLocalHost = () =>
    typeof window !== "undefined" &&
    (window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost");

const CLASS_DISPLAY = {
    glioma: "Glioma",
    meningioma: "Meningioma",
    pituitary: "Pituitary Tumor",
    no_tumor: "No Tumor",
};

const PIPELINE_STEPS = [
    "Validating MRI file bytes & dimensions",
    "Padding to square & resizing to 224×224 RGB",
    "Running temperature-scaled ResNet18 inference",
    "Generating Grad-CAM spatial saliency overlay",
];

const MAX_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/jpeg", "image/png"]);

export default function App() {
    const [activeTab, setActiveTab] = useState("workbench"); // workbench | transparency | history
    const [health, setHealth] = useState(null);
    const [showcaseMode, setShowcaseMode] = useState(false);
    const [modelInfo, setModelInfo] = useState(null);
    const [modelLoading, setModelLoading] = useState(true);
    const [samples, setSamples] = useState([]);
    const [historyItems, setHistoryItems] = useState([]);
    const [historyLoading, setHistoryLoading] = useState(false);

    const [selectedFile, setSelectedFile] = useState(null);
    const [activeSample, setActiveSample] = useState(null);
    const [localPreviewUrl, setLocalPreviewUrl] = useState(null);
    const [localMeta, setLocalMeta] = useState(null);
    const [dragOver, setDragOver] = useState(false);

    const [predicting, setPredicting] = useState(false);
    const [camLoading, setCamLoading] = useState(false);
    const [camMethod, setCamMethod] = useState("gradcam");
    const [camLayer, setCamLayer] = useState("layer4");
    const [pipelineStage, setPipelineStage] = useState(0);
    const [result, setResult] = useState(null);
    const [errorMsg, setErrorMsg] = useState("");
    const fileInputRef = useRef(null);
    const previewSeqRef = useRef(0);
    const predictSeqRef = useRef(0);
    const previewUrlRef = useRef(null);

    useEffect(() => {
        previewUrlRef.current = localPreviewUrl;
    }, [localPreviewUrl]);

    useEffect(() => {
        return () => {
            if (previewUrlRef.current && previewUrlRef.current.startsWith("blob:")) {
                URL.revokeObjectURL(previewUrlRef.current);
            }
        };
    }, []);

    const fetchHistory = useCallback(async () => {
        setHistoryLoading(true);
        try {
            const res = await fetch(apiUrl("/api/history"));
            if (isJsonResponse(res)) {
                const data = await res.json();
                setHistoryItems(data.items || []);
            }
        } catch {
            // ignore transient poll failure
        } finally {
            setHistoryLoading(false);
        }
    }, []);

    useEffect(() => {
        async function bootstrap() {
            const enableStaticShowcase = () => {
                setShowcaseMode(true);
                setModelInfo((prev) => prev || staticModelInfo);
                setSamples((prev) => (prev.length > 0 ? prev : staticSamples.samples));
            };

            try {
                const [hRes, mRes, sRes] = await Promise.all([
                    fetch(apiUrl("/api/health")),
                    fetch(apiUrl("/api/model-info")),
                    fetch(apiUrl("/api/samples")),
                ]);
                if (isJsonResponse(hRes)) {
                    setHealth(await hRes.json());
                    setShowcaseMode(false);
                } else if (!API_BASE && !isLocalHost()) {
                    enableStaticShowcase();
                } else {
                    setErrorMsg("Unable to reach NeuroScan backend API. Ensure Flask is running.");
                }

                if (isJsonResponse(mRes)) {
                    setModelInfo(await mRes.json());
                } else {
                    setModelInfo(staticModelInfo);
                }

                if (isJsonResponse(sRes)) {
                    const sData = await sRes.json();
                    setSamples(sData.samples || []);
                } else if (!API_BASE && !isLocalHost()) {
                    setSamples(staticSamples.samples);
                }
            } catch {
                setModelInfo(staticModelInfo);
                if (!API_BASE && !isLocalHost()) {
                    enableStaticShowcase();
                } else {
                    setErrorMsg("Unable to reach NeuroScan backend API. Ensure Flask is running.");
                }
            } finally {
                setModelLoading(false);
            }
        }
        bootstrap();
        fetchHistory();
    }, [fetchHistory]);

    useEffect(() => {
        if (!predicting) return undefined;
        setPipelineStage(0);
        const id = setInterval(() => {
            setPipelineStage((prev) => (prev < PIPELINE_STEPS.length - 1 ? prev + 1 : prev));
        }, 220);
        return () => clearInterval(id);
    }, [predicting]);

    useEffect(() => {
        return () => {
            if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
        };
    }, [localPreviewUrl]);

    const stageFile = useCallback((file, sourceLabel = null) => {
        setErrorMsg("");
        setResult(null);
        if (!sourceLabel) setActiveSample(null);
        if (!file) return;

        const extOk = /\.(jpe?g|png)$/i.test(file.name);
        if (!ALLOWED_TYPES.has(file.type) && !extOk) {
            setErrorMsg("Unsupported file format. Please upload a .jpg, .jpeg, or .png MRI scan.");
            return;
        }
        if (file.size > MAX_BYTES) {
            setErrorMsg("File exceeds 10 MB limit.");
            return;
        }

        const seq = ++previewSeqRef.current;
        const objUrl = URL.createObjectURL(file);
        const img = new window.Image();
        img.onload = () => {
            if (previewSeqRef.current !== seq) return;
            setLocalMeta({
                name: sourceLabel || file.name,
                sizeKb: (file.size / 1024).toFixed(1),
                dimensions: `${img.naturalWidth} × ${img.naturalHeight}`,
            });
        };
        img.onerror = () => {
            if (previewSeqRef.current !== seq) return;
            setLocalMeta({
                name: sourceLabel || file.name,
                sizeKb: (file.size / 1024).toFixed(1),
                dimensions: "Unreadable preview",
            });
        };
        img.src = objUrl;

        setLocalPreviewUrl((prev) => {
            if (prev && prev.startsWith("blob:")) URL.revokeObjectURL(prev);
            return objUrl;
        });
        setSelectedFile(file);
    }, []);

    const runInference = useCallback(
        async (fileToRun, method = camMethod, layer = camLayer, skipHistory = false) => {
            const target = fileToRun || selectedFile;
            if (!target) return;
            const reqSeq = ++predictSeqRef.current;
            if (skipHistory) {
                setCamLoading(true);
            } else {
                setPredicting(true);
            }
            setErrorMsg("");
            try {
                const formData = new FormData();
                formData.append("file", target);
                formData.append("cam_method", method);
                formData.append("cam_layer", layer);
                if (skipHistory) formData.append("skip_history", "1");
                const res = await fetch(apiUrl("/api/predict"), {
                    method: "POST",
                    body: formData,
                });
                const isJson = (res.headers.get("content-type") || "").toLowerCase().includes("application/json");
                const data = isJson ? await res.json() : {};
                if (predictSeqRef.current !== reqSeq) return;
                if (!res.ok || !isJson) {
                    setErrorMsg(data.error || "Inference API unavailable. Ensure backend URL is configured.");
                    return;
                }
                setResult(data);
                if (!skipHistory) fetchHistory();
            } catch {
                if (predictSeqRef.current !== reqSeq) return;
                setErrorMsg("Network error while communicating with inference API.");
            } finally {
                if (predictSeqRef.current === reqSeq) {
                    setPredicting(false);
                    setCamLoading(false);
                }
            }
        },
        [selectedFile, fetchHistory, camMethod, camLayer]
    );

    const handleCamChange = useCallback(
        (nextMethod, nextLayer) => {
            setCamMethod(nextMethod);
            setCamLayer(nextLayer);
            const variantKey = `${nextMethod}_${nextLayer}`;
            if (!health?.model_loaded && activeSample && staticSamples.predictions?.[activeSample]) {
                const base = staticSamples.predictions[activeSample];
                const variant = base.variants?.[variantKey];
                if (variant) {
                    setResult((prev) =>
                        prev
                            ? {
                                  ...prev,
                                  cam_method: nextMethod,
                                  cam_layer: nextLayer,
                                  cam_grid_size: nextLayer === "layer3" ? "14x14" : "7x7",
                                  gradcam_overlay_b64: variant.gradcam_overlay_b64,
                              }
                            : prev
                    );
                }
                return;
            }
            if (selectedFile && health?.model_loaded) {
                runInference(selectedFile, nextMethod, nextLayer, true);
            }
        },
        [health, activeSample, selectedFile, runInference]
    );

    const handleSampleClick = async (sample) => {
        const sampleSeq = ++predictSeqRef.current;
        setActiveSample(sample.filename);
        setErrorMsg("");

        if (!health?.model_loaded && staticSamples.predictions?.[sample.filename]) {
            previewSeqRef.current += 1;
            setSelectedFile(null);
            setLocalMeta({
                name: `${sample.label} (${sample.sample_id})`,
                sizeKb: String(sample.size_kb ?? "—"),
                dimensions: sample.dimensions || "224 × 224",
            });
            setLocalPreviewUrl((prev) => {
                if (prev && prev.startsWith("blob:")) URL.revokeObjectURL(prev);
                return sample.url;
            });
            const base = staticSamples.predictions[sample.filename];
            const variantKey = `${camMethod}_${camLayer}`;
            const variant = base.variants?.[variantKey];
            setResult({
                ...base,
                cam_method: camMethod,
                cam_layer: camLayer,
                cam_grid_size: camLayer === "layer3" ? "14x14" : "7x7",
                gradcam_overlay_b64: variant?.gradcam_overlay_b64 || base.gradcam_overlay_b64,
            });
            return;
        }

        try {
            const res = await fetch(apiUrl(sample.url));
            if (!res.ok) throw new Error("Failed to load sample");
            const blob = await res.blob();
            if (predictSeqRef.current !== sampleSeq) return;
            const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
            stageFile(file, `${sample.label} (${sample.sample_id})`);
            await runInference(file, camMethod, camLayer, false);
        } catch {
            if (predictSeqRef.current !== sampleSeq) return;
            setErrorMsg(`Could not load sample scan ${sample.filename}.`);
        }
    };

    const handleDeleteHistory = async (id) => {
        try {
            const res = await fetch(apiUrl(`/api/history/${id}`), { method: "DELETE" });
            if (res.ok) {
                setHistoryItems((prev) => prev.filter((item) => item.id !== id));
            }
        } catch {
            // ignore
        }
    };

    const handleReset = () => {
        previewSeqRef.current += 1;
        predictSeqRef.current += 1;
        setActiveSample(null);
        setPredicting(false);
        setSelectedFile(null);
        setLocalMeta(null);
        setResult(null);
        setErrorMsg("");
        if (localPreviewUrl && localPreviewUrl.startsWith("blob:")) URL.revokeObjectURL(localPreviewUrl);
        setLocalPreviewUrl(null);
        if (fileInputRef.current) fileInputRef.current.value = "";
    };

    const sortedProbs = result
        ? Object.entries(result.probabilities).sort((a, b) => b[1] - a[1])
        : [];

    return (
        <div className="app-shell">
            <div className="ambient-glow" aria-hidden="true" />

            <div className="disclaimer-strip" role="note">
                <ShieldAlert size={14} aria-hidden="true" />
                <span>
                    <strong>Educational &amp; Research Prototype</strong> — Trained on BRISC 2025 T1-CE MRI
                    slices. Not clinically validated and not for medical diagnosis.
                </span>
            </div>

            <header className="top-header">
                <div className="brand-group">
                    <div className="brand-icon" aria-hidden="true">
                        <Brain size={22} />
                    </div>
                    <div>
                        <div className="brand-row">
                            <h1>NeuroScan AI</h1>
                            <span className="version-tag">ResNet18 · Calibrated</span>
                        </div>
                        <p className="brand-tagline">
                            Calibrated Brain Tumor MRI Classifier &amp; Grad-CAM Workbench
                        </p>
                    </div>
                </div>

                <nav className="nav-tabs" aria-label="Primary workspace navigation">
                    <button
                        type="button"
                        className={`nav-tab ${activeTab === "workbench" ? "active" : ""}`}
                        onClick={() => setActiveTab("workbench")}
                    >
                        <Activity size={16} aria-hidden="true" />
                        Analysis Workbench
                    </button>
                    <button
                        type="button"
                        className={`nav-tab ${activeTab === "transparency" ? "active" : ""}`}
                        onClick={() => setActiveTab("transparency")}
                    >
                        <Cpu size={16} aria-hidden="true" />
                        Model &amp; Calibration
                    </button>
                    <button
                        type="button"
                        className={`nav-tab ${activeTab === "history" ? "active" : ""}`}
                        onClick={() => setActiveTab("history")}
                    >
                        <History size={16} aria-hidden="true" />
                        History ({historyItems.length})
                    </button>
                </nav>

                <div className="health-pill" aria-live="polite">
                    <span
                        className={`status-dot ${health?.model_loaded ? "online" : "offline"}`}
                        aria-hidden="true"
                    />
                    <span>
                        {health?.model_loaded
                            ? `${health.device.toUpperCase()} Inference Ready`
                            : modelLoading
                                ? "Connecting API..."
                                : showcaseMode
                                    ? "Verified Showcase Mode"
                                    : "API Offline"}
                    </span>
                </div>
            </header>

            <main className="main-container">
                {activeTab === "workbench" && (
                    <div className="workbench-grid">
                        <aside className="upload-column">
                            <section className="card">
                                <div className="card-header-row">
                                    <h2 className="section-title">
                                        <Upload size={18} aria-hidden="true" />
                                        MRI Input Scan
                                    </h2>
                                    {selectedFile && (
                                        <button type="button" className="text-btn" onClick={handleReset}>
                                            <RotateCcw size={13} aria-hidden="true" />
                                            Reset
                                        </button>
                                    )}
                                </div>

                                <div
                                    role="button"
                                    tabIndex={0}
                                    aria-label="Upload brain MRI image via click or drag and drop"
                                    className={`dropzone ${dragOver ? "drag-over" : ""} ${localPreviewUrl ? "has-preview" : ""
                                        }`}
                                    onClick={() => fileInputRef.current?.click()}
                                    onKeyDown={(e) => {
                                        if (e.key === "Enter" || e.key === " ") {
                                            e.preventDefault();
                                            fileInputRef.current?.click();
                                        }
                                    }}
                                    onDragOver={(e) => {
                                        e.preventDefault();
                                        setDragOver(true);
                                    }}
                                    onDragLeave={() => setDragOver(false)}
                                    onDrop={(e) => {
                                        e.preventDefault();
                                        setDragOver(false);
                                        const file = e.dataTransfer.files?.[0];
                                        if (file) stageFile(file);
                                    }}
                                >
                                    <input
                                        ref={fileInputRef}
                                        type="file"
                                        accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                                        className="sr-only"
                                        onChange={(e) => {
                                            const f = e.target.files?.[0];
                                            if (f) stageFile(f);
                                        }}
                                    />
                                    {localPreviewUrl ? (
                                        <div className="preview-wrap">
                                            <img src={localPreviewUrl} alt="Selected MRI scan preview" />
                                            <div className="preview-overlay-tag">Click or drop to replace</div>
                                        </div>
                                    ) : (
                                        <div className="dropzone-empty">
                                            <FileImage size={34} className="drop-icon" aria-hidden="true" />
                                            <p className="drop-primary">Drop T1-weighted MRI slice here</p>
                                            <p className="drop-secondary">or click to browse · JPG / PNG · max 10 MB</p>
                                        </div>
                                    )}
                                </div>

                                {localMeta && (
                                    <div className="file-meta-grid">
                                        <div>
                                            <span>Source</span>
                                            <strong title={localMeta.name}>{localMeta.name}</strong>
                                        </div>
                                        <div>
                                            <span>Resolution</span>
                                            <strong className="mono">{localMeta.dimensions}</strong>
                                        </div>
                                        <div>
                                            <span>Size</span>
                                            <strong className="mono">{localMeta.sizeKb} KB</strong>
                                        </div>
                                    </div>
                                )}

                                {showcaseMode && !health?.model_loaded && (
                                    <div className="info-callout subtle" role="status">
                                        <Info size={15} aria-hidden="true" />
                                        <span>
                                            <strong>Interactive Showcase Mode:</strong> Select any BRISC test sample below to explore pre-computed ResNet18 predictions and Grad-CAM overlays. Custom MRI uploads require the Docker/Flask inference backend.
                                        </span>
                                    </div>
                                )}

                                {errorMsg && (
                                    <div className="error-banner" role="alert">
                                        <AlertTriangle size={16} aria-hidden="true" />
                                        <span>{errorMsg}</span>
                                    </div>
                                )}

                                <button
                                    type="button"
                                    className={`btn btn-primary btn-full ${
                                        !selectedFile && !(showcaseMode && !health?.model_loaded) ? "needs-file" : ""
                                    }`}
                                    disabled={predicting || (showcaseMode && !health?.model_loaded)}
                                    onClick={() => {
                                        if (!selectedFile) {
                                            setErrorMsg("");
                                            fileInputRef.current?.click();
                                            return;
                                        }
                                        runInference();
                                    }}
                                >
                                    {predicting ? (
                                        <>
                                            <Loader2 size={17} className="spin" aria-hidden="true" />
                                            Processing MRI Pipeline...
                                        </>
                                    ) : showcaseMode && !health?.model_loaded ? (
                                        <>
                                            <Info size={17} aria-hidden="true" />
                                            Select a Sample Below (Backend Required for Uploads)
                                        </>
                                    ) : !selectedFile ? (
                                        <>
                                            <Upload size={17} aria-hidden="true" />
                                            Upload MRI Scan to Analyze
                                        </>
                                    ) : (
                                        <>
                                            <Sparkles size={17} aria-hidden="true" />
                                            Analyze MRI Scan
                                        </>
                                    )}
                                </button>
                            </section>

                            <section className="card">
                                <h3 className="card-title">Quick-Load BRISC Test Samples</h3>
                                <p className="card-subtitle">
                                    One-click canonical test scans to verify classification and Grad-CAM output.
                                </p>
                                <div className="sample-grid">
                                    {samples.map((s) => (
                                        <button
                                            key={s.filename}
                                            type="button"
                                            className={`sample-btn ${activeSample === s.filename ? "active" : ""}`}
                                            aria-pressed={activeSample === s.filename}
                                            disabled={predicting}
                                            onClick={() => handleSampleClick(s)}
                                        >
                                            <span className="sample-label">{s.label}</span>
                                            <span className="sample-meta mono">{s.plane}</span>
                                        </button>
                                    ))}
                                </div>
                            </section>
                        </aside>

                        <section className="results-column" aria-live="polite">
                            {predicting && (
                                <div className="card pipeline-card">
                                    <div className="pipeline-head">
                                        <Loader2 size={22} className="spin accent-text" aria-hidden="true" />
                                        <div>
                                            <h3>Executing MRI Inference Pipeline</h3>
                                            <p className="card-subtitle">
                                                Running in-memory preprocessing, calibrated ResNet18 forward pass &amp;
                                                Grad-CAM
                                            </p>
                                        </div>
                                    </div>
                                    <ol className="pipeline-steps">
                                        {PIPELINE_STEPS.map((step, idx) => {
                                            const state =
                                                idx < pipelineStage ? "done" : idx === pipelineStage ? "active" : "pending";
                                            return (
                                                <li key={step} className={`pipeline-step ${state}`}>
                                                    <span className="step-num mono">0{idx + 1}</span>
                                                    <span>{step}</span>
                                                </li>
                                            );
                                        })}
                                    </ol>
                                </div>
                            )}

                            {!predicting && !result && (
                                <div className="card empty-results">
                                    <Brain size={40} className="accent-text" aria-hidden="true" />
                                    <h2>Ready for MRI Inference</h2>
                                    <p>
                                        Upload an axial, coronal, or sagittal T1-CE MRI slice on the left—or select a
                                        BRISC test sample—to inspect calibrated 4-class probabilities and interactive
                                        Grad-CAM saliency.
                                    </p>
                                    <div className="spec-badges">
                                        <span>4 Classes: Glioma · Meningioma · Pituitary · No Tumor</span>
                                        <span>
                                            Canonical Test Acc:{" "}
                                            {modelInfo?.evaluation?.test_metrics?.accuracy
                                                ? `${(modelInfo.evaluation.test_metrics.accuracy * 100).toFixed(2)}%`
                                                : "98.87%"}
                                        </span>
                                        <span>In-Memory Processing (No Image Retention)</span>
                                    </div>
                                </div>
                            )}

                            {!predicting && result && (
                                <div className="results-stack">
                                    <section className="card result-hero">
                                        <div className="result-top-row">
                                            <div>
                                                <span className="eyebrow">Primary Classification</span>
                                                <h2 className="prediction-title">
                                                    {CLASS_DISPLAY[result.predicted_class] || result.predicted_class}
                                                </h2>
                                            </div>
                                            <div className="confidence-box">
                                                <span className="eyebrow">Calibrated Confidence</span>
                                                <strong className="confidence-num mono">
                                                    {(result.confidence * 100).toFixed(2)}%
                                                </strong>
                                                <span
                                                    className={`tier-badge ${result.is_uncertain
                                                        ? "low"
                                                        : result.confidence < 0.9
                                                            ? "mid"
                                                            : "high"
                                                        }`}
                                                >
                                                    {result.is_uncertain ? (
                                                        <AlertTriangle size={13} aria-hidden="true" />
                                                    ) : (
                                                        <CheckCircle2 size={13} aria-hidden="true" />
                                                    )}
                                                    {result.confidence_tier}
                                                </span>
                                            </div>
                                        </div>

                                        {result.is_ood_suspect && result.ood_reasons?.length > 0 && (
                                            <div className="ood-banner" role="alert">
                                                <ShieldAlert size={16} aria-hidden="true" />
                                                <div>
                                                    <strong>Out-of-Distribution / Input Warning</strong>
                                                    <ul>
                                                        {result.ood_reasons.map((reason) => (
                                                            <li key={reason}>{reason}</li>
                                                        ))}
                                                    </ul>
                                                </div>
                                            </div>
                                        )}

                                        {(result.is_uncertain || result.confidence < 0.9) && (
                                            <div className="warn-callout" role="status">
                                                <AlertTriangle size={16} aria-hidden="true" />
                                                <span>
                                                    Confidence is below 90% (calibrated floor:{" "}
                                                    {(result.uncertainty_threshold * 100).toFixed(1)}%). Treat softmax output
                                                    cautiously, especially for out-of-distribution scans.
                                                </span>
                                            </div>
                                        )}

                                        <div className="prob-list">
                                            {sortedProbs.map(([cls, prob]) => {
                                                const isTop = cls === result.predicted_class;
                                                return (
                                                    <div key={cls} className={`prob-row ${isTop ? "top" : ""}`}>
                                                        <div className="prob-label-row">
                                                            <span>{CLASS_DISPLAY[cls] || cls}</span>
                                                            <span className="mono">{(prob * 100).toFixed(2)}%</span>
                                                        </div>
                                                        <div className="prob-track">
                                                            <div
                                                                className={`prob-fill class-${cls}`}
                                                                style={{ width: `${Math.max(1.5, prob * 100)}%` }}
                                                            />
                                                        </div>
                                                    </div>
                                                );
                                            })}
                                        </div>

                                        <div className="telemetry-strip">
                                            <span>
                                                Latency: <strong className="mono">{result.latency_ms.toFixed(1)} ms</strong>
                                            </span>
                                            <span>
                                                Device: <strong className="mono">{result.device}</strong>
                                            </span>
                                            <span>
                                                Temp: <strong className="mono">T={result.temperature}</strong>
                                            </span>
                                            <span>
                                                Input:{" "}
                                                <strong className="mono">
                                                    {result.input_metadata?.original_size} &rarr; 224×224
                                                </strong>
                                            </span>
                                            <span>
                                                SHA: <strong className="mono">{result.file_sha256_prefix}</strong>
                                            </span>
                                        </div>

                                        <div className="info-callout subtle">
                                            <Info size={14} aria-hidden="true" />
                                            <span>{result.disclaimer}</span>
                                        </div>
                                    </section>

                                    <GradCamViewer
                                        previewB64={result.preview_image_b64}
                                        overlayB64={result.gradcam_overlay_b64}
                                        predictedClass={CLASS_DISPLAY[result.predicted_class] || result.predicted_class}
                                        camMethod={result.cam_method || camMethod}
                                        camLayer={result.cam_layer || camLayer}
                                        camGridSize={result.cam_grid_size || (camLayer === "layer3" ? "14x14" : "7x7")}
                                        camLoading={camLoading}
                                        onCamChange={handleCamChange}
                                        result={result}
                                    />
                                </div>
                            )}
                        </section>
                    </div>
                )}

                {activeTab === "transparency" && (
                    <ModelTransparency modelInfo={modelInfo} loading={modelLoading} />
                )}

                {activeTab === "history" && (
                    <HistoryPanel
                        items={historyItems}
                        loading={historyLoading}
                        onRefresh={fetchHistory}
                        onDelete={handleDeleteHistory}
                    />
                )}
            </main>
        </div>
    );
}

