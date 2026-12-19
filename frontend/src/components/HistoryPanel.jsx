import React from "react";
import { History, RefreshCw, Trash2, ShieldCheck, AlertTriangle } from "lucide-react";

const CLASS_LABELS = {
    glioma: "Glioma",
    meningioma: "Meningioma",
    pituitary: "Pituitary Tumor",
    no_tumor: "No Tumor",
};

export default function HistoryPanel({ items, loading, onRefresh, onDelete }) {
    return (
        <section className="card history-section" aria-label="Session Scan History">
            <div className="card-header-row">
                <div>
                    <h2 className="section-title">
                        <History size={20} aria-hidden="true" />
                        Anonymized Inference History
                    </h2>
                    <p className="card-subtitle">
                        Metadata-only audit log stored locally in SQLite. Raw MRI uploads are processed in memory
                        and discarded immediately.
                    </p>
                </div>
                <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={onRefresh}
                    disabled={loading}
                >
                    <RefreshCw size={15} className={loading ? "spin" : ""} aria-hidden="true" />
                    Refresh
                </button>
            </div>

            <div className="privacy-pill">
                <ShieldCheck size={15} aria-hidden="true" />
                <span>Zero raw MRI images or patient identifiers are persisted in this database.</span>
            </div>

            {items.length === 0 ? (
                <div className="empty-state">
                    <p>No inference records yet. Run an MRI analysis or sample scan to populate the log.</p>
                </div>
            ) : (
                <div className="table-scroll">
                    <table className="data-table">
                        <thead>
                            <tr>
                                <th>ID</th>
                                <th>UTC Timestamp</th>
                                <th>SHA-256 Prefix</th>
                                <th>Predicted Class</th>
                                <th>Calibrated Conf.</th>
                                <th>Status</th>
                                <th>Latency</th>
                                <th>Model</th>
                                <th aria-label="Actions" />
                            </tr>
                        </thead>
                        <tbody>
                            {items.map((item) => (
                                <tr key={item.id}>
                                    <td className="mono">#{item.id}</td>
                                    <td className="mono">{new Date(item.created_at).toLocaleString()}</td>
                                    <td className="mono">{item.file_sha256_prefix}</td>
                                    <td>
                                        <span className={`class-chip class-${item.predicted_class}`}>
                                            {CLASS_LABELS[item.predicted_class] || item.predicted_class}
                                        </span>
                                    </td>
                                    <td className="mono">{(item.confidence * 100).toFixed(2)}%</td>
                                    <td>
                                        {item.is_uncertain ? (
                                            <span className="status-badge warn">
                                                <AlertTriangle size={12} aria-hidden="true" />
                                                Uncertain
                                            </span>
                                        ) : (
                                            <span className="status-badge ok">Above Floor</span>
                                        )}
                                    </td>
                                    <td className="mono">{item.latency_ms.toFixed(1)} ms</td>
                                    <td className="mono">{item.model_arch}</td>
                                    <td>
                                        <button
                                            type="button"
                                            className="icon-btn danger"
                                            onClick={() => onDelete(item.id)}
                                            aria-label={`Delete history record ${item.id}`}
                                            title="Delete record"
                                        >
                                            <Trash2 size={14} aria-hidden="true" />
                                        </button>
                                    </td>
                                </tr>
                            ))}
                        </tbody>
                    </table>
                </div>
            )}
        </section>
    );
}

