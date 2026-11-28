import { useEffect, useState } from 'react';
import Navbar from '../components/Navbar';
import {
  AccuracyChart,
  ActivationHeatmapChart,
  ConfusionMatrixChart,
  LossChart,
} from '../components/AnalyticsCharts';
import { fetchAnalytics } from '../services/api';
import '../styles/homepage.css';
import '../styles/analytics.css';

export default function AnalyticsPage() {
  const [analytics, setAnalytics] = useState(null);
  const [loadError, setLoadError] = useState(false);

  useEffect(() => {
    let mounted = true;
    fetchAnalytics().then((data) => {
      if (!mounted) return;
      if (data) {
        setAnalytics(data);
        setLoadError(false);
      } else {
        setLoadError(true);
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  const summary = analytics?.summary;

  return (
    <div className="page-viewport">
      <main className="site-container">
        <Navbar />

        <section className="analytics-shell">
          <div className="analytics-header">
            <div>
              <div className="hero-breadcrumb">
                <span className="breadcrumb-prompt">&gt;</span>
                <span className="breadcrumb-brand">digitai</span>
                <span className="breadcrumb-slash">/</span>
                <span className="breadcrumb-topic">model analytics</span>
              </div>
              <h1 className="analytics-title">
                CNN evaluation &amp; <span className="headline-orange">visualisations.</span>
              </h1>
            </div>

            <span className={`source-badge ${loadError ? 'is-warn' : ''}`}>
              {loadError
                ? 'BACKEND OFFLINE'
                : analytics
                  ? 'CNN LIVE ARTIFACTS'
                  : 'LOADING ARTIFACTS...'}
            </span>
          </div>

          {loadError && (
            <article className="analytics-panel">
              <div className="panel-bar">
                <span className="panel-tag">ANALYTICS UNAVAILABLE</span>
              </div>
              <p className="predict-subtitle is-warning">
                Unable to load live evaluation artifacts from FastAPI (/api/analytics). Start the
                backend server to display real metrics from the saved CNN model.
              </p>
            </article>
          )}

          {analytics && summary && (
            <>
              {/* Summary KPI Strip */}
              <div className="analytics-kpi-grid">
                <div className="kpi-card">
                  <span className="stat-label">TEST ACCURACY</span>
                  <span className="kpi-value">{(summary.test_accuracy * 100).toFixed(2)}%</span>
                  <span className="stat-desc">
                    {summary.test_samples.toLocaleString()} MNIST Test Samples
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="stat-label">TEST LOSS · ECE</span>
                  <span className="kpi-value">{summary.test_loss.toFixed(4)}</span>
                  <span className="stat-desc">
                    ECE {summary.ece !== undefined ? summary.ece.toFixed(4) : '—'} (T=
                    {summary.temperature ?? 1.0})
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="stat-label">MACRO F1-SCORE</span>
                  <span className="kpi-value">{summary.macro_f1.toFixed(4)}</span>
                  <span className="stat-desc">
                    P {summary.macro_precision?.toFixed(4) ?? '—'} · R{' '}
                    {summary.macro_recall?.toFixed(4) ?? '—'}
                  </span>
                </div>
                <div className="kpi-card">
                  <span className="stat-label">CNN PARAMETERS</span>
                  <span className="kpi-value">{summary.total_params.toLocaleString()}</span>
                  <span className="stat-desc">{summary.epochs_trained} Augmented Epochs</span>
                </div>
              </div>

              {/* Row 1: Accuracy & Loss Curves */}
              <div className="analytics-two-col">
                <article className="analytics-panel">
                  <div className="panel-bar">
                    <span className="panel-tag">01 · TRAINING VS VALIDATION ACCURACY</span>
                  </div>
                  <AccuracyChart history={analytics.history} />
                </article>

                <article className="analytics-panel">
                  <div className="panel-bar">
                    <span className="panel-tag">02 · TRAINING VS VALIDATION LOSS</span>
                  </div>
                  <LossChart history={analytics.history} />
                </article>
              </div>

              {/* Row 2: Confusion Matrix & Spatial Activation Heatmap */}
              <div className="analytics-two-col">
                <article className="analytics-panel">
                  <div className="panel-bar">
                    <span className="panel-tag">03 · 10×10 CONFUSION MATRIX</span>
                  </div>
                  <ConfusionMatrixChart matrix={analytics.confusion_matrix} />
                </article>

                <article className="analytics-panel">
                  <div className="panel-bar">
                    <span className="panel-tag">04 · LAYER ACTIVATION HEATMAP</span>
                  </div>
                  <ActivationHeatmapChart heatmaps={analytics.heatmaps} />
                </article>
              </div>

              {/* Row 3: Per-Class Evaluation Table */}
              <article className="analytics-panel">
                <div className="panel-bar">
                  <span className="panel-tag">05 · PER-CLASS MODEL EVALUATION (DIGITS 0–9)</span>
                </div>
                <div className="eval-table-wrap">
                  <table className="eval-table">
                    <thead>
                      <tr>
                        <th>CLASS</th>
                        <th>PRECISION</th>
                        <th>RECALL</th>
                        <th>F1-SCORE</th>
                        <th>SUPPORT</th>
                        <th>F1 BAR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {analytics.class_metrics.map((row) => (
                        <tr key={row.digit}>
                          <td className="eval-digit">{row.digit}</td>
                          <td>{(row.precision * 100).toFixed(2)}%</td>
                          <td>{(row.recall * 100).toFixed(2)}%</td>
                          <td>{row.f1.toFixed(4)}</td>
                          <td>{row.support}</td>
                          <td className="eval-bar-cell">
                            <div className="eval-track">
                              <div
                                className="eval-fill"
                                style={{ width: `${(row.f1 * 100).toFixed(1)}%` }}
                              />
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </article>
            </>
          )}
        </section>
      </main>
    </div>
  );
}
