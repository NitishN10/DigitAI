import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import Navbar from '../components/Navbar';
import { fetchAnalytics } from '../services/api';
import '../styles/homepage.css';
import '../styles/info-pages.css';

export default function AboutPage() {
  const [summary, setSummary] = useState(null);

  useEffect(() => {
    let mounted = true;
    fetchAnalytics().then((data) => {
      if (mounted && data?.summary) {
        setSummary(data.summary);
      }
    });
    return () => {
      mounted = false;
    };
  }, []);

  const specs = [
    { label: 'FRONTEND', value: 'React + Vite', detail: 'Custom CSS, HTML5 Canvas, SVG Visualisations' },
    { label: 'BACKEND', value: 'Python + FastAPI', detail: 'Unified Preprocessing, Calibration & OOD API' },
    {
      label: 'ML ENGINE',
      value: 'TensorFlow / Keras',
      detail: `${summary ? summary.total_params.toLocaleString() : '469,098'}-Parameter 4-Conv CNN`,
    },
    { label: 'DATASET', value: 'MNIST (70,000)', detail: '54k Train · 6k Val · 10k Test · 28×28 Grayscale' },
  ];

  return (
    <div className="page-viewport">
      <main className="site-container">
        <Navbar />

        <section className="info-shell">
          <div className="info-header">
            <div className="hero-breadcrumb">
              <span className="breadcrumb-prompt">&gt;</span>
              <span className="breadcrumb-brand">digitai</span>
              <span className="breadcrumb-slash">/</span>
              <span className="breadcrumb-topic">about</span>
            </div>
            <h1 className="info-title">
              Built for real-time <span className="headline-orange">digit recognition.</span>
            </h1>
            <p className="info-lead">
              DigitAI is an end-to-end handwritten digit recognition application combining an
              augmented convolutional neural network trained on MNIST with unified preprocessing,
              temperature calibration, and OOD rejection.
            </p>
          </div>

          <div className="info-grid-2">
            {specs.map((item) => (
              <article key={item.label} className="info-card">
                <span className="stat-label">{item.label}</span>
                <h2 className="info-card-value">{item.value}</h2>
                <p className="info-card-desc">{item.detail}</p>
              </article>
            ))}
          </div>

          <article className="info-card">
            <div className="panel-bar">
              <span className="panel-tag">LIVE MODEL BENCHMARK</span>
              <span className="source-badge">
                {summary ? `${summary.epochs_trained} EPOCHS · T=${summary.temperature}` : 'AWAITING API'}
              </span>
            </div>
            <div className="benchmark-row">
              <div>
                <span className="stat-label">TEST ACCURACY</span>
                <div className="benchmark-num">
                  {summary ? `${(summary.test_accuracy * 100).toFixed(2)}%` : '—'}
                </div>
              </div>
              <div>
                <span className="stat-label">TEST LOSS</span>
                <div className="benchmark-num">
                  {summary ? summary.test_loss.toFixed(4) : '—'}
                </div>
              </div>
              <div>
                <span className="stat-label">MACRO F1</span>
                <div className="benchmark-num">
                  {summary ? summary.macro_f1.toFixed(4) : '—'}
                </div>
              </div>
              <div>
                <span className="stat-label">ECE</span>
                <div className="benchmark-num">
                  {summary?.ece !== undefined ? summary.ece.toFixed(4) : '—'}
                </div>
              </div>
            </div>
          </article>

          <div className="info-actions">
            <Link to="/predict" className="hero-cta-button">
              OPEN PREDICTION &gt;
            </Link>
            <Link to="/analytics" className="secondary-btn">
              VIEW ANALYTICS
            </Link>
          </div>
        </section>
      </main>
    </div>
  );
}
