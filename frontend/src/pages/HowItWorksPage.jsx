import { Link } from 'react-router-dom';
import Navbar from '../components/Navbar';
import '../styles/homepage.css';
import '../styles/info-pages.css';

const PIPELINE_STEPS = [
  {
    step: '01',
    tag: 'VALIDATION',
    title: 'Blank, Contrast & Format Screening',
    detail:
      'Rejects empty canvases, low-contrast scans, solid fills, flat lines, and corrupt uploads before any inference runs.',
  },
  {
    step: '02',
    tag: 'PREPROCESS',
    title: 'Unified 28×28 Center-of-Mass Alignment',
    detail:
      'Applies Otsu foreground segmentation, polarity inversion, bounding-box crop, stroke preservation, 20×20 aspect-ratio resize, and center-of-mass padding.',
  },
  {
    step: '03',
    tag: 'FEATURE MAPS',
    title: '4-Layer Conv2D + BatchNorm + MaxPool',
    detail:
      'Dual Conv2D(32) and dual Conv2D(64) blocks trained with rotation, shift, zoom, and stroke-thickness augmentation extract invariant stroke representations.',
  },
  {
    step: '04',
    tag: 'CALIBRATION & OOD',
    title: 'Temperature Scaling & Feature Rejection',
    detail:
      'Calibrates logits with validation temperature T and checks Mahalanobis distance, cosine centroid similarity, energy, and entropy to reject unfamiliar symbols.',
  },
];

const LAYERS = [
  { name: 'digit_input', shape: '28 × 28 × 1', params: '0' },
  { name: 'conv_1a + conv_1b + bn + pool_1', shape: '14 × 14 × 32', params: '9,824' },
  { name: 'conv_2a + conv_2b + bn + pool_2', shape: '7 × 7 × 64', params: '55,936' },
  { name: 'flatten + penultimate (Dense 128 + BN)', shape: '128', params: '402,048' },
  { name: 'logits + digit_probs (Calibrated Softmax)', shape: '10', params: '1,290' },
];

export default function HowItWorksPage() {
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
              <span className="breadcrumb-topic">how it works</span>
            </div>
            <h1 className="info-title">
              From raw stroke to <span className="headline-orange">calibrated prediction.</span>
            </h1>
            <p className="info-lead">
              Both canvas drawings and uploaded images run through the exact same preprocessing,
              augmented CNN inference, and out-of-distribution rejection pipeline.
            </p>
          </div>

          <div className="info-grid-2">
            {PIPELINE_STEPS.map((item) => (
              <article key={item.step} className="info-card">
                <div className="step-head">
                  <span className="step-num">{item.step}</span>
                  <span className="panel-tag">{item.tag}</span>
                </div>
                <h2 className="info-card-value">{item.title}</h2>
                <p className="info-card-desc">{item.detail}</p>
              </article>
            ))}
          </div>

          <article className="info-card">
            <div className="panel-bar">
              <span className="panel-tag">CNN LAYER ARCHITECTURE · 469,098 TOTAL PARAMETERS</span>
            </div>
            <div className="layer-list">
              {LAYERS.map((layer) => (
                <div key={layer.name} className="layer-row">
                  <span className="layer-name">{layer.name}</span>
                  <span className="layer-shape">{layer.shape}</span>
                  <span className="layer-params">{layer.params} params</span>
                </div>
              ))}
            </div>
          </article>

          <div className="info-actions">
            <Link to="/predict" className="hero-cta-button">
              TRY IT LIVE &gt;
            </Link>
            <Link to="/analytics" className="secondary-btn">
              INSPECT HEATMAPS
            </Link>
          </div>
        </section>
      </main>
    </div>
  );
}
