import { useNavigate } from 'react-router-dom';
import Navbar from '../components/Navbar';
import PixelArtwork from '../components/PixelArtwork';
import '../styles/homepage.css';

const STATS = [
  {
    label: 'DATASET',
    value: '70,000',
    description: 'MNIST Images',
  },
  {
    label: 'ALGORITHM',
    value: 'CNN',
    description: 'Convolutional Neural Network',
  },
  {
    label: 'CLASSES',
    value: '10',
    description: 'Digits (0–9)',
  },
  {
    label: 'ANALYTICS',
    value: '4+',
    description: 'Model Visualisations',
  },
];

export default function HomePage() {
  const navigate = useNavigate();

  return (
    <div className="page-viewport">
      <main className="site-container">
        <Navbar />

        <div className="hero-top-spacer" aria-hidden="true" />

        <section className="hero-section">
          <div className="hero-left">
            <div className="hero-breadcrumb">
              <span className="breadcrumb-prompt">&gt;</span>
              <span className="breadcrumb-brand">digitai</span>
              <span className="breadcrumb-slash">/</span>
              <span className="breadcrumb-topic">handwritten recognition</span>
            </div>

            <h1 className="hero-headline">
              <span className="headline-white">Every handwritten digit,</span>
              <span className="headline-orange">recognised by AI.</span>
            </h1>

            <p className="hero-description">
              An intelligent recognition system powered by CNN.
              <br />
              Learning handwritten patterns from thousands of images.
            </p>

            <div className="hero-cta-wrap">
              <button
                type="button"
                className="hero-cta-button"
                onClick={() => navigate('/predict')}
              >
                VIEW MODEL &gt;
              </button>
            </div>

            <div className="hero-stats" aria-label="Project statistics">
              {STATS.map((stat) => (
                <div key={stat.label} className="stat-item">
                  <div className="stat-label">{stat.label}</div>
                  <div className="stat-value">{stat.value}</div>
                  <div className="stat-desc">{stat.description}</div>
                </div>
              ))}
            </div>
          </div>

          <div className="hero-right">
            <PixelArtwork />
          </div>
        </section>
      </main>
    </div>
  );
}
