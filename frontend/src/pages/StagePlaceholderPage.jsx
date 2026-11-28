import { Link } from 'react-router-dom';
import Navbar from '../components/Navbar';
import '../styles/homepage.css';

export default function StagePlaceholderPage({ stage, title, description }) {
  return (
    <div className="page-viewport">
      <main className="site-container">
        <Navbar />
        <section className="placeholder-section">
          <div className="hero-breadcrumb">
            <span className="breadcrumb-prompt">&gt;</span>
            <span className="breadcrumb-brand">digitai</span>
            <span className="breadcrumb-slash">/</span>
            <span className="breadcrumb-topic">{stage.toLowerCase()}</span>
          </div>
          <h1 className="placeholder-title">{title}</h1>
          <p className="hero-description">{description}</p>
          <div className="hero-cta-wrap">
            <Link to="/" className="hero-cta-button">
              &lt; BACK TO HOME
            </Link>
          </div>
        </section>
      </main>
    </div>
  );
}
