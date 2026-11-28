import { Link, NavLink } from 'react-router-dom';
import ActiveLogo from './ActiveLogo';

export default function Navbar() {
  return (
    <header className="top-nav-wrapper">
      <nav className="top-nav" aria-label="Main navigation">
        <Link to="/" className="nav-brand">
          <ActiveLogo />
          <span className="nav-brand-name">DigitAI</span>
        </Link>

        <div className="nav-right-group">
          <div className="nav-links-primary">
            <NavLink to="/predict" className="nav-link">
              Models
            </NavLink>
            <NavLink to="/analytics" className="nav-link">
              Analytics
            </NavLink>
          </div>

          <div className="nav-segment">
            <NavLink to="/about" className="nav-link">
              About
            </NavLink>
          </div>

          <div className="nav-segment">
            <NavLink to="/how-it-works" className="nav-link">
              How It Works
            </NavLink>
          </div>
        </div>
      </nav>
    </header>
  );
}
