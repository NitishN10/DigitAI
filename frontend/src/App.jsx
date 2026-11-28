import { Routes, Route } from 'react-router-dom';
import HomePage from './pages/HomePage';
import PredictPage from './pages/PredictPage';
import AnalyticsPage from './pages/AnalyticsPage';
import StagePlaceholderPage from './pages/StagePlaceholderPage';

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<HomePage />} />
      <Route path="/predict" element={<PredictPage />} />
      <Route path="/analytics" element={<AnalyticsPage />} />
      <Route
        path="/about"
        element={
          <StagePlaceholderPage
            stage="Stage 1"
            title="About DigitAI"
            description="DigitAI is an MNIST handwritten digit recognition system powered by TensorFlow/Keras CNN and FastAPI."
          />
        }
      />
      <Route
        path="/how-it-works"
        element={
          <StagePlaceholderPage
            stage="Stage 1"
            title="How It Works"
            description="28x28 grayscale digit inputs pass through convolutional feature maps and dense layers to classify digits 0-9."
          />
        }
      />
    </Routes>
  );
}
