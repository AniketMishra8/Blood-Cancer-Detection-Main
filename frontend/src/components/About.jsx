export default function About() {
  return (
    <section className="page-enter-active">
      <div className="page-header">
        <h1>About BloodScan AI</h1>
        <p>Optimized Deep Learning Based Model for Blood Cancer Early Detection</p>
      </div>

      <div className="about-grid">
        <div className="card">
          <h3>{'\ud83c\udfaf'} Project Overview</h3>
          <p style={{ color: 'var(--text-secondary)', lineHeight: 1.7, marginBottom: 12, fontSize: '0.9rem' }}>
            BloodScan AI is a major project focused on the early detection of blood cancer (Acute Lymphoblastic Leukemia) using a deep learning-based approach. The system analyzes blood cell microscopy images to classify cells as either normal (HEM) or cancerous (ALL).
          </p>
          <p style={{ color: 'var(--text-secondary)', lineHeight: 1.7, fontSize: '0.9rem' }}>
            Early detection of leukemia is critical for improving patient outcomes. This tool leverages the power of transfer learning with VGG19 architecture to achieve accurate classification of blood cell images.
          </p>
        </div>

        <div className="card">
          <h3>{'\ud83d\udd27'} Technology Stack</h3>
          <div className="tech-grid">
            {[
              { name: 'TensorFlow / Keras', desc: 'Deep Learning Framework' },
              { name: 'VGG19', desc: 'Pre-trained CNN Architecture' },
              { name: 'Flask', desc: 'Backend API Framework' },
              { name: 'React + Vite', desc: 'Frontend SPA Framework' },
              { name: 'OpenCV', desc: 'Image Processing' },
              { name: 'SQLite', desc: 'Database' },
            ].map(t => (
              <div className="tech-item" key={t.name}>
                <strong>{t.name}</strong>
                <small>{t.desc}</small>
              </div>
            ))}
          </div>
        </div>

        <div className="card">
          <h3>{'\ud83d\udcd6'} How It Works</h3>
          <div className="steps-list">
            {[
              { num: 1, title: 'Image Upload', desc: 'Upload a blood cell microscopy image (BMP, JPG, PNG)' },
              { num: 2, title: 'Preprocessing', desc: 'Image is resized to 128x128 and preprocessed with VGG19-specific normalization' },
              { num: 3, title: 'AI Analysis', desc: 'VGG19 model extracts features and classifies the cell' },
              { num: 4, title: 'Results', desc: 'Classification (ALL/HEM) with confidence score is displayed' },
            ].map(s => (
              <div className="step" key={s.num}>
                <span className="step-number">{s.num}</span>
                <div>
                  <strong>{s.title}</strong>
                  <p>{s.desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
