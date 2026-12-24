import { useEffect, useState } from 'react';
import { listAiModels } from '../api/ai';
import { useStudy } from '../context/StudyContext';

const grades = Array.from({ length: 12 }, (_, idx) => idx + 1);
const languages = ['English', 'Hindi', 'Kannada', 'Tamil', 'Telugu', 'Malayalam'];
const learningStyles = [
  { value: 'balanced', label: 'Balanced explanations' },
  { value: 'simple_examples', label: 'Simple words and everyday examples' },
  { value: 'step_by_step', label: 'Step-by-step points' },
  { value: 'exam_focused', label: 'Exam-focused definitions & facts' },
];

function StudentProfile() {
  const { profile, updateProfile } = useStudy();
  const [customPrefs, setCustomPrefs] = useState(profile.customPreferences || '');
  const [statusMessage, setStatusMessage] = useState('');
  const [modelInfo, setModelInfo] = useState({ available: true, defaultModel: 'llama3.2:latest', models: [] });

  useEffect(() => {
    setCustomPrefs(profile.customPreferences || '');
  }, [profile.customPreferences]);

  useEffect(() => {
    listAiModels()
      .then((res) => setModelInfo(res))
      .catch(() => {});
  }, []);

  function handleChange(field, value) {
    updateProfile({ [field]: value });
    setStatusMessage('Student profile saved on this device.');
  }

  function savePreferences(event) {
    event.preventDefault();
    updateProfile({ customPreferences: customPrefs.trim() });
    setStatusMessage('Student profile and learning preferences saved.');
  }

  const availableModels = (modelInfo.models || []).filter(
    (m) => !m.name.toLowerCase().includes('embed')
  );

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Personalized learning</p>
        <h1>Student Profile</h1>
        <p>
          Tell Vidhya your class, preferred language, and learning preferences. Every AI Tutor answer,
          summary, quiz, and flashcard deck adapts to your grade level and preferred language.
        </p>
      </header>

      <form className="panel settings-panel" onSubmit={savePreferences}>
        <h2 className="panel-title">Your learning details</h2>
        <p className="panel-copy">Saved locally on this computer and synced across all study tools.</p>

        <div className="field" style={{ marginTop: '16px' }}>
          <label htmlFor="student-grade">Class / Grade</label>
          <select
            id="student-grade"
            value={profile.grade}
            onChange={(event) => handleChange('grade', Number(event.target.value))}
          >
            {grades.map((grade) => (
              <option key={grade} value={grade}>
                Class {grade}
              </option>
            ))}
          </select>
          <small>
            Primary classes (1–5) get simpler words and everyday examples; higher classes (6–12) get deeper scientific detail.
          </small>
        </div>

        <div className="field">
          <label htmlFor="profile-language">Preferred language</label>
          <select
            id="profile-language"
            value={profile.language}
            onChange={(event) => handleChange('language', event.target.value)}
          >
            {languages.map((lang) => (
              <option key={lang} value={lang}>
                {lang}
              </option>
            ))}
          </select>
        </div>

        <div className="field">
          <label htmlFor="learning-style">Learning style</label>
          <select
            id="learning-style"
            value={profile.learningStyle}
            onChange={(event) => handleChange('learningStyle', event.target.value)}
          >
            {learningStyles.map((style) => (
              <option key={style.value} value={style.value}>
                {style.label}
              </option>
            ))}
          </select>
        </div>

        {availableModels.length > 0 && (
          <div className="field">
            <label htmlFor="local-llm-model">Local Ollama model</label>
            <select
              id="local-llm-model"
              value={profile.model || ''}
              onChange={(event) => handleChange('model', event.target.value)}
            >
              <option value="">Default ({modelInfo.defaultModel || 'llama3.2:latest'})</option>
              {availableModels.map((m) => (
                <option key={m.name} value={m.name}>
                  {m.name} ({(m.size / (1024 ** 3)).toFixed(1)} GB)
                </option>
              ))}
            </select>
            <small>
              Choose which downloaded Ollama model answers locally (llama3.2:latest gives highest textbook accuracy; gemma2:2b runs ~1.8× faster with ~490 MB less RAM on 4–8 GB laptops).
            </small>
          </div>
        )}

        <div className="field">
          <label htmlFor="custom-preferences">Optional learning preferences</label>
          <input
            id="custom-preferences"
            type="text"
            placeholder="e.g., Explain difficult words in brackets, give 1 daily-life example"
            value={customPrefs}
            onChange={(event) => setCustomPrefs(event.target.value)}
          />
          <small>Optional notes sent to the local AI tutor and study tools.</small>
        </div>

        <button className="button" type="submit">
          Save profile
        </button>

        {statusMessage && (
          <p className="status-message" role="status">
            {statusMessage} (Active: Class {profile.grade} · {profile.language})
          </p>
        )}
      </form>
    </div>
  );
}

export default StudentProfile;
