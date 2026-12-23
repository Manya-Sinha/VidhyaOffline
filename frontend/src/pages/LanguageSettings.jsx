import { useState } from 'react';
import { useStudy } from '../context/StudyContext';

const languages = ['English', 'Hindi', 'Kannada', 'Tamil', 'Telugu', 'Malayalam'];

function LanguageSettings() {
  const { profile, updateProfile } = useStudy();
  const [message, setMessage] = useState('');

  function updateLanguage(event) {
    const nextLanguage = event.target.value;
    updateProfile({ language: nextLanguage });
    setMessage(`AI replies will use ${nextLanguage}.`);
  }

  return (
    <div className="page">
      <header className="page-header">
        <p className="eyebrow">Make it yours</p>
        <h1>Language Settings</h1>
        <p>Choose the language you prefer for AI Tutor answers, summaries, quizzes, and flashcards.</p>
      </header>
      <section className="panel settings-panel">
        <div className="field">
          <label htmlFor="study-language">Preferred study language</label>
          <select id="study-language" value={profile.language} onChange={updateLanguage}>
            {languages.map((option) => <option key={option}>{option}</option>)}
          </select>
          <small>Your choice is saved in your Student Profile and used for new AI-generated study content.</small>
        </div>
        {message && <p className="status-message" role="status">{message}</p>}
      </section>
    </div>
  );
}

export default LanguageSettings;
