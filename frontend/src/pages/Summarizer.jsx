import { useNavigate } from 'react-router-dom';
import StudyGenerator from '../components/StudyGenerator';
import { useStudy } from '../context/StudyContext';

function SummaryView({ result }) {
  const navigate = useNavigate();
  const { tools, documents, sendTutorMessage } = useStudy();
  const sourceBook = tools.summarizer?.generatedFrom || tools.summarizer?.selectedFilename || '';

  function openInTutor(sec, action) {
    const useTextbook = Boolean(sourceBook && documents.some((d) => d.filename === sourceBook));
    const label = action === 'simpler' ? 'Explain simpler' : 'Give an example';
    const topicText = sec.heading || sec.explanation?.slice(0, 80) || 'this topic';
    sendTutorMessage(
      action === 'simpler'
        ? `Please explain "${topicText}" more simply.`
        : `Please give a concrete example of "${topicText}".`,
      {
        action,
        retrievalQuery: `${topicText} ${(sec.explanation || '').slice(0, 120)}`.trim(),
        displayMessage: `${label}: ${topicText}`,
        mode: useTextbook ? 'textbook' : 'general',
        filename: useTextbook ? sourceBook : null,
        context: sec.explanation ? [{ role: 'assistant', content: `${sec.heading}: ${sec.explanation}` }] : [],
      }
    );
    navigate('/ai-tutor');
  }

  if (typeof result === 'string') {
    return <pre className="generated-content">{result}</pre>;
  }

  return (
    <div className="summary-view">
      {result.title && <h3 className="summary-title">{result.title}</h3>}
      {result.overview && (
        <div className="summary-section">
          <h4>Overview</h4>
          <p>{result.overview}</p>
        </div>
      )}
      {Array.isArray(result.sections) && result.sections.length > 0 && (
        <div className="summary-section">
          <h4>Detailed Topic Notes</h4>
          <div className="summary-topics">
            {result.sections.map((sec, idx) => (
              <article className="summary-topic-card" key={idx}>
                <div className="summary-topic-head">
                  <strong>{sec.heading}</strong>
                  {sec.page && <span className="summary-page-badge">Page {sec.page}</span>}
                </div>
                <p>{sec.explanation}</p>
                {sec.example_or_syntax && (
                  <pre className="summary-code">{sec.example_or_syntax}</pre>
                )}
                <div className="tutor-followup-actions">
                  <button
                    type="button"
                    className="followup-chip"
                    onClick={() => openInTutor(sec, 'simpler')}
                  >
                    Explain simpler
                  </button>
                  <button
                    type="button"
                    className="followup-chip"
                    onClick={() => openInTutor(sec, 'example')}
                  >
                    Give an example
                  </button>
                </div>
              </article>
            ))}
          </div>
        </div>
      )}
      {Array.isArray(result.key_points) && result.key_points.length > 0 && (
        <div className="summary-section">
          <h4>Key points</h4>
          <ul className="summary-list">
            {result.key_points.map((item, idx) => (
              <li key={idx}>
                <span>{item.point}</span>
                {item.page && <span className="summary-page-badge">Page {item.page}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
      {Array.isArray(result.definitions_and_examples) && result.definitions_and_examples.length > 0 && (
        <div className="summary-section">
          <h4>Important terms &amp; examples</h4>
          <ul className="summary-list">
            {result.definitions_and_examples.map((item, idx) => (
              <li key={idx}>
                <div>
                  <strong>{item.term}:</strong> {item.explanation}
                </div>
                {item.page && <span className="summary-page-badge">Page {item.page}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
      {result.source_reference && (
        <p className="summary-source">
          <strong>Source:</strong> {result.source_reference}
        </p>
      )}
    </div>
  );
}

function Summarizer() {
  return (
    <StudyGenerator
      toolKey="summarizer"
      title="Summarizer"
      description="Turn a textbook chapter or topic into clear, detailed study notes with examples and page references."
      actionLabel="Create summary"
      activity="Book summary created"
      activityKind="study"
      endpoint="/api/study/summary"
      resultTitle="Your summary"
      extraControls={({ toolState, setToolField, controlId }) => (
        <div className="field">
          <label htmlFor={`${controlId}-summary-type`}>Summary format</label>
          <select
            id={`${controlId}-summary-type`}
            value={toolState.summaryType || 'chapter'}
            onChange={(event) => setToolField('summaryType', event.target.value)}
          >
            <option value="chapter">Chapter summary (detailed notes, key points &amp; examples)</option>
            <option value="key_points">Key-point summary (comprehensive bullet points)</option>
          </select>
        </div>
      )}
      renderResult={(result) => <SummaryView result={result} />}
    />
  );
}

export default Summarizer;
