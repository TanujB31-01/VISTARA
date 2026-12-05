
import { useEffect, useMemo, useState } from "react";
import "./index.css";

const API = "https://vistara-3.onrender.com";
const FAMILIES = [
  { id: "F01", name: "Emergency Crash Carts" },
  { id: "F02", name: "Medical Supply Shelves" },
  { id: "F03", name: "Respiratory Equipment" },
  { id: "F04", name: "Wound-care Trays" },
];

const TABS = [
  "Overview",
  "Dataset Explorer",
  "Evaluation Results",
  "Answer Comparison",
  "Question Explorer",
  "Methodology",
];

function getArray(data) {
  if (Array.isArray(data)) return data;

  for (const key of ["results", "questions", "records", "data"]) {
    if (Array.isArray(data?.[key])) return data[key];
  }

  return [];
}

function formatLabel(value = "") {
  return String(value)
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function getRecordImageIds(record) {
  const ids = record?.image_ids ?? record?.image_id ?? [];

  return (Array.isArray(ids) ? ids : [ids]).filter(
    (id) => typeof id === "string"
  );
}

function getImageUrl(id) {
  if (!id || typeof id !== "string") return null;

  const family = id.split("_")[0];

  if (!FAMILIES.some((item) => item.id === family)) return null;

  return `${API}/images/${family}/candidates/${id}.png`;
}

function buildImages() {
  const images = [];

  for (const family of ["F01", "F02", "F03", "F04"]) {
    for (let scene = 1; scene <= 5; scene++) {
      const versions =
        family === "F01" && scene === 1
          ? ["V1", "V2"]
          : ["V0", "V1"];

      for (const version of versions) {
        const id = `${family}_S${String(scene).padStart(2, "0")}_${version}`;

        images.push({
          id,
          family,
          scene,
          version,
          url: getImageUrl(id),
        });
      }
    }
  }

  return images;
}

const ALL_IMAGES = buildImages();

function Metric({ label, value, note }) {
  return (
    <div className="metric-card">
      <span className="metric-label">{label}</span>
      <strong className="metric-value">{value ?? "—"}</strong>
      {note && <span className="metric-note">{note}</span>}
    </div>
  );
}

function SectionTitle({ eyebrow, title, description }) {
  return (
    <div className="section-title">
      <span className="eyebrow">{eyebrow}</span>
      <h2>{title}</h2>
      {description && <p>{description}</p>}
    </div>
  );
}

function AnswerValue({ value }) {
  if (Array.isArray(value)) {
    return (
      <ul className="answer-list">
        {value.map((item, index) => (
          <li key={index}>{formatLabel(String(item))}</li>
        ))}
      </ul>
    );
  }

  if (value && typeof value === "object") {
    return (
      <pre className="answer-json">
        {JSON.stringify(value, null, 2)}
      </pre>
    );
  }

  return (
    <p className="answer-text">
      {String(value ?? "No answer available")}
    </p>
  );
}

function App() {
  const [activeTab, setActiveTab] = useState("Overview");

  const [summary, setSummary] = useState(null);
  const [dataset, setDataset] = useState(null);
  const [questions, setQuestions] = useState([]);
  const [results, setResults] = useState([]);

  const [loading, setLoading] = useState(true);
  const [apiError, setApiError] = useState("");

  const [selectedFamily, setSelectedFamily] = useState("ALL");
  const [imageSearch, setImageSearch] = useState("");
  const [selectedImage, setSelectedImage] = useState(null);

  const [comparisonSearch, setComparisonSearch] = useState("");
  const [comparisonCategory, setComparisonCategory] = useState("ALL");
  const [selectedResultId, setSelectedResultId] = useState("");

  const [questionSearch, setQuestionSearch] = useState("");
  const [selectedQuestion, setSelectedQuestion] = useState(null);

  useEffect(() => {
    async function loadDashboard() {
      setLoading(true);
      setApiError("");

      try {
        const responses = await Promise.all([
          fetch(`${API}/api/summary`),
          fetch(`${API}/api/dataset`),
          fetch(`${API}/api/questions`),
          fetch(`${API}/api/results`),
        ]);

        if (responses.some((response) => !response.ok)) {
          throw new Error("A dashboard API returned an error.");
        }

        const [
          summaryData,
          datasetData,
          questionData,
          resultData,
        ] = await Promise.all(
          responses.map((response) => response.json())
        );

        setSummary(summaryData);
        setDataset(datasetData);
        setQuestions(getArray(questionData));
        setResults(getArray(resultData));
      } catch (error) {
        setApiError(
          `${error.message} Make sure the backend is running at ${API}.`
        );
      } finally {
        setLoading(false);
      }
    }

    loadDashboard();
  }, []);

  const correct = summary?.correct ?? 0;
  const partial = summary?.partial ?? 0;
  const incorrect = summary?.incorrect ?? 0;
  const uncertain = summary?.uncertain ?? 0;
  const manual = summary?.manual_review ?? 0;

  const filteredImages = useMemo(() => {
    return ALL_IMAGES.filter((image) => {
      const familyMatch =
        selectedFamily === "ALL" ||
        image.family === selectedFamily;

      const searchMatch = image.id
        .toLowerCase()
        .includes(imageSearch.toLowerCase().trim());

      return familyMatch && searchMatch;
    });
  }, [selectedFamily, imageSearch]);

  const categories = useMemo(
    () => [...new Set(results.map((item) => item.category).filter(Boolean))],
    [results]
  );

  const filteredResults = useMemo(() => {
    return results.filter((record) => {
      const categoryMatch =
        comparisonCategory === "ALL" ||
        record.category === comparisonCategory;

      const search = comparisonSearch.toLowerCase();

      const searchMatch =
        String(record.question_id || "").toLowerCase().includes(search) ||
        String(record.question || "").toLowerCase().includes(search);

      return categoryMatch && searchMatch;
    });
  }, [results, comparisonCategory, comparisonSearch]);

  const selectedResult = useMemo(() => {
    return (
      filteredResults.find(
        (item) => item.question_id === selectedResultId
      ) ||
      filteredResults[0] ||
      null
    );
  }, [filteredResults, selectedResultId]);

  useEffect(() => {
    if (!filteredResults.length) {
      setSelectedResultId("");
      return;
    }

    if (
      !filteredResults.some(
        (item) => item.question_id === selectedResultId
      )
    ) {
      setSelectedResultId(filteredResults[0].question_id || "");
    }
  }, [filteredResults, selectedResultId]);

  function renderOverview() {
    return (
      <>
        <SectionTitle
          eyebrow="PROJECT OVERVIEW"
          title="Visual reasoning benchmark"
          description="Evaluating multimodal AI understanding of synthetic hospital-equipment scenes."
        />

        <div className="hero-panel">
          <div>
            <span className="hero-tag">INNODATA · TRACK 2</span>
            <h3>VISTARA</h3>
            <p>
              Visual Reasoning Evaluation for Hospital Equipment Readiness
            </p>
            <span className="hero-subtitle">
              A reproducible evaluation of visual recognition, counting,
              spatial reasoning and image comparison.
            </span>
          </div>
          <div className="hero-mark">V</div>
        </div>

        <div className="metrics-grid">
          <Metric
            label="Dataset images"
            value={dataset?.total_images ?? 40}
            note="Four image families"
          />
          <Metric
            label="Total questions"
            value={summary?.total_questions ?? 200}
            note="Six evaluation categories"
          />
          <Metric
            label="Strict accuracy"
            value={`${summary?.strict_accuracy_percentage ?? 32.5}%`}
            note="Correct / all questions"
          />
          <Metric
            label="Weighted automatic accuracy"
            value={`${summary?.weighted_automatic_accuracy_percentage ?? 58.38}%`}
            note="Automatically scored questions"
          />
        </div>

        <div className="content-grid two-columns">
          <div className="panel">
            <span className="eyebrow">MODEL CONFIGURATION</span>
            <h3>Evaluation setup</h3>

            <div className="detail-row">
              <span>Model</span>
              <strong>{summary?.model || "qwen2.5vl:3b"}</strong>
            </div>
            <div className="detail-row">
              <span>Scoring engine</span>
              <strong>{summary?.scoring_engine || "V3.4"}</strong>
            </div>
            <div className="detail-row">
              <span>Model responses</span>
              <strong>{results.length || 200} records</strong>
            </div>
            <div className="detail-row">
              <span>Verified annotations</span>
              <strong>40 / 40</strong>
            </div>
          </div>

          <div className="panel">
            <span className="eyebrow">SCORING OUTCOMES</span>
            <h3>Response distribution</h3>

            {[
              ["Correct", correct, "correct"],
              ["Partial", partial, "partial"],
              ["Incorrect", incorrect, "incorrect"],
              ["Uncertain", uncertain, "uncertain"],
              ["Manual review", manual, "manual"],
            ].map(([label, value, type]) => (
              <div className="distribution-row" key={type}>
                <div className="distribution-label">
                  <span>{label}</span>
                  <strong>{value}</strong>
                </div>
                <div className="bar-track">
                  <div
                    className={`bar-fill ${type}`}
                    style={{ width: `${(value / 200) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="panel">
          <span className="eyebrow">DATASET</span>
          <h3>Four synthetic image families</h3>

          <div className="family-grid">
            {FAMILIES.map((family) => (
              <div className="family-card" key={family.id}>
                <span className="family-id">{family.id}</span>
                <h4>{family.name}</h4>
                <strong>10 images</strong>
              </div>
            ))}
          </div>
        </div>
      </>
    );
  }

  function renderDataset() {
    return (
      <>
        <SectionTitle
          eyebrow="DATASET EXPLORER"
          title="Explore the image collection"
          description="Browse the 40 canonical benchmark images."
        />

        <div className="dataset-summary">
          <div>
            <strong>{dataset?.total_images ?? 40}</strong>
            <span>Canonical images</span>
          </div>
          <div>
            <strong>40</strong>
            <span>Verified annotations</span>
          </div>
          <div>
            <strong>4</strong>
            <span>Image families</span>
          </div>
        </div>

        <div className="gallery-controls">
          <div className="family-filters">
            <button
              className={selectedFamily === "ALL" ? "filter active" : "filter"}
              onClick={() => setSelectedFamily("ALL")}
            >
              All
            </button>

            {FAMILIES.map((family) => (
              <button
                key={family.id}
                className={
                  selectedFamily === family.id
                    ? "filter active"
                    : "filter"
                }
                onClick={() => setSelectedFamily(family.id)}
              >
                {family.id}
              </button>
            ))}
          </div>

          <input
            className="search-input"
            placeholder="Search image ID..."
            value={imageSearch}
            onChange={(event) => setImageSearch(event.target.value)}
          />
        </div>

        {FAMILIES.filter(
          (family) =>
            selectedFamily === "ALL" || family.id === selectedFamily
        ).map((family) => {
          const familyImages = filteredImages.filter(
            (image) => image.family === family.id
          );

          if (!familyImages.length) return null;

          return (
            <div className="gallery-family" key={family.id}>
              <div className="gallery-family-heading">
                <div>
                  <span className="eyebrow">{family.id}</span>
                  <h3>{family.name}</h3>
                </div>
                <span className="image-count">
                  {familyImages.length} images
                </span>
              </div>

              <div className="image-grid">
                {familyImages.map((image) => (
                  <button
                    className="image-card"
                    key={image.id}
                    onClick={() => setSelectedImage(image)}
                  >
                    <div className="image-wrap">
                      <img src={image.url} alt={image.id} loading="lazy" />
                    </div>
                    <div className="image-card-info">
                      <strong>{image.id}</strong>
                      <span>
                        Scene {image.scene} · {image.version}
                      </span>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          );
        })}

        {!filteredImages.length && (
          <div className="empty-state">No images match your search.</div>
        )}
      </>
    );
  }

  function renderResults() {
    const breakdown = summary?.category_breakdown || {};

    return (
      <>
        <SectionTitle
          eyebrow="EVALUATION RESULTS"
          title="Model performance"
          description="Preliminary results from Qwen2.5-VL 3B using scoring engine V3.4."
        />

        <div className="metrics-grid">
          <Metric label="Correct" value={correct} />
          <Metric label="Partial" value={partial} />
          <Metric label="Incorrect" value={incorrect} />
          <Metric label="Manual review" value={manual} />
        </div>

        <div className="panel">
          <h3>Category-wise breakdown</h3>
          <p className="muted">
            Counts below are scoring outcomes, not category accuracy percentages.
          </p>

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Category</th>
                  <th>Correct</th>
                  <th>Partial</th>
                  <th>Incorrect</th>
                  <th>Uncertain</th>
                  <th>Manual</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(breakdown).map(([category, values]) => (
                  <tr key={category}>
                    <td>{formatLabel(category)}</td>
                    <td>{values.correct ?? 0}</td>
                    <td>{values.partial ?? 0}</td>
                    <td>{values.incorrect ?? 0}</td>
                    <td>{values.uncertain ?? 0}</td>
                    <td>{values.manual_review ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="notice">
          <strong>Metric interpretation</strong>
          <p>
            Strict accuracy is 32.50%. Weighted automatic accuracy is
            58.38% across 143 automatically scored questions, with 71.50%
            scoring coverage. Results remain preliminary pending manual
            validation.
          </p>
        </div>
      </>
    );
  }

  function renderAnswerComparison() {
    const record = selectedResult;

    const currentIndex = filteredResults.findIndex(
      (item) => item.question_id === record?.question_id
    );

    return (
      <>
        <SectionTitle
          eyebrow="ANSWER COMPARISON"
          title="Ground truth vs AI response"
          description="Inspect individual model answers, reference answers and VISTARA scoring decisions."
        />

        <div className="comparison-toolbar">
          <input
            className="search-input"
            placeholder="Search question ID or text..."
            value={comparisonSearch}
            onChange={(event) => setComparisonSearch(event.target.value)}
          />

          <select
            className="search-input"
            value={comparisonCategory}
            onChange={(event) =>
              setComparisonCategory(event.target.value)
            }
          >
            <option value="ALL">All categories</option>
            {categories.map((category) => (
              <option key={category} value={category}>
                {formatLabel(category)}
              </option>
            ))}
          </select>
        </div>

        <div className="comparison-layout">
          <aside className="comparison-list">
            <div className="comparison-list-heading">
              <strong>Evaluation records</strong>
              <span>{filteredResults.length} records</span>
            </div>

            {filteredResults.map((item) => (
              <button
                key={item.question_id}
                className={
                  record?.question_id === item.question_id
                    ? "comparison-list-item active"
                    : "comparison-list-item"
                }
                onClick={() => setSelectedResultId(item.question_id)}
              >
                <strong>{item.question_id}</strong>
                <span>{formatLabel(item.category)}</span>
                <small>
                  {formatLabel(
                    item.evaluation?.classification || "Not classified"
                  )}
                </small>
              </button>
            ))}

            {!filteredResults.length && (
              <p className="muted">No matching results found.</p>
            )}
          </aside>

          {record ? (
            <div className="comparison-detail">
              <div className="comparison-question-header">
                <div>
                  <span className="eyebrow">{record.question_id}</span>
                  <h3>{record.question || "Question text unavailable"}</h3>
                  <span className="category-label">
                    {formatLabel(record.category)}
                  </span>
                </div>

                <span
                  className={`result-badge ${
                    record.evaluation?.classification || "unknown"
                  }`}
                >
                  {formatLabel(
                    record.evaluation?.classification || "Unknown"
                  )}
                </span>
              </div>

              <div className="comparison-images">
                {getRecordImageIds(record).map((id, index) => (
                  <div className="comparison-image" key={`${id}-${index}`}>
                    <img
                      src={getImageUrl(id)}
                      alt={id}
                      onError={(event) => {
                        event.currentTarget.style.display = "none";
                      }}
                    />
                    <span>{id}</span>
                  </div>
                ))}
              </div>

              <div className="answer-columns">
                <div className="answer-panel ground-truth">
                  <div className="answer-panel-heading">
                    <span>REFERENCE</span>
                    <strong>Ground truth</strong>
                  </div>
                  <AnswerValue value={record.ground_truth} />
                </div>

                <div className="answer-panel model-answer">
                  <div className="answer-panel-heading">
                    <span>MODEL OUTPUT</span>
                    <strong>Qwen answer</strong>
                  </div>
                  <AnswerValue value={record.model_answer} />
                </div>
              </div>

              <div className="scoring-panel">
                <div className="scoring-heading">
                  <div>
                    <span className="eyebrow">VISTARA SCORING</span>
                    <h3>Evaluation details</h3>
                  </div>

                  <strong className="score-value">
                    {typeof record.evaluation?.score === "number"
                      ? `${(record.evaluation.score * 100).toFixed(2)}%`
                      : "—"}
                  </strong>
                </div>

                <div className="detail-row">
                  <span>Classification</span>
                  <strong>
                    {formatLabel(
                      record.evaluation?.classification || "Unknown"
                    )}
                  </strong>
                </div>

                <div className="detail-row">
                  <span>Review required</span>
                  <strong>
                    {record.evaluation?.review_required ? "Yes" : "No"}
                  </strong>
                </div>

                <div className="detail-row">
                  <span>Model</span>
                  <strong>
                    {record.model_name || summary?.model || "Not specified"}
                  </strong>
                </div>

                {record.evaluation?.review_note && (
                  <div className="review-note">
                    <strong>Scoring note</strong>
                    <p>{record.evaluation.review_note}</p>
                  </div>
                )}
              </div>

              <div className="comparison-navigation">
                <button
                  className="filter"
                  disabled={currentIndex <= 0}
                  onClick={() =>
                    setSelectedResultId(
                      filteredResults[currentIndex - 1]?.question_id || ""
                    )
                  }
                >
                  ← Previous
                </button>

                <span>
                  {currentIndex + 1} of {filteredResults.length}
                </span>

                <button
                  className="filter"
                  disabled={currentIndex >= filteredResults.length - 1}
                  onClick={() =>
                    setSelectedResultId(
                      filteredResults[currentIndex + 1]?.question_id || ""
                    )
                  }
                >
                  Next →
                </button>
              </div>
            </div>
          ) : (
            <div className="empty-state">
              No evaluation records are available. Check the /api/results
              endpoint.
            </div>
          )}
        </div>
      </>
    );
  }

  function renderQuestions() {
    const filtered = questions.filter((question) => {
      const id = String(question.question_id || question.id || "");
      const text = String(
        question.question ||
          question.question_text ||
          question.prompt ||
          ""
      );

      const query = questionSearch.toLowerCase();

      return (
        id.toLowerCase().includes(query) ||
        text.toLowerCase().includes(query)
      );
    });

    return (
      <>
        <SectionTitle
          eyebrow="QUESTION EXPLORER"
          title="Benchmark questions"
          description="Browse the question records loaded from the backend."
        />

        <input
          className="search-input question-search"
          placeholder="Search questions..."
          value={questionSearch}
          onChange={(event) => setQuestionSearch(event.target.value)}
        />

        <div className="question-list">
          {filtered.map((question, index) => (
            <button
              className="question-card"
              key={question.question_id || question.id || index}
              onClick={() => setSelectedQuestion(question)}
            >
              <div className="question-card-top">
                <strong>
                  {question.question_id || question.id || `Question ${index + 1}`}
                </strong>
                <span>
                  {formatLabel(question.category || question.task_type || "")}
                </span>
              </div>

              <p>
                {question.question ||
                  question.question_text ||
                  question.prompt ||
                  "Question text unavailable."}
              </p>

              <small>Click to inspect record</small>
            </button>
          ))}

          {!filtered.length && (
            <div className="empty-state">No questions match your search.</div>
          )}
        </div>
      </>
    );
  }

  function renderMethodology() {
    return (
      <>
        <SectionTitle
          eyebrow="METHODOLOGY"
          title="Evaluation design and limitations"
          description="How VISTARA evaluates visual reasoning and how results should be interpreted."
        />

        <div className="panel">
          <h3>Evaluation categories</h3>

          <div className="method-grid">
            {[
              ["Object identification", "Identify visible equipment categories."],
              ["Object counting", "Count objects in each image."],
              ["Presence / absence", "Determine whether a specified object is visible."],
              ["Spatial reasoning", "Describe the position of selected objects."],
              ["Missing-item detection", "Cross-family absent-object detection."],
              ["Visual comparison", "Compare object counts across two images."],
            ].map(([title, description]) => (
              <div className="method-card" key={title}>
                <h4>{title}</h4>
                <p>{description}</p>
              </div>
            ))}
          </div>
        </div>

        <div className="notice warning">
          <strong>Important benchmark limitations</strong>
          <ul>
            <li>
              The dataset contains synthetic scenes, not real clinical
              environments.
            </li>
            <li>
              Missing-item questions test cross-family absent-object
              detection, not clinical inventory completeness.
            </li>
            <li>
              Presence / absence questions currently have only positive
              ground-truth examples.
            </li>
            <li>
              Some answers require manual review, especially spatial
              reasoning and image comparison.
            </li>
            <li>
              V3.4 results are preliminary, not a fully validated general
              benchmark.
            </li>
          </ul>
        </div>

        <div className="panel">
          <h3>Scoring methodology notes</h3>
          <ul className="notes-list">
            {(summary?.methodology_notes || []).map((note, index) => (
              <li key={index}>{note}</li>
            ))}
          </ul>
        </div>
      </>
    );
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">V</div>
          <div>
            <strong>VISTARA</strong>
            <span>Visual AI Benchmark</span>
          </div>
        </div>

        <div className="sidebar-label">WORKSPACE</div>

        <nav>
          {TABS.map((tab) => (
            <button
              key={tab}
              className={activeTab === tab ? "nav-link active" : "nav-link"}
              onClick={() => setActiveTab(tab)}
            >
              <span className="nav-dot" />
              {tab}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <span className="live-dot" />
          Benchmark workspace
          <small>Prototype · V3.4</small>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <span className="topbar-label">INNODATA AI HACKATHON</span>
            <strong>{activeTab}</strong>
          </div>

          <div className="topbar-right">
            <span className="model-chip">Qwen2.5-VL 3B</span>
            <span className="version-chip">V3.4</span>
          </div>
        </header>

        <div className="page-content">
          {apiError && <div className="error-banner">{apiError}</div>}

          {loading ? (
            <div className="loading-state">Loading VISTARA data...</div>
          ) : (
            <>
              {activeTab === "Overview" && renderOverview()}
              {activeTab === "Dataset Explorer" && renderDataset()}
              {activeTab === "Evaluation Results" && renderResults()}
              {activeTab === "Answer Comparison" && renderAnswerComparison()}
              {activeTab === "Question Explorer" && renderQuestions()}
              {activeTab === "Methodology" && renderMethodology()}
            </>
          )}

          <footer className="footer">
            VISTARA · Visual Reasoning Evaluation for Hospital Equipment Readiness
            <span>Research prototype · Not for clinical use</span>
          </footer>
        </div>
      </main>

      {selectedImage && (
        <div
          className="modal-backdrop"
          onClick={() => setSelectedImage(null)}
        >
          <div
            className="image-modal"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              className="modal-close"
              onClick={() => setSelectedImage(null)}
            >
              ×
            </button>

            <img src={selectedImage.url} alt={selectedImage.id} />

            <div className="modal-caption">
              <strong>{selectedImage.id}</strong>
              <span>
                {FAMILIES.find(
                  (family) => family.id === selectedImage.family
                )?.name}
              </span>
            </div>
          </div>
        </div>
      )}

      {selectedQuestion && (
        <div
          className="modal-backdrop"
          onClick={() => setSelectedQuestion(null)}
        >
          <div
            className="record-modal"
            onClick={(event) => event.stopPropagation()}
          >
            <button
              className="modal-close"
              onClick={() => setSelectedQuestion(null)}
            >
              ×
            </button>

            <span className="eyebrow">QUESTION RECORD</span>
            <h3>{selectedQuestion.question_id || selectedQuestion.id || "Question"}</h3>

            <pre>{JSON.stringify(selectedQuestion, null, 2)}</pre>
          </div>
        </div>
      )}
    </div>
  );
}

export default App;
