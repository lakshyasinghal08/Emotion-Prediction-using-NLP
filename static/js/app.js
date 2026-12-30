/**
 * EmotionSense AI — Frontend Interactive Controller
 * Handles real-time AJAX prediction, confidence visualization, dark mode,
 * typing animation, session history, clipboard copy, and client validation.
 */

(() => {
  "use strict";

  const STORAGE_THEME_KEY = "emotionsense_theme";
  const STORAGE_HISTORY_KEY = "emotionsense_session_history";
  const MAX_HISTORY_ITEMS = 12;

  const SAMPLE_PROMPTS = {
    joy: "I just received the confirmation email for my dream AI Engineer role and I could not be happier!",
    sadness: "I feel deeply disappointed and lonely after everything I worked for fell apart today.",
    anger: "It makes me furious when people ignore repeated warnings and blame everyone else for the failure.",
    fear: "My hands are trembling because I am terrified about what the medical test results might show.",
    love: "I am so grateful to have someone so warm, patient, and supportive by my side every single day.",
    surprise: "Wait, what?! I opened the door and saw my entire family waiting with a surprise celebration!",
  };

  const TYPING_PHRASES = [
    "Analyzing sentiment, negation cues & TF-IDF n-gram features...",
    "Detects Joy, Sadness, Anger, Fear, Love & Surprise in milliseconds.",
    "Powered by scikit-learn, Flask REST API & calibrated probability scores.",
  ];

  // Theme management (works on both Home and About pages)
  const themeToggleBtn = document.getElementById("themeToggle");
  const themeIcon = document.getElementById("themeIcon");
  const themeText = document.getElementById("themeText");

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(STORAGE_THEME_KEY, theme);
    if (themeIcon && themeText) {
      if (theme === "dark") {
        themeIcon.textContent = "☀️";
        themeText.textContent = "Light";
      } else {
        themeIcon.textContent = "🌙";
        themeText.textContent = "Dark";
      }
    }
  }

  const savedTheme =
    localStorage.getItem(STORAGE_THEME_KEY) ||
    (window.matchMedia &&
    window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light");
  applyTheme(savedTheme);

  if (themeToggleBtn) {
    themeToggleBtn.addEventListener("click", () => {
      const current = document.documentElement.getAttribute("data-theme");
      applyTheme(current === "dark" ? "light" : "dark");
    });
  }

  // Typing animation for hero banner
  const typingTarget = document.getElementById("typingText");
  if (typingTarget) {
    let phraseIndex = 0;
    let charIndex = 0;
    let deleting = false;

    const tick = () => {
      const currentPhrase = TYPING_PHRASES[phraseIndex];
      if (!deleting) {
        charIndex += 1;
        typingTarget.textContent = currentPhrase.slice(0, charIndex);
        if (charIndex === currentPhrase.length) {
          deleting = true;
          setTimeout(tick, 2200);
          return;
        }
        setTimeout(tick, 34);
      } else {
        charIndex -= 1;
        typingTarget.textContent = currentPhrase.slice(0, charIndex);
        if (charIndex === 0) {
          deleting = false;
          phraseIndex = (phraseIndex + 1) % TYPING_PHRASES.length;
          setTimeout(tick, 350);
          return;
        }
        setTimeout(tick, 18);
      }
    };
    tick();
  }

  // Home page predictor controls
  const form = document.getElementById("emotionForm");
  if (!form) return;

  const textInput = document.getElementById("textInput");
  const predictBtn = document.getElementById("predictBtn");
  const resetBtn = document.getElementById("resetBtn");
  const charCounter = document.getElementById("charCounter");
  const wordCounter = document.getElementById("wordCounter");
  const errorBanner = document.getElementById("errorBanner");
  const errorText = document.getElementById("errorText");

  const emptyState = document.getElementById("emptyState");
  const loadingState = document.getElementById("loadingState");
  const resultState = document.getElementById("resultState");

  const resultEmoji = document.getElementById("resultEmoji");
  const resultEmotion = document.getElementById("resultEmotion");
  const resultDesc = document.getElementById("resultDesc");
  const resultConfidencePct = document.getElementById("resultConfidencePct");
  const resultProgressFill = document.getElementById("resultProgressFill");
  const resultConfidenceTier = document.getElementById("resultConfidenceTier");
  const resultLatency = document.getElementById("resultLatency");
  const probBreakdown = document.getElementById("probBreakdown");
  const copyResultBtn = document.getElementById("copyResultBtn");

  const historyList = document.getElementById("historyList");
  const clearHistoryBtn = document.getElementById("clearHistoryBtn");
  const toastEl = document.getElementById("toast");

  const maxChars = Number(textInput.getAttribute("maxlength")) || 5000;
  const minChars = Number(textInput.dataset.minLength) || 3;
  let lastPrediction = null;

  function showToast(message) {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.classList.add("show");
    setTimeout(() => toastEl.classList.remove("show"), 2400);
  }

  function showError(message) {
    errorText.textContent = message;
    errorBanner.classList.remove("hidden");
  }

  function hideError() {
    errorBanner.classList.add("hidden");
    errorText.textContent = "";
  }

  function updateCounters() {
    const val = textInput.value;
    const length = val.length;
    const words = val.trim() ? val.trim().split(/\s+/).length : 0;

    charCounter.textContent = `${length} / ${maxChars} chars`;
    wordCounter.textContent = `${words} ${words === 1 ? "word" : "words"}`;

    charCounter.classList.remove("warn", "danger");
    if (length >= maxChars) {
      charCounter.classList.add("danger");
    } else if (length >= maxChars * 0.85) {
      charCounter.classList.add("warn");
    }
  }

  function validateClientInput(rawText) {
    const trimmed = rawText.replace(/\s+/g, " ").trim();
    if (!trimmed) {
      return "Please enter some text before predicting an emotion.";
    }
    if (trimmed.length < minChars) {
      return `Text is too short. Please enter at least ${minChars} characters.`;
    }
    if (trimmed.length > maxChars) {
      return `Text exceeds the maximum limit of ${maxChars} characters.`;
    }
    const letters = trimmed.match(/[a-zA-Z]/g) || [];
    if (letters.length < 2) {
      return "Please enter meaningful words rather than only symbols or numbers.";
    }
    return null;
  }

  function setLoading(isLoading) {
    predictBtn.disabled = isLoading;
    if (isLoading) {
      emptyState.classList.add("hidden");
      resultState.classList.add("hidden");
      loadingState.classList.remove("hidden");
    } else {
      loadingState.classList.add("hidden");
    }
  }

  function getConfidenceColor(pct) {
    if (pct >= 75) return "#10B981";
    if (pct >= 50) return "#F59E0B";
    return "#EF4444";
  }

  function renderPrediction(prediction) {
    lastPrediction = prediction;
    emptyState.classList.add("hidden");
    loadingState.classList.add("hidden");

    // Retrigger smooth entrance animation
    resultState.classList.remove("hidden");
    resultState.style.animation = "none";
    void resultState.offsetWidth;
    resultState.style.animation = "";

    resultEmoji.textContent = prediction.emoji;
    resultEmotion.textContent = prediction.label;
    resultEmotion.style.color = prediction.color;
    resultDesc.textContent = prediction.description;

    const confPct = Number(prediction.confidence);
    const barColor = prediction.confidence_color || getConfidenceColor(confPct);

    resultConfidencePct.textContent = `${confPct.toFixed(1)}%`;
    resultConfidencePct.style.color = barColor;
    resultConfidenceTier.textContent = `${prediction.confidence_label} (Prob: ${prediction.probability})`;
    resultLatency.textContent = `${prediction.inference_time_ms} ms`;

    resultProgressFill.style.width = "0%";
    resultProgressFill.style.backgroundColor = barColor;
    requestAnimationFrame(() => {
      resultProgressFill.style.width = `${Math.min(100, Math.max(2, confPct))}%`;
    });

    probBreakdown.innerHTML = "";
    (prediction.probabilities || []).forEach((item) => {
      const row = document.createElement("div");
      row.className = "prob-row";
      row.innerHTML = `
        <span class="prob-name">${item.emoji} ${item.label}</span>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" style="width: ${item.probability}%; background-color: ${item.color};"></div>
        </div>
        <span class="prob-val">${item.probability.toFixed(1)}%</span>
      `;
      probBreakdown.appendChild(row);
    });
  }

  // Session History Helpers
  function loadHistory() {
    try {
      return JSON.parse(sessionStorage.getItem(STORAGE_HISTORY_KEY) || "[]");
    } catch {
      return [];
    }
  }

  function saveHistory(items) {
    sessionStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(items));
  }

  function renderHistory() {
    if (!historyList) return;
    const items = loadHistory();
    historyList.innerHTML = "";

    if (!items.length) {
      historyList.innerHTML =
        '<p style="color: var(--text-muted); font-size: 0.9rem;">No predictions in this session yet. Analyze some text above to build your session log.</p>';
      return;
    }

    items.forEach((entry) => {
      const itemEl = document.createElement("div");
      itemEl.className = "history-item";
      itemEl.title = "Click to reload this text and prediction";
      itemEl.innerHTML = `
        <div class="history-text">${escapeHtml(entry.text)}</div>
        <span class="history-badge" style="background: ${entry.color}22; color: ${entry.color}; border: 1px solid ${entry.color}44;">
          ${entry.emoji} ${entry.label} · ${Number(entry.confidence).toFixed(1)}%
        </span>
      `;
      itemEl.addEventListener("click", () => {
        textInput.value = entry.text;
        updateCounters();
        hideError();
        if (entry.fullPrediction) {
          renderPrediction(entry.fullPrediction);
        }
        window.scrollTo({ top: 0, behavior: "smooth" });
      });
      historyList.appendChild(itemEl);
    });
  }

  function addToHistory(text, prediction) {
    const items = loadHistory();
    items.unshift({
      text,
      label: prediction.label,
      emoji: prediction.emoji,
      color: prediction.color,
      confidence: prediction.confidence,
      fullPrediction: prediction,
      timestamp: new Date().toISOString(),
    });
    saveHistory(items.slice(0, MAX_HISTORY_ITEMS));
    renderHistory();
  }

  function escapeHtml(str) {
    return str
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  async function submitPrediction() {
    hideError();
    const rawText = textInput.value;
    const validationError = validateClientInput(rawText);
    if (validationError) {
      showError(validationError);
      return;
    }

    setLoading(true);
    try {
      const response = await fetch("/predict", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "X-Requested-With": "XMLHttpRequest",
        },
        body: JSON.stringify({ text: rawText }),
      });

      const payload = await response.json();
      if (!response.ok || !payload.success) {
        throw new Error(payload.error || "Unable to analyze text right now.");
      }

      renderPrediction(payload.prediction);
      addToHistory(rawText.trim(), payload.prediction);
    } catch (err) {
      setLoading(false);
      if (!lastPrediction) {
        emptyState.classList.remove("hidden");
      } else {
        resultState.classList.remove("hidden");
      }
      showError(err.message || "Network error occurred while contacting the server.");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitPrediction();
  });

  // Enter key triggers prediction; Shift+Enter creates a new line
  textInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submitPrediction();
    }
  });

  textInput.addEventListener("input", () => {
    updateCounters();
    if (!errorBanner.classList.contains("hidden")) {
      hideError();
    }
  });

  resetBtn.addEventListener("click", () => {
    textInput.value = "";
    lastPrediction = null;
    updateCounters();
    hideError();
    loadingState.classList.add("hidden");
    resultState.classList.add("hidden");
    emptyState.classList.remove("hidden");
    textInput.focus();
  });

  if (copyResultBtn) {
    copyResultBtn.addEventListener("click", async () => {
      if (!lastPrediction) return;
      const summary =
        `EmotionSense AI Prediction\n` +
        `Emotion: ${lastPrediction.emoji} ${lastPrediction.label}\n` +
        `Confidence: ${lastPrediction.confidence}% (${lastPrediction.confidence_label})\n` +
        `Text: "${textInput.value.trim()}"`;

      try {
        await navigator.clipboard.writeText(summary);
        showToast("Prediction copied to clipboard!");
      } catch {
        showToast("Clipboard permission unavailable.");
      }
    });
  }

  if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener("click", () => {
      sessionStorage.removeItem(STORAGE_HISTORY_KEY);
      renderHistory();
      showToast("Session history cleared.");
    });
  }

  // Click sample chips or emotion cards to try instantly
  document.querySelectorAll("[data-sample-emotion]").forEach((el) => {
    el.addEventListener("click", () => {
      const key = el.getAttribute("data-sample-emotion");
      if (SAMPLE_PROMPTS[key]) {
        textInput.value = SAMPLE_PROMPTS[key];
        updateCounters();
        submitPrediction();
      }
    });
  });

  updateCounters();
  renderHistory();
})();
