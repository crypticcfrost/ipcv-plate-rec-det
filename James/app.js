const uploadInput = document.getElementById("image-upload");
const uploadArea = document.getElementById("upload-area");
const previewImage = document.getElementById("preview-image");
const previewPlaceholder = document.getElementById("preview-placeholder");
const resultsBox = document.getElementById("results");

const metricPlates = document.getElementById("metric-plates");
const metricConfidence = document.getElementById("metric-confidence");
const metricTime = document.getElementById("metric-time");
const metricLastPlate = document.getElementById("metric-last-plate");

const validStateCodes = new Set([
  "AN", "AP", "AR", "AS", "BR", "CG", "CH", "DD", "DL", "DN", "GA", "GJ", "HP",
  "HR", "JH", "JK", "KA", "KL", "LA", "LD", "MH", "ML", "MN", "MP", "MZ", "NL",
  "OD", "PB", "PY", "RJ", "SK", "TN", "TR", "TS", "UK", "UP", "WB", "BH"
]);

const indianPlatePatterns = [
  /\b[A-Z]{2}\d{1,2}[A-Z]{1,3}\d{4}\b/g, // Standard: DL7CQ1939 / MH12AB1234
  /\b[A-Z]{2}\d{2}[A-Z]{2}\d{4}\b/g, // Strict 2+2+2+4
  /\bBH\d{2}[A-Z]{2}\d{4}\b/g // BH series: BH23AB1234
];

uploadInput.addEventListener("change", (event) => {
  const file = event.target.files?.[0];
  if (file) {
    processFile(file);
  }
});

["dragenter", "dragover"].forEach((eventName) => {
  uploadArea.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadArea.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  uploadArea.addEventListener(eventName, (event) => {
    event.preventDefault();
    uploadArea.classList.remove("dragover");
  });
});

uploadArea.addEventListener("drop", (event) => {
  const file = event.dataTransfer?.files?.[0];
  if (file) {
    processFile(file);
  }
});

async function processFile(file) {
  if (!file.type.startsWith("image/")) {
    showError("Please upload an image file.");
    return;
  }

  const imageUrl = URL.createObjectURL(file);
  previewImage.src = imageUrl;
  previewImage.style.display = "block";
  previewPlaceholder.style.display = "none";

  resultsBox.innerHTML = '<p class="hint">Processing image with enhanced OCR pipeline...</p>';
  metricConfidence.textContent = "--";
  metricTime.textContent = "--";

  try {
    const imageElement = await loadImageElement(imageUrl);
    const start = performance.now();
    const ocrOutputs = await runMultiPassOcr(imageElement);
    const end = performance.now();

    const detection = extractIndianPlates(ocrOutputs);
    renderResults(detection, (end - start).toFixed(0));
  } catch (error) {
    console.error(error);
    showError("Could not process this image. Try a clearer photo.");
  } finally {
    URL.revokeObjectURL(imageUrl);
  }
}

function loadImageElement(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Image load failed"));
    img.src = src;
  });
}

function preprocessImage(image, options = {}) {
  const {
    mode = "gray",
    scale = 1.6,
    crop = null
  } = options;
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const srcX = crop?.x ?? 0;
  const srcY = crop?.y ?? 0;
  const srcW = crop?.width ?? image.width;
  const srcH = crop?.height ?? image.height;

  canvas.width = Math.max(1, Math.round(srcW * scale));
  canvas.height = Math.max(1, Math.round(srcH * scale));
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(image, srcX, srcY, srcW, srcH, 0, 0, canvas.width, canvas.height);

  const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const pixels = imageData.data;

  // Multiple preprocessing styles improve OCR robustness across lighting and blur.
  for (let i = 0; i < pixels.length; i += 4) {
    const avg = (pixels[i] + pixels[i + 1] + pixels[i + 2]) / 3;
    let value = avg;
    if (mode === "binary") {
      value = avg > 145 ? 255 : 0;
    } else if (mode === "high-contrast") {
      value = Math.max(0, Math.min(255, (avg - 120) * 2.3 + 120));
    }

    pixels[i] = value;
    pixels[i + 1] = value;
    pixels[i + 2] = value;
  }

  ctx.putImageData(imageData, 0, 0);

  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob), "image/png", 1);
  });
}

async function runMultiPassOcr(imageElement) {
  const heuristicCrops = buildLikelyPlateCrops(imageElement.width, imageElement.height);
  const detectedCrops = detectPlateCandidates(imageElement);
  const crops = [...detectedCrops, ...heuristicCrops];
  const passInputs = [
    { mode: "gray", scale: 1.6, crop: null, psm: 6 },
    { mode: "high-contrast", scale: 1.8, crop: null, psm: 11 },
    ...crops.map((crop, index) => ({
      mode: index % 2 ? "high-contrast" : "binary",
      scale: 3.1,
      crop,
      psm: index % 2 ? 8 : 7
    }))
  ];

  const outputs = [];
  for (const pass of passInputs) {
    const inputBlob = await preprocessImage(imageElement, pass);
    const {
      data: { text, confidence }
    } = await Tesseract.recognize(inputBlob, "eng", {
      tessedit_pageseg_mode: String(pass.psm),
      tessedit_char_whitelist: "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
      logger: () => {}
    });
    outputs.push({ text, confidence });
  }

  return outputs;
}

function buildLikelyPlateCrops(width, height) {
  const w = Math.max(40, Math.round(width * 0.56));
  const h = Math.max(20, Math.round(height * 0.22));
  const centerX = Math.max(0, Math.round((width - w) / 2));
  const baseY = Math.max(0, Math.round(height * 0.56));

  return [
    { x: centerX, y: baseY, width: w, height: h },
    { x: centerX, y: Math.max(0, baseY - Math.round(height * 0.08)), width: w, height: h },
    {
      x: Math.max(0, centerX - Math.round(width * 0.08)),
      y: baseY,
      width: Math.min(width, Math.round(w * 1.15)),
      height: h
    }
  ];
}

function detectPlateCandidates(image) {
  const maxProcessingWidth = 760;
  const scale = image.width > maxProcessingWidth ? maxProcessingWidth / image.width : 1;
  const w = Math.round(image.width * scale);
  const h = Math.round(image.height * scale);

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  canvas.width = w;
  canvas.height = h;
  ctx.drawImage(image, 0, 0, w, h);

  const { data } = ctx.getImageData(0, 0, w, h);
  const mask = new Uint8Array(w * h);

  for (let y = Math.floor(h * 0.35); y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const idx = (y * w + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const max = Math.max(r, g, b);
      const min = Math.min(r, g, b);
      const sat = max - min;
      const gray = (r + g + b) / 3;

      if (gray > 120 && sat < 72) {
        mask[y * w + x] = 1;
      }
    }
  }

  const visited = new Uint8Array(w * h);
  const candidates = [];
  const stackX = [];
  const stackY = [];

  for (let y = Math.floor(h * 0.35); y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const key = y * w + x;
      if (!mask[key] || visited[key]) {
        continue;
      }

      let minX = x;
      let maxX = x;
      let minY = y;
      let maxY = y;
      let pixels = 0;

      stackX.push(x);
      stackY.push(y);
      visited[key] = 1;

      while (stackX.length > 0) {
        const cx = stackX.pop();
        const cy = stackY.pop();
        const current = cy * w + cx;
        pixels += 1;

        minX = Math.min(minX, cx);
        maxX = Math.max(maxX, cx);
        minY = Math.min(minY, cy);
        maxY = Math.max(maxY, cy);

        const neighbors = [
          [cx + 1, cy],
          [cx - 1, cy],
          [cx, cy + 1],
          [cx, cy - 1]
        ];

        for (const [nx, ny] of neighbors) {
          if (nx < 0 || ny < 0 || nx >= w || ny >= h) {
            continue;
          }
          const nkey = ny * w + nx;
          if (mask[nkey] && !visited[nkey]) {
            visited[nkey] = 1;
            stackX.push(nx);
            stackY.push(ny);
          }
        }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      const area = bw * bh;
      const fill = pixels / area;
      const ratio = bw / Math.max(1, bh);

      if (
        bw > w * 0.12 &&
        bw < w * 0.72 &&
        bh > h * 0.035 &&
        bh < h * 0.25 &&
        ratio > 2 &&
        ratio < 6.5 &&
        fill > 0.35
      ) {
        const centerX = minX + bw / 2;
        const centerY = minY + bh / 2;
        const centerPenalty = Math.abs(centerX - w / 2) / w;
        const lowerBonus = centerY / h;
        const ratioScore = 1 - Math.abs(ratio - 3.8) / 3.8;
        const score = fill * 2 + lowerBonus + ratioScore - centerPenalty;

        candidates.push({ minX, minY, bw, bh, score });
      }
    }
  }

  return candidates
    .sort((a, b) => b.score - a.score)
    .slice(0, 6)
    .map((rect) => {
      const padX = Math.round(rect.bw * 0.12);
      const padY = Math.round(rect.bh * 0.45);
      const x = Math.max(0, Math.round((rect.minX - padX) / scale));
      const y = Math.max(0, Math.round((rect.minY - padY) / scale));
      const width = Math.min(
        image.width - x,
        Math.round((rect.bw + padX * 2) / scale)
      );
      const height = Math.min(
        image.height - y,
        Math.round((rect.bh + padY * 2) / scale)
      );
      return { x, y, width, height };
    });
}

function normalizeOcrText(rawText) {
  return rawText
    .toUpperCase()
    .replace(/[^A-Z0-9\s]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractIndianPlates(ocrOutputs) {
  const normalizedCandidates = [];
  let topConfidence = 0;

  for (const output of ocrOutputs) {
    topConfidence = Math.max(topConfidence, Number(output.confidence || 0));
    const normalized = normalizeOcrText(output.text || "");
    if (!normalized) {
      continue;
    }
    normalizedCandidates.push(normalized);
    normalizedCandidates.push(normalized.replace(/\s+/g, ""));
  }

  const detected = new Set();
  const candidateScores = new Map();

  function upsertCandidate(plate, scoreBoost) {
    const existing = candidateScores.get(plate);
    if (!existing) {
      candidateScores.set(plate, { plate, score: scoreBoost, hits: 1 });
      return;
    }
    existing.score += scoreBoost;
    existing.hits += 1;
  }

  for (const candidate of normalizedCandidates) {
    for (const pattern of indianPlatePatterns) {
      const matches = candidate.match(pattern) || [];
      matches.forEach((match) => {
        const plate = match.replace(/\s+/g, "");
        detected.add(plate);
        upsertCandidate(plate, 45);
      });
    }

    const recovered = recoverBySlidingWindow(candidate.replace(/\s+/g, ""));
    recovered.forEach((item) => {
      detected.add(item.plate);
      upsertCandidate(item.plate, item.score);
    });
  }

  for (const direct of detected) {
    upsertCandidate(direct, 20);
  }

  const ordered = [...candidateScores.values()]
    .map((item) => ({
      plate: item.plate,
      score: item.score + item.hits * 7
    }))
    .filter((item) => item.score >= 65)
    .sort((a, b) => b.score - a.score);

  const topPlate = ordered[0]?.plate || null;

  return {
    plates: topPlate ? [topPlate] : [],
    normalizedText: normalizedCandidates[0] || "",
    confidence: topConfidence
  };
}

function recoverBySlidingWindow(rawCompactText) {
  const compact = rawCompactText.replace(/[^A-Z0-9]/g, "");
  const found = new Map();
  const minLen = 9;
  const maxLen = 11;

  for (let start = 0; start < compact.length; start += 1) {
    for (let len = minLen; len <= maxLen; len += 1) {
      const token = compact.slice(start, start + len);
      if (token.length < minLen) {
        continue;
      }
      const candidates = decodePlateToken(token);
      for (const candidate of candidates) {
        const previous = found.get(candidate.plate);
        if (!previous || candidate.score > previous.score) {
          found.set(candidate.plate, candidate);
        }
      }
    }
  }

  return [...found.values()];
}

function decodePlateToken(token) {
  const outcomes = [];
  for (let districtLength = 1; districtLength <= 2; districtLength += 1) {
    for (let seriesLength = 1; seriesLength <= 3; seriesLength += 1) {
      const expectedLength = 2 + districtLength + seriesLength + 4;
      if (token.length !== expectedLength) {
        continue;
      }

      const rawState = token.slice(0, 2);
      const rawDistrict = token.slice(2, 2 + districtLength);
      const rawSeries = token.slice(2 + districtLength, 2 + districtLength + seriesLength);
      const rawNumber = token.slice(-4);

      const stateFix = mapToLetters(rawState);
      const districtFix = mapToDigits(rawDistrict);
      const seriesFix = mapToLetters(rawSeries);
      const numberFix = mapToDigits(rawNumber);
      const districtValue = Number.parseInt(districtFix.value, 10);

      if (!validStateCodes.has(stateFix.value)) {
        continue;
      }
      if (Number.isNaN(districtValue) || districtValue < 1 || districtValue > 99) {
        continue;
      }
      if (!/[A-Z]/.test(seriesFix.value)) {
        continue;
      }

      const plate = `${stateFix.value}${districtFix.value}${seriesFix.value}${numberFix.value}`;
      const score =
        120 -
        (stateFix.penalty + districtFix.penalty + seriesFix.penalty + numberFix.penalty) * 8 -
        Math.abs(seriesLength - 2) * 2;

      outcomes.push({ plate, score });
    }
  }
  return outcomes;
}

function mapToLetters(segment) {
  const digitToLetter = {
    "0": "Q",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "7": "T",
    "8": "B",
    "9": "P"
  };
  let penalty = 0;
  let value = "";
  for (const char of segment) {
    if (/[A-Z]/.test(char)) {
      value += char;
    } else {
      value += digitToLetter[char] || "X";
      penalty += 1;
    }
  }
  return { value, penalty };
}

function mapToDigits(segment) {
  const letterToDigit = {
    O: "0",
    Q: "0",
    D: "0",
    I: "1",
    L: "1",
    Z: "2",
    S: "5",
    G: "6",
    T: "7",
    B: "8"
  };
  let penalty = 0;
  let value = "";
  for (const char of segment) {
    if (/[0-9]/.test(char)) {
      value += char;
    } else {
      value += letterToDigit[char] || "0";
      penalty += 1;
    }
  }
  return { value, penalty };
}

function renderResults(detection, elapsedMs) {
  const { plates, normalizedText, confidence } = detection;
  const roundedConfidence = Number(confidence || 0).toFixed(1);

  metricPlates.textContent = String(plates.length);
  metricConfidence.textContent = `${roundedConfidence}%`;
  metricTime.textContent = `${elapsedMs} ms`;
  metricLastPlate.textContent = plates[0] || "--";

  if (plates.length === 0) {
    resultsBox.innerHTML = `
      <div class="result-block">
        <p class="result-label">Status</p>
        <p>No clear Indian license plate found. Try a closer image with better lighting.</p>
      </div>
      <div class="result-block">
        <p class="result-label">OCR Text Snapshot</p>
        <p>${escapeHtml(normalizedText || "No text recognized")}</p>
      </div>
    `;
    return;
  }

  const tags = plates
    .map((plate) => `<span class="plate-tag">${escapeHtml(plate)}</span>`)
    .join(" ");

  resultsBox.innerHTML = `
    <div class="result-block">
      <p class="result-label">Top Detected Indian Plate</p>
      <div>${tags}</div>
    </div>
    <div class="result-block">
      <p class="result-label">OCR Confidence</p>
      <p>${roundedConfidence}%</p>
    </div>
    <div class="result-block">
      <p class="result-label">OCR Text Snapshot</p>
      <p>${escapeHtml(normalizedText)}</p>
    </div>
  `;
}

function showError(message) {
  resultsBox.innerHTML = `<p>${escapeHtml(message)}</p>`;
}

function escapeHtml(input) {
  return input
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}
