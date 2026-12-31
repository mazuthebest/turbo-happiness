let session = null, tokData = null, memoryPairs = [];
const statusEl = document.getElementById("status");
const chatEl = document.getElementById("chat");

function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open("ScratchLlamaV9DB", 1);
    req.onupgradeneeded = (e) => e.target.result.createObjectStore("assets");
    req.onsuccess = (e) => resolve(e.target.result);
    req.onerror = (e) => reject(e.target.error);
  });
}

async function saveToDB(key, val) {
  try {
    const db = await openDB();
    db.transaction("assets", "readwrite").objectStore("assets").put(val, key);
  } catch (_) {}
}

async function loadFromDB(key) {
  try {
    const db = await openDB();
    return new Promise((resolve) => {
      const req = db.transaction("assets", "readonly").objectStore("assets").get(key);
      req.onsuccess = () => resolve(req.result || null);
      req.onerror = () => resolve(null);
    });
  } catch (_) { return null; }
}

function updateStatus(extra = "") {
  const parts = [
    session ? "ONNX Model: Ready" : "ONNX Model: Missing",
    tokData ? "Tokenizer: Ready" : "Tokenizer: Missing",
    memoryPairs.length ? `Memory: ${memoryPairs.length} Q&A pairs` : "Memory: Empty"
  ];
  statusEl.textContent = parts.join("  •  ") + (extra ? `  (${extra})` : "");
}

function addMessage(text, sender, trace = "") {
  const div = document.createElement("div");
  div.className = `msg ${sender}`;
  div.textContent = text;
  if (trace) {
    const span = document.createElement("span");
    span.className = "trace";
    span.textContent = trace;
    div.appendChild(span);
  }
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}

async function bootApp() {
  const [cachedOnnx, cachedTok, cachedMem] = await Promise.all([
    loadFromDB("onnx"), loadFromDB("tok"), loadFromDB("mem")
  ]);

  if (cachedOnnx && cachedTok) {
    session = await ort.InferenceSession.create(cachedOnnx);
    tokData = cachedTok;
    if (cachedMem) memoryPairs = cachedMem;
    updateStatus("Loaded from Browser Cache");
    return;
  }

  try {
    statusEl.textContent = "Fetching ScratchLlama V9 PRO files from GitHub...";
    const [onnxRes, tokRes, memRes] = await Promise.all([
      fetch("./scratch_llama_v9_pro.onnx"),
      fetch("./v9_pro_tokenizer.json"),
      fetch("./learned_qa.json")
    ]);
    if (onnxRes.ok && tokRes.ok) {
      const buf = await onnxRes.arrayBuffer();
      session = await ort.InferenceSession.create(buf);
      tokData = await tokRes.json();
      await saveToDB("onnx", buf);
      await saveToDB("tok", tokData);
      if (memRes.ok) {
        memoryPairs = await memRes.json();
        await saveToDB("mem", memoryPairs);
      }
      updateStatus("Auto-Loaded from Server");
      return;
    }
  } catch (_) {}

  updateStatus("Select your 3 files above once to cache offline");
}
window.addEventListener("DOMContentLoaded", bootApp);

document.getElementById("onnxFile").addEventListener("change", async (e) => {
  const buf = await e.target.files[0].arrayBuffer();
  session = await ort.InferenceSession.create(buf);
  await saveToDB("onnx", buf);
  updateStatus("Cached ONNX");
});

document.getElementById("tokFile").addEventListener("change", async (e) => {
  tokData = JSON.parse(await e.target.files[0].text());
  await saveToDB("tok", tokData);
  updateStatus("Cached Tokenizer");
});

document.getElementById("memFile").addEventListener("change", async (e) => {
  memoryPairs = JSON.parse(await e.target.files[0].text());
  await saveToDB("mem", memoryPairs);
  updateStatus("Cached Memory");
});

document.getElementById("exportMemBtn").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(memoryPairs, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "learned_qa.json";
  a.click();
});

function encodeText(str) {
  if (!tokData || !tokData.text_to_id) return [];
  const ids = [];
  let i = 0;
  const entries = Object.entries(tokData.text_to_id).sort((a, b) => b[0].length - a[0].length);
  while (i < str.length) {
    let matched = false;
    for (const [piece, id] of entries) {
      if (piece.length > 0 && str.startsWith(piece, i)) {
        ids.push(Number(id));
        i += piece.length;
        matched = true;
        break;
      }
    }
    if (!matched) i++;
  }
  return ids;
}

function decodeIds(ids) {
  if (!tokData || !tokData.id_to_text) return "";
  return ids.map(id => tokData.id_to_text[String(id)] || "").join("");
}

function solveMath(text) {
  const clean = text.toLowerCase().replace(/times|x/g, "*").replace(/plus/g, "+").replace(/minus/g, "-").replace(/divided by/g, "/");
  const m = clean.match(/([\d\.\s\+\-\*\/\(\)]+)/);
  if (!m || !/[\+\-\*\/]/.test(m[1])) return null;
  try {
    const res = Function(`"use strict"; return (${m[1]})`)();
    if (typeof res === "number" && isFinite(res)) return `[Math Engine] ${m[1].trim()} = ${Number(res.toFixed(4))}`;
  } catch (_) {}
  return null;
}

function searchMemory(query) {
  if (!memoryPairs.length) return { score: 0, pair: null };
  const qWords = new Set(query.toLowerCase().replace(/[^a-z0-9\s]/g, "").split(/\s+/).filter(Boolean));
  let bestScore = 0, bestPair = null;
  for (const pair of memoryPairs) {
    const targetWords = new Set(`${pair[0]} ${pair[1]}`.toLowerCase().replace(/[^a-z0-9\s]/g, "").split(/\s+/).filter(Boolean));
    let overlap = 0;
    qWords.forEach(w => { if (targetWords.has(w)) overlap++; });
    const score = overlap / Math.max(1, Math.sqrt(qWords.size * targetWords.size));
    if (score > bestScore) { bestScore = score; bestPair = pair; }
  }
  return { score: bestScore, pair: bestPair };
}

async function generateLlamaONNX(promptText, maxTokens = 45) {
  if (!session || !tokData) return "";
  let ids = encodeText(promptText);
  if (!ids.length) return "";
  const generated = [];
  for (let step = 0; step < maxTokens; step++) {
    const windowIds = ids.slice(-tokData.block_size);
    const tensor = new ort.Tensor("int64", BigInt64Array.from(windowIds.map(BigInt)), [1, windowIds.length]);
    const out = await session.run({ input_ids: tensor });
    const logits = out.logits.data;
    const vocabSize = logits.length / windowIds.length;
    const offset = (windowIds.length - 1) * vocabSize;
    let bestId = 0, bestVal = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      let val = logits[offset + v];
      if (generated.includes(v)) val /= 1.3;
      if (val > bestVal) { bestVal = val; bestId = v; }
    }
    if (bestId === tokData.stop_token_id) break;
    generated.push(bestId);
    ids.push(bestId);
  }
  return decodeIds(generated).trim();
}

document.getElementById("chatForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inputEl = document.getElementById("userInput");
  const msg = inputEl.value.trim();
  if (!msg) return;
  inputEl.value = "";
  addMessage(msg, "user");

  if (msg.toLowerCase().startsWith("/learn ") && msg.includes("|")) {
    const [q, a] = msg.slice(7).split("|");
    memoryPairs.push([q.trim().toLowerCase(), a.trim()]);
    await saveToDB("mem", memoryPairs);
    updateStatus("Memory Saved");
    addMessage(`Learned "${q.trim()}"! Total memories: ${memoryPairs.length}`, "ai", "Saved permanently to IndexedDB");
    return;
  }

  const mathOut = solveMath(msg);
  if (mathOut) {
    addMessage(mathOut, "ai", "Route: Math Engine");
    return;
  }

  const { score, pair } = searchMemory(msg);
  if (score >= 0.45 && pair) {
    const neuralReply = await generateLlamaONNX(`User: ${pair[0]}\nAI:`);
    if (neuralReply && neuralReply.split(/\s+/).length >= 3) {
      addMessage(neuralReply, "ai", `Route: ONNX Llama Neural Output (Match: ${(score * 100).toFixed(0)}%)`);
    } else {
      addMessage(pair[1], "ai", `Route: Grounded Memory (Match: ${(score * 100).toFixed(0)}%)`);
    }
    return;
  }

  const creative = await generateLlamaONNX(`User: ${msg.toLowerCase()}\nAI:`);
  addMessage(creative || "Load your 3 exported files at the top or teach me with /learn question | answer!", "ai", "Route: ONNX Creative Generation");
});
