const el = (id) => document.getElementById(id);

let knownVideosKey = "";
let alertsInitialized = false;
const seenAlertIds = new Set();
let desktopPushEnabled = localStorage.getItem("desktopPushEnabled") === "true";

function updateDesktopPushButton() {
  const btn = el("desktopPushBtn");
  const granted = "Notification" in window && Notification.permission === "granted";
  const active = desktopPushEnabled && granted;
  btn.textContent = active ? "Desktop Push: ON" : "Enable Desktop Push";
  btn.classList.toggle("btn-active", active);
}

function playAlertChime() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    [880, 1174].forEach((freq, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.value = freq;
      gain.gain.setValueAtTime(0.12, ctx.currentTime + idx * 0.15);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + idx * 0.15 + 0.22);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(ctx.currentTime + idx * 0.15);
      osc.stop(ctx.currentTime + idx * 0.15 + 0.24);
    });
  } catch (_) {}
}

function showDesktopNotification(title, body, iconUrl) {
  if (!("Notification" in window) || Notification.permission !== "granted") return;
  const note = new Notification(title, {
    body,
    icon: iconUrl || undefined,
    tag: "cctv-accident-alert",
    renotify: true,
  });
  note.onclick = () => {
    window.focus();
    note.close();
  };
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status", { cache: "no-store" });
    if (!res.ok) return;
    const s = await res.json();

    el("modeBadge").textContent = `Mode: ${s.mode}`;
    el("sourceLabel").textContent = s.source_name || "Idle";
    el("reasonText").textContent = s.reason || "";
    el("fpsVal").textContent = Number(s.fps || 0).toFixed(1);
    el("vehicleVal").textContent = s.vehicle_count ?? 0;
    el("framesVal").textContent = s.frames_processed ?? 0;

    const riskPct = Math.round((s.risk_score || 0) * 100);
    el("riskPct").textContent = `${riskPct}%`;
    const riskFill = el("riskFill");
    riskFill.style.width = `${Math.min(100, riskPct)}%`;
    riskFill.style.background = riskPct >= 60 ? "#ef4444" : riskPct >= 35 ? "#f59e0b" : "#22c55e";

    const weightsBadge = el("weightsBadge");
    if (s.has_custom_weights) {
      weightsBadge.textContent = "Custom Weights Loaded (accident_best.pt)";
      weightsBadge.classList.add("hybrid");
    } else {
      weightsBadge.textContent = "Pretrained YOLO + ByteTrack";
      weightsBadge.classList.remove("hybrid");
    }

    const dot = el("statusDot");
    const badge = el("accidentBadge");
    const videoCard = el("videoCard");
    if (!s.running) {
      dot.className = "dot";
      badge.className = "status-pill idle";
      badge.textContent = "IDLE";
      videoCard.classList.remove("alarm");
    } else if (s.accident_detected) {
      dot.className = "dot alert";
      badge.className = "status-pill danger";
      badge.textContent = "ACCIDENT DETECTED";
      videoCard.classList.add("alarm");
    } else {
      dot.className = "dot live";
      badge.className = "status-pill ok";
      badge.textContent = "MONITORING";
      videoCard.classList.remove("alarm");
    }

    document.querySelectorAll("#presetGroup .preset-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === s.preset);
    });
    document.querySelectorAll("#speedGroup .preset-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.speed === s.speed_mode);
    });

    const videos = s.available_videos || [];
    const vKey = videos.join("|");
    if (vKey !== knownVideosKey) {
      knownVideosKey = vKey;
      const sel = el("uploadedSelect");
      sel.innerHTML = videos.length
        ? videos.map((v) => `<option value="${v}">${v}</option>`).join("")
        : `<option value="">-- No videos uploaded yet --</option>`;
    }
  } catch (err) {
    console.error("Status poll failed:", err);
  }
}

async function refreshAlerts() {
  try {
    const res = await fetch("/api/alerts", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    const alerts = data.alerts || [];
    el("alertCountVal").textContent = alerts.length;
    const list = el("alertsList");

    if (!alertsInitialized) {
      alerts.forEach((a) => seenAlertIds.add(a.id));
      alertsInitialized = true;
    } else {
      const newlyTriggered = alerts.filter((a) => !seenAlertIds.has(a.id));
      newlyTriggered.forEach((a) => seenAlertIds.add(a.id));
      if (newlyTriggered.length && desktopPushEnabled) {
        const latest = newlyTriggered[0];
        playAlertChime();
        showDesktopNotification(
          `Traffic Accident Detected (${(Number(latest.confidence) * 100).toFixed(0)}% risk)`,
          `${latest.reason} — ${latest.source}`,
          `/alerts/snapshots/${latest.snapshot_file}`
        );
      }
    }

    if (!alerts.length) {
      list.innerHTML = `<p class="empty-msg">No accidents detected yet.</p>`;
      return;
    }

    list.innerHTML = alerts
      .map(
        (a) => `
      <div class="alert-item">
        <a href="/alerts/snapshots/${a.snapshot_file}" target="_blank" title="Open snapshot">
          <img src="/alerts/snapshots/${a.snapshot_file}" alt="Alert snapshot" />
        </a>
        <div class="alert-meta">
          <h3>${a.timestamp} · ${(Number(a.confidence) * 100).toFixed(0)}% risk</h3>
          <p>${a.reason}</p>
          <div class="alert-links">
            <span>Source: ${a.source}</span>
            <a href="/alerts/clips/${a.clip_file}" target="_blank">Download Clip</a>
          </div>
        </div>
      </div>`
      )
      .join("");
  } catch (err) {
    console.error("Alert poll failed:", err);
  }
}

el("desktopPushBtn").addEventListener("click", async () => {
  if (!("Notification" in window)) {
    alert("This browser does not support desktop notifications.");
    return;
  }
  if (desktopPushEnabled && Notification.permission === "granted") {
    desktopPushEnabled = false;
    localStorage.setItem("desktopPushEnabled", "false");
    updateDesktopPushButton();
    return;
  }
  const perm = await Notification.requestPermission();
  if (perm === "granted") {
    desktopPushEnabled = true;
    localStorage.setItem("desktopPushEnabled", "true");
    updateDesktopPushButton();
    showDesktopNotification("Desktop Push Enabled", "You will receive live notifications when an accident is detected.");
  } else {
    alert("Notification permission was denied. Allow notifications in your browser's site settings.");
  }
});

el("testDesktopPushBtn").addEventListener("click", async () => {
  if (!("Notification" in window)) {
    alert("This browser does not support desktop notifications.");
    return;
  }
  const perm = Notification.permission === "granted" ? "granted" : await Notification.requestPermission();
  if (perm !== "granted") {
    alert("Please allow browser notifications first.");
    return;
  }
  desktopPushEnabled = true;
  localStorage.setItem("desktopPushEnabled", "true");
  updateDesktopPushButton();
  playAlertChime();
  showDesktopNotification("Test Accident Alert", "Desktop push notifications are working!");
});

el("uploadForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = el("videoFile");
  if (!fileInput.files.length) return;
  const formData = new FormData();
  formData.append("video", fileInput.files[0]);
  const res = await fetch("/api/source/upload", { method: "POST", body: formData });
  const data = await res.json();
  if (!res.ok) alert(data.error || "Upload failed");
  refreshStatus();
});

el("playUploadedBtn").addEventListener("click", async () => {
  const value = el("uploadedSelect").value;
  if (!value) return;
  await fetch("/api/source/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind: "uploaded", value }),
  });
  refreshStatus();
});

el("startUrlBtn").addEventListener("click", async () => {
  const value = el("streamUrl").value.trim();
  if (!value) return;
  await fetch("/api/source/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind: "url", value }),
  });
  refreshStatus();
});

el("webcamBtn").addEventListener("click", async () => {
  await fetch("/api/source/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind: "webcam", value: "0" }),
  });
  refreshStatus();
});

el("stopBtn").addEventListener("click", async () => {
  await fetch("/api/source/stop", { method: "POST" });
  refreshStatus();
});

el("presetGroup").addEventListener("click", async (e) => {
  const btn = e.target.closest(".preset-btn");
  if (!btn) return;
  await fetch("/api/preset", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ preset: btn.dataset.preset }),
  });
  refreshStatus();
});

el("speedGroup").addEventListener("click", async (e) => {
  const btn = e.target.closest(".preset-btn");
  if (!btn) return;
  await fetch("/api/speed", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ speed_mode: btn.dataset.speed }),
  });
  refreshStatus();
});

el("reloadWeightsBtn").addEventListener("click", async () => {
  const res = await fetch("/api/reload-weights", { method: "POST" });
  const data = await res.json();
  alert(data.has_custom_weights ? "Loaded weights/accident_best.pt!" : "No weights/accident_best.pt found yet; using Pretrained YOLO + ByteTrack.");
  refreshStatus();
});

el("clearAlertsBtn").addEventListener("click", async () => {
  await fetch("/api/alerts/clear", { method: "POST" });
  seenAlertIds.clear();
  refreshAlerts();
});

async function pollStatusLoop() {
  await refreshStatus();
  setTimeout(pollStatusLoop, 700);
}

async function pollAlertsLoop() {
  await refreshAlerts();
  setTimeout(pollAlertsLoop, 1500);
}

updateDesktopPushButton();
pollStatusLoop();
pollAlertsLoop();
