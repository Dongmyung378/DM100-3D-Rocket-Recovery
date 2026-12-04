/* DM100-R (v4.2.1) Interactive Three.js 3D Mission Replay & 12k Earth MC Explorer */
(function () {
  "use strict";

  let bundle = null;
  let activeMissionKey = "dm100r_rtls";
  let activeMcKey = "dm100r_mc_10000";
  let camMode = "follow";
  let playing = true;
  let speedMult = 4.0;
  let simTime = 0.0;
  let activeSepTime = null;
  let lastWallMs = performance.now();

  // Three.js scene objects
  let renderer, scene, camera;
  let rocketGroup, plumeGroup, plumeOuterMesh, plumeCoreMesh, plumeLight, rcsGroup;
  let finGroup, legGroup, pinRingMesh, upperMesh;
  let finFoldPivots = [], finDeflectPivots = [], legPivots = [];
  let stage2Group, stage2PlumeGroup, stage2NozzleMat;
  let envGroup, trajLine, bargeMesh, leftArmMesh, rightArmMesh, carriageMesh;
  let skyDomeMesh, skyUniforms, starPoints, oceanMesh, oceanUniforms, impingementMesh, envFog;
  let activeLaunchPos3 = null;
  let orbitTheta = 0.78, orbitPhi = 1.12, orbitRadius = 74.0;
  let dragging = false, lastX = 0, lastY = 0;

  function plotLayoutBase(extra = {}) {
    return {
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#faf9f6",
      font: { family: "Segoe UI, Malgun Gothic, Arial, sans-serif", color: "#3d4d61", size: 11 },
      margin: { l: 50, r: 16, t: 18, b: 36 },
      ...extra,
      xaxis: { gridcolor: "#e6e4dc", zerolinecolor: "#c8c5ba", linecolor: "#d9d7ce", ...(extra.xaxis || {}) },
      yaxis: { gridcolor: "#e6e4dc", zerolinecolor: "#c8c5ba", linecolor: "#d9d7ce", ...(extra.yaxis || {}) },
    };
  }

  function showError(msg) {
    const el = document.getElementById("loadError");
    el.style.display = "block";
    el.innerHTML = msg;
  }

  function setupTabs() {
    document.querySelectorAll("nav.tabs button").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("nav.tabs button").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        const tab = btn.dataset.tab;
        document.getElementById("tab-" + tab).classList.add("active");
        if (tab === "mc") renderMcSuite(activeMcKey);
        if (tab === "fsw") renderWcetAndCert();
        if (tab === "replay") handleResize();
      });
    });
  }

  function makeHullLiveryTexture() {
    const c = document.createElement("canvas");
    c.width = 1024;
    c.height = 1024;
    const ctx = c.getContext("2d");

    // Clean aerospace white base with subtle vertical metallic sheen
    const grad = ctx.createLinearGradient(0, 0, 0, 1024);
    grad.addColorStop(0.0, "#eef2f7");
    grad.addColorStop(0.72, "#e5eaf0");
    grad.addColorStop(0.88, "#c8cfd8");
    grad.addColorStop(0.96, "#88919c");
    grad.addColorStop(1.0, "#4e5661"); // subtle re-entry thermal soot near engine skirt
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 1024, 1024);

    // Subtle tank weld seams & ring bands
    ctx.strokeStyle = "rgba(17, 28, 45, 0.14)";
    ctx.lineWidth = 2;
    [130, 290, 480, 660, 820, 930].forEach((y) => {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(1024, y);
      ctx.stroke();
    });

    // Signature DM100 Oxford Blue & Aerospace Brass heritage bands
    ctx.fillStyle = "#002147";
    ctx.fillRect(0, 165, 1024, 34);
    ctx.fillStyle = "#c8a452";
    ctx.fillRect(0, 199, 1024, 8);
    ctx.fillRect(0, 159, 1024, 5);

    // Subtle dark cable raceway strip down one meridian
    ctx.fillStyle = "#1b2534";
    ctx.fillRect(496, 95, 32, 890);

    // Crisp vertical DM100-R lettering on opposite faces
    ctx.save();
    ctx.fillStyle = "#002147";
    ctx.font = "700 54px 'Segoe UI', Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const chars = ["D", "M", "1", "0", "0", "-", "R"];
    [256, 768].forEach((cx) => {
      chars.forEach((ch, idx) => {
        ctx.fillText(ch, cx, 315 + idx * 62);
      });
    });
    ctx.restore();

    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = 8;
    return tex;
  }

  function makePlumeGradientTexture(stops) {
    const c = document.createElement("canvas");
    c.width = 64;
    c.height = 256;
    const ctx = c.getContext("2d");
    // In LatheGeometry (y=0 top -> y=-L bottom), UV v=0 is first point (y=0 nozzle exit), v=1 is tip.
    // Canvas y=0 maps to UV v=1 (tip), canvas y=256 maps to UV v=0 (nozzle exit).
    const grad = ctx.createLinearGradient(0, 256, 0, 0);
    stops.forEach(([pos, col]) => grad.addColorStop(pos, col));
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 256);
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    return tex;
  }

  function makeRadialGlowTexture(innerColor, midColor) {
    const c = document.createElement("canvas");
    c.width = 256;
    c.height = 256;
    const ctx = c.getContext("2d");
    const g = ctx.createRadialGradient(128, 128, 4, 128, 128, 126);
    g.addColorStop(0.0, innerColor);
    g.addColorStop(0.35, midColor);
    g.addColorStop(1.0, "rgba(0,0,0,0)");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, 256, 256);
    return new THREE.CanvasTexture(c);
  }

  function buildOceanWaterMaterial() {
    oceanUniforms = {
      uTime: { value: 0.0 },
      uSunDir: { value: new THREE.Vector3(0.48, 0.62, 0.42).normalize() },
      uCamY: { value: 40.0 },
      uWaveOrigin: { value: new THREE.Vector2(0, 0) },
      uSpace: { value: 0.0 },
    };
    return new THREE.ShaderMaterial({
      uniforms: oceanUniforms,
      fog: false,
      vertexShader: [
        "varying vec2 vRelXZ;",
        "void main() {",
        "  // PlaneGeometry rotated -PI/2 around X maps local (x, y) -> world offset (x, -y)",
        "  vRelXZ = vec2(position.x, -position.y);",
        "  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);",
        "}",
      ].join("\n"),
      fragmentShader: [
        "varying vec2 vRelXZ;",
        "uniform float uTime;",
        "uniform vec3 uSunDir;",
        "uniform float uCamY;",
        "uniform vec2 uWaveOrigin;",
        "uniform float uSpace;",
        "const float K = 0.0015339807878856412;", // exact 2*PI / 4096.0 -> seamless infinite wrap!
        "float waveH(vec2 p, float t) {",
        "  float h = 0.0;",
        "  h += sin(dot(p, vec2(55.0, 34.0) * K) + t * 0.95) * 0.42;",
        "  h += sin(dot(p, vec2(-28.0, 76.0) * K) + t * 1.25) * 0.30;",
        "  h += sin(dot(p, vec2(136.0, -110.0) * K) + t * 1.75) * 0.14;",
        "  h += sin(dot(p, vec2(-221.0, -169.0) * K) + t * 2.15) * 0.08;",
        "  h += sin(dot(p, vec2(371.0, 267.0) * K) - t * 2.60) * 0.04;",
        "  return h;",
        "}",
        "void main() {",
        "  vec2 p = vRelXZ + uWaveOrigin;",
        "  vec3 viewVec = vec3(-vRelXZ.x, uCamY, -vRelXZ.y);",
        "  float dist = length(viewVec);",
        "  vec3 V = viewVec / max(dist, 0.001);",
        "  float eps = 0.45;",
        "  float h0 = waveH(p, uTime);",
        "  float hx = waveH(p + vec2(eps, 0.0), uTime);",
        "  float hz = waveH(p + vec2(0.0, eps), uTime);",
        "  float detailFade = 1.0 / (1.0 + dist * 0.0018);",
        "  vec3 N = normalize(vec3((h0 - hx) * 0.24 * detailFade, 1.0, (h0 - hz) * 0.24 * detailFade));",
        "  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.6);",
        "  vec3 deepWater = vec3(0.025, 0.095, 0.175);",
        "  vec3 shallowCrest = vec3(0.055, 0.175, 0.285);",
        "  vec3 waterBase = mix(deepWater, shallowCrest, clamp(h0 * 0.45 + 0.5, 0.0, 1.0));",
        "  vec3 skyRefl = mix(vec3(0.28, 0.42, 0.56), vec3(0.03, 0.07, 0.14), uSpace);",
        "  vec3 col = mix(waterBase, skyRefl, clamp(fresnel * 0.82 + 0.08, 0.0, 0.88));",
        "  vec3 H = normalize(uSunDir + V);",
        "  float spec = pow(max(dot(N, H), 0.0), 110.0) * 0.55 * detailFade;",
        "  col += vec3(1.0, 0.93, 0.80) * spec;",
        "  vec3 horizonCol = mix(vec3(0.36, 0.49, 0.62), vec3(0.045, 0.125, 0.24), uSpace);",
        "  float fogAmt = 1.0 - exp(-dist * mix(0.00022, 0.000005, uSpace));",
        "  col = mix(col, horizonCol, clamp(fogAmt, 0.0, 1.0));",
        "  gl_FragColor = vec4(col, 1.0);",
        "}",
      ].join("\n"),
    });
  }

  function makeBargeDeckTexture() {
    const c = document.createElement("canvas");
    c.width = 1024;
    c.height = 512;
    const ctx = c.getContext("2d");

    // Weathered dark maritime steel deck
    ctx.fillStyle = "#1f2a38";
    ctx.fillRect(0, 0, 1024, 512);

    // Steel plate panel grid
    ctx.strokeStyle = "rgba(255, 255, 255, 0.045)";
    ctx.lineWidth = 2;
    for (let x = 0; x <= 1024; x += 64) {
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 512); ctx.stroke();
    }
    for (let y = 0; y <= 512; y += 64) {
      ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(1024, y); ctx.stroke();
    }

    // Subtle dark scorch patina around center bullseye
    const scorch = ctx.createRadialGradient(512, 256, 20, 512, 256, 210);
    scorch.addColorStop(0, "rgba(8, 12, 18, 0.55)");
    scorch.addColorStop(1, "rgba(8, 12, 18, 0)");
    ctx.fillStyle = scorch;
    ctx.fillRect(0, 0, 1024, 512);

    // Perimeter yellow/brass safety border
    ctx.strokeStyle = "#c8a452";
    ctx.lineWidth = 8;
    ctx.strokeRect(20, 20, 984, 472);

    // Concentric aerospace landing target rings & crosshairs
    ctx.strokeStyle = "#e0be69";
    ctx.lineWidth = 10;
    ctx.beginPath(); ctx.arc(512, 256, 156, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = "rgba(224, 190, 105, 0.55)";
    ctx.lineWidth = 4;
    ctx.beginPath(); ctx.arc(512, 256, 86, 0, Math.PI * 2); ctx.stroke();

    // Target crosshairs
    ctx.strokeStyle = "rgba(240, 232, 210, 0.5)";
    ctx.lineWidth = 4;
    [[512 - 190, 256, 512 - 96, 256], [512 + 96, 256, 512 + 190, 256],
     [512, 256 - 190, 512, 256 - 96], [512, 256 + 96, 512, 256 + 190]].forEach(([x1, y1, x2, y2]) => {
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    });

    // Center X landing mark
    ctx.strokeStyle = "#f4f1e8";
    ctx.lineWidth = 11;
    ctx.beginPath(); ctx.moveTo(476, 220); ctx.lineTo(548, 292); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(548, 220); ctx.lineTo(476, 292); ctx.stroke();

    // Deck callsign stencils
    ctx.fillStyle = "rgba(244, 241, 232, 0.78)";
    ctx.font = "700 32px 'Segoe UI', Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("DM100-R", 175, 266);
    ctx.fillText("ASDS-01", 849, 266);

    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = 8;
    return tex;
  }

  function makeLandingPadTexture(label = "LZ-1") {
    const c = document.createElement("canvas");
    c.width = 1024;
    c.height = 1024;
    const ctx = c.getContext("2d");

    // Concrete apron
    ctx.fillStyle = "#48515c";
    ctx.fillRect(0, 0, 1024, 1024);

    // Subtle concrete radial slabs & exhaust scorch
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.lineWidth = 2;
    for (let i = 0; i < 16; i++) {
      const a = (i * Math.PI) / 8;
      ctx.beginPath();
      ctx.moveTo(512, 512);
      ctx.lineTo(512 + Math.cos(a) * 512, 512 + Math.sin(a) * 512);
      ctx.stroke();
    }
    const scorch = ctx.createRadialGradient(512, 512, 18, 512, 512, 340);
    scorch.addColorStop(0, "rgba(18, 21, 26, 0.65)");
    scorch.addColorStop(0.6, "rgba(28, 32, 38, 0.25)");
    scorch.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = scorch;
    ctx.fillRect(0, 0, 1024, 1024);

    // Outer brass safety perimeter + crisp white inner circle
    ctx.strokeStyle = "#c8a452";
    ctx.lineWidth = 14;
    ctx.beginPath(); ctx.arc(512, 512, 460, 0, Math.PI * 2); ctx.stroke();
    ctx.strokeStyle = "#ece9e1";
    ctx.lineWidth = 10;
    ctx.beginPath(); ctx.arc(512, 512, 235, 0, Math.PI * 2); ctx.stroke();

    // Crosshairs & LZ-1 mark
    ctx.strokeStyle = "rgba(236, 233, 225, 0.72)";
    ctx.lineWidth = 7;
    [[110, 512, 220, 512], [804, 512, 914, 512], [512, 110, 512, 220], [512, 804, 512, 914]].forEach(([x1, y1, x2, y2]) => {
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
    });
    ctx.fillStyle = "#f5f3ec";
    ctx.font = "700 104px 'Segoe UI', Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, 512, 512);

    const tex = new THREE.CanvasTexture(c);
    tex.anisotropy = 8;
    return tex;
  }

  function buildSkyAndStars() {
    skyUniforms = {
      uSpace: { value: 0.0 },
      uMars: { value: 0.0 },
      uSunDir: { value: new THREE.Vector3(0.48, 0.62, 0.42).normalize() },
    };
    const skyMat = new THREE.ShaderMaterial({
      uniforms: skyUniforms,
      side: THREE.BackSide,
      depthWrite: false,
      fog: false,
      vertexShader: [
        "varying vec3 vDir;",
        "void main() {",
        "  vDir = normalize(position);",
        "  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);",
        "}",
      ].join("\n"),
      fragmentShader: [
        "varying vec3 vDir;",
        "uniform float uSpace;",
        "uniform float uMars;",
        "uniform vec3 uSunDir;",
        "void main() {",
        "  float h = clamp(vDir.y, -0.25, 1.0);",
        "  float ht = clamp(h, 0.0, 1.0);",
        "  vec3 earthZenith = vec3(0.035, 0.105, 0.215);",
        "  vec3 earthMid = vec3(0.105, 0.235, 0.395);",
        "  vec3 earthHorizon = vec3(0.36, 0.49, 0.62);",
        "  vec3 dayCol = mix(earthHorizon, earthMid, pow(ht, 0.42));",
        "  dayCol = mix(dayCol, earthZenith, pow(ht, 1.15));",
        "  vec3 spaceZenith = vec3(0.008, 0.014, 0.028);",
        "  vec3 spaceLimb = vec3(0.055, 0.155, 0.30);",
        "  vec3 spaceCol = mix(spaceLimb, spaceZenith, smoothstep(-0.08, 0.24, h));",
        "  vec3 col = mix(dayCol, spaceCol, uSpace);",
        "  vec3 marsCol = mix(vec3(0.45, 0.23, 0.14), vec3(0.11, 0.05, 0.03), pow(ht, 0.6));",
        "  col = mix(col, marsCol, uMars);",
        "  float sunGlow = pow(max(dot(normalize(vDir), uSunDir), 0.0), 28.0);",
        "  col += vec3(1.0, 0.92, 0.78) * sunGlow * mix(0.28, 0.10, uSpace);",
        "  if (h < 0.0) {",
        "    vec3 groundBelow = mix(vec3(0.03, 0.08, 0.15), vec3(0.015, 0.04, 0.09), uSpace);",
        "    col = mix(col, groundBelow, smoothstep(0.0, -0.18, h));",
        "  }",
        "  gl_FragColor = vec4(col, 1.0);",
        "}",
      ].join("\n"),
    });
    skyDomeMesh = new THREE.Mesh(new THREE.SphereGeometry(240000, 32, 20), skyMat);
    skyDomeMesh.renderOrder = -10;
    scene.add(skyDomeMesh);

    // Subtle 3D starfield that fades in smoothly as vehicle climbs above 20 km
    const starCount = 1400;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      // Deterministic golden-angle Fibonacci sphere distribution
      const u = ((i + 0.5) / starCount) * 2.0 - 1.0;
      const phi = i * 2.399963229728653;
      const rHor = Math.sqrt(Math.max(0, 1.0 - u * u));
      const R = 195000;
      starPos[i * 3] = R * rHor * Math.cos(phi);
      starPos[i * 3 + 1] = R * u;
      starPos[i * 3 + 2] = R * rHor * Math.sin(phi);
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute("position", new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0xe6effa,
      size: 1.5,
      sizeAttenuation: false,
      transparent: true,
      opacity: 0.0,
      fog: false,
      depthWrite: false,
    });
    starPoints = new THREE.Points(starGeo, starMat);
    starPoints.renderOrder = -9;
    scene.add(starPoints);
  }

  function initThree() {
    const container = document.getElementById("viewport3d");
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0b1c33);
    envFog = new THREE.FogExp2(0x3a546e, 0.000045);
    scene.fog = envFog;

    camera = new THREE.PerspectiveCamera(46, container.clientWidth / container.clientHeight, 0.25, 500000);
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);

    // Physically natural aerospace lighting (no neon-cyan rim glare)
    const hemi = new THREE.HemisphereLight(0xbcd6f2, 0x1a2838, 0.82);
    scene.add(hemi);
    const sun = new THREE.DirectionalLight(0xfff5e4, 1.55);
    sun.position.set(180, 240, 155);
    scene.add(sun);
    const fill = new THREE.DirectionalLight(0x88a8cc, 0.35);
    fill.position.set(-150, 90, -130);
    scene.add(fill);

    buildSkyAndStars();

    envGroup = new THREE.Group();
    scene.add(envGroup);

    buildRocketMesh();

    // Pointer orbit controls
    const dom = renderer.domElement;
    dom.addEventListener("pointerdown", (e) => {
      dragging = true; lastX = e.clientX; lastY = e.clientY;
    });
    window.addEventListener("pointerup", () => { dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX; lastY = e.clientY;
      orbitTheta -= dx * 0.007;
      orbitPhi = Math.max(0.14, Math.min(1.52, orbitPhi - dy * 0.007));
    });
    dom.addEventListener("wheel", (e) => {
      e.preventDefault();
      orbitRadius = Math.max(18, Math.min(45000, orbitRadius * (1 + e.deltaY * 0.0012)));
    }, { passive: false });

    window.addEventListener("resize", handleResize);
  }

  function handleResize() {
    if (!renderer) return;
    const c = document.getElementById("viewport3d");
    if (!c || c.clientWidth === 0) return;
    camera.aspect = c.clientWidth / c.clientHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(c.clientWidth, c.clientHeight);
  }

  function makeOgiveGeometry(radius, height, segs = 28) {
    const pts = [];
    for (let i = 0; i <= 14; i++) {
      const t = i / 14; // 0 = base, 1 = nose tip
      const r = radius * Math.pow(Math.max(0, Math.cos(t * Math.PI * 0.5)), 0.85);
      pts.push(new THREE.Vector2(Math.max(0.01, r), t * height));
    }
    return new THREE.LatheGeometry(pts, segs);
  }

  function makeBellNozzleGeometry(rThroat, rExit, height, segs = 20) {
    // Runs from y=0 (throat) down to y=-height (bell exit)
    const pts = [];
    for (let i = 0; i <= 10; i++) {
      const t = i / 10;
      const r = rThroat + (rExit - rThroat) * Math.pow(t, 0.62);
      pts.push(new THREE.Vector2(r, -t * height));
    }
    return new THREE.LatheGeometry(pts, segs);
  }

  function buildRocketMesh() {
    // Rocket local frame in Three.js: origin = geometric hull base (station 0.0 m),
    // +Y is rocket nose (+Z ENU!), X=East, Z=-North.
    rocketGroup = new THREE.Group();
    const liveryTex = makeHullLiveryTexture();
    const hullMat = new THREE.MeshStandardMaterial({ map: liveryTex, metalness: 0.18, roughness: 0.42 });
    const upperMat = new THREE.MeshStandardMaterial({ color: 0xedf1f6, metalness: 0.15, roughness: 0.38 });
    const carbonMat = new THREE.MeshStandardMaterial({ color: 0x1c2430, metalness: 0.45, roughness: 0.48 });
    const skirtMat = new THREE.MeshStandardMaterial({ color: 0x262e3a, metalness: 0.55, roughness: 0.45 });
    const nozzleMat = new THREE.MeshStandardMaterial({ color: 0x3b434e, metalness: 0.78, roughness: 0.30, side: THREE.DoubleSide });
    const titanMat = new THREE.MeshStandardMaterial({ color: 0x9aa6b5, metalness: 0.76, roughness: 0.28 });
    const chromeMat = new THREE.MeshStandardMaterial({ color: 0xcbd4e0, metalness: 0.85, roughness: 0.20 });

    // Booster tank body (21.6 m painted tank + 2.4 m carbon interstage = 24.0 m)
    const body = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 1.55, 21.6, 32), hullMat);
    body.position.y = 10.8;
    rocketGroup.add(body);

    // Carbon-composite interstage (station 21.6 .. 24.0 m, hollow dark top cavity)
    const interstage = new THREE.Mesh(new THREE.CylinderGeometry(1.57, 1.57, 2.4, 32, 1, true), carbonMat);
    interstage.position.y = 22.8;
    const interstageCap = new THREE.Mesh(
      new THREE.CircleGeometry(1.54, 28),
      new THREE.MeshStandardMaterial({ color: 0x0d1218, roughness: 0.92 })
    );
    interstageCap.rotation.x = -Math.PI / 2;
    interstageCap.position.y = 23.95;
    const sepRing = new THREE.Mesh(new THREE.TorusGeometry(1.57, 0.055, 10, 32), titanMat);
    sepRing.rotation.x = Math.PI / 2;
    sepRing.position.y = 23.98;
    rocketGroup.add(interstage, interstageCap, sepRing);

    // 4 Hot-gas RCS thruster pods on interstage + subtle flip-burn RCS puff jets
    rcsGroup = new THREE.Group();
    const rcsJetMat = new THREE.MeshBasicMaterial({
      color: 0xdbeafe,
      transparent: true,
      opacity: 0.52,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
      side: THREE.DoubleSide,
    });
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2 + Math.PI / 4;
      const pod = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.55, 0.22), carbonMat);
      pod.position.set(Math.cos(a) * 1.62, 23.1, Math.sin(a) * 1.62);
      pod.rotation.y = -a;
      rocketGroup.add(pod);

      const jetGeo = new THREE.LatheGeometry([
        new THREE.Vector2(0.05, 0),
        new THREE.Vector2(0.32, 1.4),
        new THREE.Vector2(0.55, 2.8),
      ], 12);
      const rcsMount = new THREE.Group();
      rcsMount.position.set(Math.cos(a) * 1.70, 23.1, Math.sin(a) * 1.70);
      rcsMount.rotation.y = -a;
      const jet = new THREE.Mesh(jetGeo, rcsJetMat);
      jet.rotation.z = -Math.PI / 2;
      rcsMount.add(jet);
      rcsGroup.add(rcsMount);
    }
    rcsGroup.visible = false;
    rocketGroup.add(rcsGroup);

    // Upper stage + smooth ogive fairing (station 24.0 .. 33.2 m, hidden after stage separation)
    upperMesh = new THREE.Group();
    const upBody = new THREE.Mesh(new THREE.CylinderGeometry(1.53, 1.55, 5.2, 32), upperMat);
    upBody.position.y = 26.6;
    const upBand = new THREE.Mesh(
      new THREE.CylinderGeometry(1.545, 1.545, 0.36, 32),
      new THREE.MeshStandardMaterial({ color: 0x002147, roughness: 0.45 })
    );
    upBand.position.y = 28.9;
    const fairing = new THREE.Mesh(makeOgiveGeometry(1.54, 4.0, 32), upperMat);
    fairing.position.y = 29.2;
    upperMesh.add(upBody, upBand, fairing);
    rocketGroup.add(upperMesh);

    // Octoweb thermal skirt + 7 Methalox engine bells (1 center + 6 outer ring)
    const skirt = new THREE.Mesh(new THREE.CylinderGeometry(1.57, 1.42, 1.05, 32), skirtMat);
    skirt.position.y = 0.48;
    const baseShield = new THREE.Mesh(new THREE.CylinderGeometry(1.40, 1.40, 0.14, 28), carbonMat);
    baseShield.position.y = 0.02;
    rocketGroup.add(skirt, baseShield);

    const bellGeo = makeBellNozzleGeometry(0.16, 0.34, 0.62, 18);
    const centerBell = new THREE.Mesh(bellGeo, nozzleMat);
    centerBell.position.y = 0.0;
    rocketGroup.add(centerBell);
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3;
      const b = new THREE.Mesh(bellGeo, nozzleMat);
      b.position.set(Math.cos(a) * 0.86, 0.04, Math.sin(a) * 0.86);
      rocketGroup.add(b);
    }

    // 4 Pivoted Titanium Waffle Grid Fins at station 22.4 m (unfold 0 -> 90 deg + deflect)
    finGroup = new THREE.Group();
    finFoldPivots = [];
    finDeflectPivots = [];
    const finFrameMat = new THREE.MeshStandardMaterial({ color: 0xa6b2c2, metalness: 0.78, roughness: 0.28 });
    const finGridMat = new THREE.MeshStandardMaterial({ color: 0x6f7c8e, metalness: 0.74, roughness: 0.34 });
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      const mount = new THREE.Group();
      mount.position.set(Math.cos(a) * 1.58, 22.4, Math.sin(a) * 1.58);
      mount.rotation.y = -a;

      const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.21, 0.42, 14), carbonMat);
      collar.rotation.z = Math.PI / 2;
      collar.position.set(0.08, 0, 0);
      mount.add(collar);

      const foldPivot = new THREE.Group();
      foldPivot.rotation.z = -Math.PI / 2;
      mount.add(foldPivot);
      finFoldPivots.push(foldPivot);

      const deflectPivot = new THREE.Group();
      foldPivot.add(deflectPivot);
      finDeflectPivots.push(deflectPivot);

      const span = 1.75, chord = 1.32, depth = 0.24, bar = 0.085;
      const xOff = 0.22;
      const sideL = new THREE.Mesh(new THREE.BoxGeometry(span, depth, bar), finFrameMat);
      sideL.position.set(xOff + span * 0.5, 0, -chord * 0.5);
      const sideR = new THREE.Mesh(new THREE.BoxGeometry(span, depth, bar), finFrameMat);
      sideR.position.set(xOff + span * 0.5, 0, chord * 0.5);
      const tipBar = new THREE.Mesh(new THREE.BoxGeometry(bar, depth, chord + bar), finFrameMat);
      tipBar.position.set(xOff + span, 0, 0);
      const rootBar = new THREE.Mesh(new THREE.BoxGeometry(bar, depth, chord + bar), finFrameMat);
      rootBar.position.set(xOff, 0, 0);
      deflectPivot.add(sideL, sideR, tipBar, rootBar);

      for (let k = 1; k <= 3; k++) {
        const ribC = new THREE.Mesh(new THREE.BoxGeometry(0.055, depth * 0.88, chord), finGridMat);
        ribC.position.set(xOff + (span * k) / 4, 0, 0);
        deflectPivot.add(ribC);
        const ribS = new THREE.Mesh(new THREE.BoxGeometry(span, depth * 0.88, 0.055), finGridMat);
        ribS.position.set(xOff + span * 0.5, 0, -chord * 0.5 + (chord * k) / 4);
        deflectPivot.add(ribS);
      }
      finGroup.add(mount);
    }
    rocketGroup.add(finGroup);

    // 4 Tapered Carbon Aero-Faired Landing Legs + Telescoping Pistons (anchor r=1.55 m, y=1.15 m)
    legGroup = new THREE.Group();
    legPivots = [];
    const legLen = Math.hypot(2.42, 2.08); // 3.19 m -> foot kisses deck cleanly at y=-0.93 m
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      const mount = new THREE.Group();
      mount.position.set(Math.cos(a) * 1.55, 1.15, Math.sin(a) * 1.55);
      mount.rotation.y = -a;
      const pivot = new THREE.Group();
      pivot.rotation.z = Math.PI; // stowed flush upward along booster hull

      // Sleek tapered aero leg fairing
      const fairingLeg = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.28, legLen * 0.94, 8), carbonMat);
      fairingLeg.scale.set(0.65, 1.0, 1.35);
      fairingLeg.position.y = -legLen * 0.48;
      // Telescoping chrome hydraulic damper rod inside leg
      const piston = new THREE.Mesh(new THREE.CylinderGeometry(0.065, 0.065, legLen * 0.86, 10), chromeMat);
      piston.position.set(-0.18, -legLen * 0.45, 0);
      piston.rotation.z = 0.14;
      // Articulated titanium footpad
      const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.32, 0.44, 0.14, 8), titanMat);
      foot.position.y = -legLen;
      pivot.add(fairingLeg, piston, foot);
      mount.add(pivot);
      legPivots.push(pivot);
      legGroup.add(mount);
    }
    rocketGroup.add(legGroup);

    // Legless catch-pin ring (only shown for optional tower catch scenes)
    pinRingMesh = new THREE.Group();
    const ring = new THREE.Mesh(new THREE.TorusGeometry(1.66, 0.16, 12, 28), titanMat);
    ring.rotation.x = Math.PI / 2;
    ring.position.y = 23.2;
    const pinL = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.14, 0.95, 12), titanMat);
    pinL.rotation.z = Math.PI / 2;
    pinL.position.set(-1.95, 23.2, 0);
    const pinR = pinL.clone();
    pinR.position.set(1.95, 23.2, 0);
    pinRingMesh.add(ring, pinL, pinR);
    rocketGroup.add(pinRingMesh);

    // ===== STAGE 1 MULTI-LAYER METHALOX EXHAUST PLUME (STRICTLY POINTING DOWNWARD -Y!) =====
    plumeGroup = new THREE.Group();
    plumeGroup.position.y = -0.58; // exact exit plane of the 7 Methalox engine bells

    const outerPlumeGeo = new THREE.LatheGeometry([
      new THREE.Vector2(0.55, 0.0),
      new THREE.Vector2(1.18, -2.2),
      new THREE.Vector2(1.22, -6.2),
      new THREE.Vector2(0.88, -11.4),
      new THREE.Vector2(0.40, -16.2),
      new THREE.Vector2(0.04, -19.5),
    ], 24);
    const outerPlumeTex = makePlumeGradientTexture([
      [0.0, "rgba(255, 252, 240, 0.96)"],
      [0.18, "rgba(255, 198, 108, 0.88)"],
      [0.48, "rgba(255, 134, 48, 0.56)"],
      [0.78, "rgba(190, 96, 145, 0.22)"],
      [1.0, "rgba(80, 60, 140, 0.0)"],
    ]);
    plumeOuterMesh = new THREE.Mesh(
      outerPlumeGeo,
      new THREE.MeshBasicMaterial({
        map: outerPlumeTex,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    plumeGroup.add(plumeOuterMesh);

    const corePlumeGeo = new THREE.LatheGeometry([
      new THREE.Vector2(0.32, 0.0),
      new THREE.Vector2(0.54, -1.8),
      new THREE.Vector2(0.42, -5.0),
      new THREE.Vector2(0.22, -8.8),
      new THREE.Vector2(0.02, -11.5),
    ], 20);
    const corePlumeTex = makePlumeGradientTexture([
      [0.0, "rgba(255, 255, 255, 1.0)"],
      [0.35, "rgba(220, 242, 255, 0.92)"],
      [0.75, "rgba(255, 200, 120, 0.42)"],
      [1.0, "rgba(255, 160, 70, 0.0)"],
    ]);
    plumeCoreMesh = new THREE.Mesh(
      corePlumeGeo,
      new THREE.MeshBasicMaterial({
        map: corePlumeTex,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    plumeGroup.add(plumeCoreMesh);

    // 3 Supersonic Methalox Mach shock diamonds along exhaust centerline (-Y)
    const diamondMat = new THREE.MeshBasicMaterial({
      color: 0xe8f6ff,
      transparent: true,
      opacity: 0.72,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    [[-1.6, 0.44, 0.78], [-3.8, 0.36, 0.68], [-6.1, 0.26, 0.56]].forEach(([yy, rx, ry]) => {
      const dm = new THREE.Mesh(new THREE.OctahedronGeometry(1.0, 1), diamondMat);
      dm.scale.set(rx, ry, rx);
      dm.position.y = yy;
      plumeGroup.add(dm);
    });

    // Dynamic warm exhaust light illuminating pad/barge & legs during terminal burn
    plumeLight = new THREE.PointLight(0xffaa55, 0.0, 150, 1.6);
    plumeLight.position.y = -3.2;
    plumeGroup.add(plumeLight);

    plumeGroup.visible = false;
    rocketGroup.add(plumeGroup);

    scene.add(rocketGroup);

    // ===== INDEPENDENT FREE-FLYING STAGE 2 + VACUUM METHALOX ENGINE PLUME (-Y BACKWARD!) =====
    // Origin = Stage 2 CoM at station 28.0 m (spans [-4.0, +5.2] m matching attached upperMesh)
    stage2Group = new THREE.Group();
    const s2Body = new THREE.Mesh(new THREE.CylinderGeometry(1.53, 1.55, 5.2, 32), upperMat);
    s2Body.position.y = -1.4;
    const s2Band = new THREE.Mesh(
      new THREE.CylinderGeometry(1.545, 1.545, 0.36, 32),
      new THREE.MeshStandardMaterial({ color: 0x002147, roughness: 0.45 })
    );
    s2Band.position.y = 0.9;
    const s2Fairing = new THREE.Mesh(makeOgiveGeometry(1.54, 4.0, 32), upperMat);
    s2Fairing.position.y = 1.2;

    // Radiatively-cooled vacuum engine bell extending downward from y = -4.0 to y = -5.55
    stage2NozzleMat = new THREE.MeshStandardMaterial({
      color: 0x3b424c,
      emissive: new THREE.Color(0x000000),
      emissiveIntensity: 0.0,
      metalness: 0.72,
      roughness: 0.35,
      side: THREE.DoubleSide,
    });
    const s2Nozzle = new THREE.Mesh(makeBellNozzleGeometry(0.32, 1.04, 1.55, 24), stage2NozzleMat);
    s2Nozzle.position.y = -4.0;

    // Under-expanded vacuum exhaust bell STRICTLY extending backward (-Y: y=0 down to y=-26 m)
    stage2PlumeGroup = new THREE.Group();
    stage2PlumeGroup.position.y = -5.45;
    const s2OuterGeo = new THREE.LatheGeometry([
      new THREE.Vector2(0.95, 0.0),
      new THREE.Vector2(2.05, -3.5),
      new THREE.Vector2(3.35, -9.2),
      new THREE.Vector2(4.45, -16.8),
      new THREE.Vector2(5.10, -24.5),
      new THREE.Vector2(5.30, -27.5),
    ], 28);
    const s2OuterTex = makePlumeGradientTexture([
      [0.0, "rgba(255, 224, 178, 0.85)"],
      [0.14, "rgba(186, 222, 255, 0.52)"],
      [0.45, "rgba(148, 184, 245, 0.22)"],
      [0.80, "rgba(120, 148, 220, 0.06)"],
      [1.0, "rgba(90, 110, 190, 0.0)"],
    ]);
    const s2Outer = new THREE.Mesh(
      s2OuterGeo,
      new THREE.MeshBasicMaterial({
        map: s2OuterTex,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    const s2CoreGeo = new THREE.LatheGeometry([
      new THREE.Vector2(0.55, 0.0),
      new THREE.Vector2(0.95, -2.5),
      new THREE.Vector2(1.15, -6.5),
      new THREE.Vector2(0.65, -11.5),
      new THREE.Vector2(0.05, -15.0),
    ], 20);
    const s2CoreTex = makePlumeGradientTexture([
      [0.0, "rgba(255, 245, 228, 0.95)"],
      [0.35, "rgba(215, 236, 255, 0.62)"],
      [0.85, "rgba(160, 200, 255, 0.10)"],
      [1.0, "rgba(140, 180, 255, 0.0)"],
    ]);
    const s2Core = new THREE.Mesh(
      s2CoreGeo,
      new THREE.MeshBasicMaterial({
        map: s2CoreTex,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        side: THREE.DoubleSide,
      })
    );
    stage2PlumeGroup.add(s2Outer, s2Core);
    stage2PlumeGroup.visible = false;

    stage2Group.add(s2Body, s2Band, s2Fairing, s2Nozzle, stage2PlumeGroup);
    stage2Group.visible = false;
    scene.add(stage2Group);
  }

  function enuToThree(p, originXY) {
    // Map ENU (x=East, y=North, z=Up) -> Three.js (X=East, Y=Up, Z=-North)
    return new THREE.Vector3(p[0] - originXY[0], p[2], -(p[1] - originXY[1]));
  }

  function disposeObjectTree(obj) {
    obj.traverse((child) => {
      if (child.geometry) child.geometry.dispose();
      if (child.material) {
        const mats = Array.isArray(child.material) ? child.material : [child.material];
        mats.forEach((m) => {
          if (m.map) m.map.dispose();
          m.dispose();
        });
      }
    });
  }

  function buildEnvironment(mission) {
    while (envGroup.children.length > 0) {
      const ch = envGroup.children[0];
      envGroup.remove(ch);
      disposeObjectTree(ch);
    }
    bargeMesh = null;
    leftArmMesh = null;
    rightArmMesh = null;
    carriageMesh = null;
    oceanMesh = null;
    oceanUniforms = null;
    impingementMesh = null;

    const env = mission.environment;
    const originXY = mission.target_xy || [0, 0];
    activeLaunchPos3 = mission.frames.length ? enuToThree(mission.frames[0].p, originXY) : new THREE.Vector3(0, 0, 0);
    if (skyUniforms) {
      skyUniforms.uMars.value = env === "mars_crater" ? 1.0 : 0.0;
    }

    if (env === "mars_crater") {
      scene.background = new THREE.Color(0x2d170e);
      if (envFog) envFog.color.setHex(0x6e3a24);
      const ground = new THREE.Mesh(
        new THREE.PlaneGeometry(80000, 80000),
        new THREE.MeshStandardMaterial({ color: 0x7a3a22, roughness: 0.96 })
      );
      ground.rotation.x = -Math.PI / 2;
      envGroup.add(ground);
      const pad = new THREE.Mesh(
        new THREE.RingGeometry(1.5, 12, 36),
        new THREE.MeshBasicMaterial({ color: 0xfdba74, side: THREE.DoubleSide })
      );
      pad.rotation.x = -Math.PI / 2;
      pad.position.y = 0.15;
      envGroup.add(pad);
    } else if (env === "asds_ocean") {
      scene.background = new THREE.Color(0x162d47);
      if (envFog) envFog.color.setHex(0x4e6c88);
      oceanMesh = new THREE.Mesh(
        new THREE.PlaneGeometry(180000, 180000),
        buildOceanWaterMaterial()
      );
      oceanMesh.rotation.x = -Math.PI / 2;
      envGroup.add(oceanMesh);

      // Coastal Launch Complex (LC-01) at actual liftoff site (358 km west of ASDS barge!)
      if (Math.hypot(activeLaunchPos3.x, activeLaunchPos3.z) > 120) {
        const lcGroup = new THREE.Group();
        lcGroup.position.set(activeLaunchPos3.x, 0, activeLaunchPos3.z);

        // Coastal headland landmass rising cleanly above the Atlantic shoreline
        const island = new THREE.Mesh(
          new THREE.CylinderGeometry(165, 220, 1.4, 48),
          new THREE.MeshStandardMaterial({ color: 0x1e2c26, roughness: 0.95, metalness: 0.02 })
        );
        island.position.y = -0.32;
        lcGroup.add(island);

        // Concrete launch apron & flame-trench pad (LC-01)
        const apron = new THREE.Mesh(
          new THREE.CylinderGeometry(52, 56, 0.24, 48),
          new THREE.MeshStandardMaterial({ color: 0x39424d, roughness: 0.90 })
        );
        apron.position.y = 0.44;
        lcGroup.add(apron);

        const lcPadTex = makeLandingPadTexture("LC-01");
        const lcPad = new THREE.Mesh(
          new THREE.CylinderGeometry(20, 21.5, 0.22, 48),
          [
            new THREE.MeshStandardMaterial({ color: 0x3a434e, roughness: 0.88 }),
            new THREE.MeshStandardMaterial({ map: lcPadTex, roughness: 0.86, metalness: 0.05 }),
            new THREE.MeshStandardMaterial({ color: 0x3a434e, roughness: 0.88 }),
          ]
        );
        lcPad.position.y = 0.56;
        lcGroup.add(lcPad);

        // Steel lattice umbilical launch tower right beside the rocket
        const steelMat = new THREE.MeshStandardMaterial({ color: 0x475567, metalness: 0.58, roughness: 0.46 });
        const towerBase = new THREE.Mesh(
          new THREE.BoxGeometry(10, 2.4, 10),
          new THREE.MeshStandardMaterial({ color: 0x454f5b, roughness: 0.88 })
        );
        towerBase.position.set(-14.5, 1.4, -10.5);
        lcGroup.add(towerBase);
        [[-1.8, -1.8], [1.8, -1.8], [-1.8, 1.8], [1.8, 1.8]].forEach(([cx, cz]) => {
          const col = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 37.0, 8), steelMat);
          col.position.set(-14.5 + cx, 20.0, -10.5 + cz);
          lcGroup.add(col);
        });
        for (let lv = 6; lv <= 36; lv += 6) {
          const ring = new THREE.Mesh(new THREE.BoxGeometry(4.2, 0.35, 4.2), steelMat);
          ring.position.set(-14.5, lv, -10.5);
          lcGroup.add(ring);
        }
        // Umbilical strongback swing arm pointing toward vehicle
        const arm = new THREE.Mesh(new THREE.BoxGeometry(11.5, 0.75, 1.1), steelMat);
        arm.position.set(-8.6, 26.0, -7.2);
        arm.rotation.y = -0.45;
        lcGroup.add(arm);
        const towerBeacon = new THREE.Mesh(
          new THREE.SphereGeometry(0.38, 10, 10),
          new THREE.MeshBasicMaterial({ color: 0xef4444 })
        );
        towerBeacon.position.set(-14.5, 39.2, -10.5);
        lcGroup.add(towerBeacon);

        // 4 Coastal lightning protection masts around LC-01
        const lMat = new THREE.MeshStandardMaterial({ color: 0x5d6a79, metalness: 0.55, roughness: 0.45 });
        const bMat = new THREE.MeshBasicMaterial({ color: 0xffd27d });
        [[-38, -38], [38, -38], [-38, 38], [38, 38]].forEach(([mx, mz]) => {
          const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.32, 34.0, 8), lMat);
          mast.position.set(mx, 17.4, mz);
          const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.34, 10, 10), bMat);
          lamp.position.set(mx, 34.7, mz);
          lcGroup.add(mast, lamp);
        });

        envGroup.add(lcGroup);
      }

      // Detailed 90 m x 52 m ASDS Autonomous Spaceport Drone Ship
      bargeMesh = new THREE.Group();
      const hullMat = new THREE.MeshStandardMaterial({ color: 0x16202c, metalness: 0.35, roughness: 0.72 });
      const deckTex = makeBargeDeckTexture();
      const deckMat = new THREE.MeshStandardMaterial({ map: deckTex, metalness: 0.18, roughness: 0.78 });
      const equipMat = new THREE.MeshStandardMaterial({ color: 0xd8dce2, metalness: 0.25, roughness: 0.55 });
      const wallMat = new THREE.MeshStandardMaterial({ color: 0x2a3647, metalness: 0.45, roughness: 0.60 });
      const beaconMat = new THREE.MeshBasicMaterial({ color: 0xffc65c });

      // Main barge hull + textured top deck
      const hull = new THREE.Mesh(new THREE.BoxGeometry(90, 4.4, 52), [
        hullMat, hullMat, deckMat, hullMat, hullMat, hullMat,
      ]);
      hull.position.y = -2.2;
      bargeMesh.add(hull);

      // Subtle white waterline & red lower boot-top stripe along barge perimeter
      const trim = new THREE.Mesh(
        new THREE.BoxGeometry(90.3, 0.38, 52.3),
        new THREE.MeshStandardMaterial({ color: 0xc8a452, roughness: 0.6 })
      );
      trim.position.y = -0.3;
      bargeMesh.add(trim);

      // 4 corner azimuth thruster housing pods + amber deck beacons
      [[-41, -22], [-41, 22], [41, -22], [41, 22]].forEach(([bx, bz]) => {
        const pod = new THREE.Mesh(new THREE.BoxGeometry(5.6, 2.2, 5.2), wallMat);
        pod.position.set(bx, 1.1, bz);
        const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.12, 0.15, 2.2, 8), wallMat);
        mast.position.set(bx, 3.2, bz);
        const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.32, 10, 10), beaconMat);
        lamp.position.set(bx, 4.35, bz);
        bargeMesh.add(pod, mast, lamp);
      });

      // Bow & stern protective blast walls + generator equipment containers
      [-37.5, 37.5].forEach((bx) => {
        const wall = new THREE.Mesh(new THREE.BoxGeometry(1.2, 4.2, 20), wallMat);
        wall.position.set(bx, 2.1, 0);
        const box = new THREE.Mesh(new THREE.BoxGeometry(4.2, 2.8, 9.0), equipMat);
        box.position.set(bx + (bx < 0 ? -3.2 : 3.2), 1.4, 0);
        bargeMesh.add(wall, box);
      });

      bargeMesh.position.set(0, 4.0, 0);
      envGroup.add(bargeMesh);
    } else {
      scene.background = new THREE.Color(0x162d47);
      if (envFog) envFog.color.setHex(0x4e6c88);
      const ground = new THREE.Mesh(
        new THREE.PlaneGeometry(160000, 160000),
        new THREE.MeshStandardMaterial({ color: 0x1a2632, roughness: 0.94, metalness: 0.04 })
      );
      ground.rotation.x = -Math.PI / 2;
      envGroup.add(ground);

      // Coastal concrete apron around LZ-1
      const apron = new THREE.Mesh(
        new THREE.CylinderGeometry(46, 48, 0.16, 48),
        new THREE.MeshStandardMaterial({ color: 0x333c46, roughness: 0.92 })
      );
      apron.position.y = 0.08;
      envGroup.add(apron);

      const padTex = makeLandingPadTexture();
      const pad = new THREE.Mesh(
        new THREE.CylinderGeometry(20, 21, 0.32, 48),
        [
          new THREE.MeshStandardMaterial({ color: 0x3a434e, roughness: 0.88 }),
          new THREE.MeshStandardMaterial({ map: padTex, roughness: 0.86, metalness: 0.05 }),
          new THREE.MeshStandardMaterial({ color: 0x3a434e, roughness: 0.88 }),
        ]
      );
      pad.position.y = 0.16;
      envGroup.add(pad);

      // 4 LZ-1 perimeter floodlight / telemetry masts + amber aviation beacons
      const mastMat = new THREE.MeshStandardMaterial({ color: 0x54606e, metalness: 0.6, roughness: 0.45 });
      const lampMat = new THREE.MeshBasicMaterial({ color: 0xffd27d });
      [[-32, -32], [32, -32], [-32, 32], [32, 32]].forEach(([mx, mz]) => {
        const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.30, 11.5, 10), mastMat);
        pole.position.set(mx, 5.75, mz);
        const head = new THREE.Mesh(new THREE.BoxGeometry(1.1, 0.55, 0.6), mastMat);
        head.position.set(mx, 11.6, mz);
        const lamp = new THREE.Mesh(new THREE.SphereGeometry(0.32, 10, 10), lampMat);
        lamp.position.set(mx, 12.1, mz);
        envGroup.add(pole, head, lamp);
      });

      // Distant launch umbilical / lightning-protection service tower with lattice collars & beacon
      if (env !== "chopstick_tower") {
        const towerGroup = new THREE.Group();
        towerGroup.position.set(-54, 0, -38);
        const steelMat = new THREE.MeshStandardMaterial({ color: 0x3b4858, metalness: 0.55, roughness: 0.50 });
        const sBase = new THREE.Mesh(
          new THREE.BoxGeometry(14, 3.2, 12),
          new THREE.MeshStandardMaterial({ color: 0x434d59, roughness: 0.88 })
        );
        sBase.position.y = 1.6;
        towerGroup.add(sBase);
        [[-1.8, -1.8], [1.8, -1.8], [-1.8, 1.8], [1.8, 1.8]].forEach(([cx, cz]) => {
          const col = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.22, 36.0, 8), steelMat);
          col.position.set(cx, 19.6, cz);
          towerGroup.add(col);
        });
        for (let lv = 6; lv <= 36; lv += 6) {
          const ring = new THREE.Mesh(new THREE.BoxGeometry(4.1, 0.35, 4.1), steelMat);
          ring.position.y = lv;
          towerGroup.add(ring);
        }
        const redBeacon = new THREE.Mesh(
          new THREE.SphereGeometry(0.38, 10, 10),
          new THREE.MeshBasicMaterial({ color: 0xef4444 })
        );
        redBeacon.position.y = 38.4;
        towerGroup.add(redBeacon);
        envGroup.add(towerGroup);
      }

      if (env === "chopstick_tower") {
        const towerMat = new THREE.MeshStandardMaterial({ color: 0x4b5c78, metalness: 0.72, roughness: 0.38 });
        const armMat = new THREE.MeshStandardMaterial({ color: 0xef4444, metalness: 0.55, roughness: 0.35 });
        const tower = new THREE.Mesh(new THREE.BoxGeometry(6.5, 48.0, 6.5), towerMat);
        tower.position.set(0, 24.0, -14.5);
        envGroup.add(tower);

        carriageMesh = new THREE.Mesh(new THREE.BoxGeometry(8.2, 3.2, 7.4), armMat);
        carriageMesh.position.set(0, 32.0, -11.5);
        envGroup.add(carriageMesh);

        leftArmMesh = new THREE.Mesh(new THREE.BoxGeometry(0.90, 1.35, 17.5), armMat);
        leftArmMesh.position.set(-2.95, 32.0, -2.5);
        rightArmMesh = new THREE.Mesh(new THREE.BoxGeometry(0.90, 1.35, 17.5), armMat);
        rightArmMesh.position.set(2.95, 32.0, -2.5);
        envGroup.add(leftArmMesh, rightArmMesh);
      }
    }

    // Subtle ground/deck exhaust impingement wash & glow ring
    const impTex = makeRadialGlowTexture("rgba(255, 226, 168, 0.78)", "rgba(255, 152, 68, 0.28)");
    impingementMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(24, 24),
      new THREE.MeshBasicMaterial({
        map: impTex,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        opacity: 0.0,
      })
    );
    impingementMesh.rotation.x = -Math.PI / 2;
    impingementMesh.position.y = 0.42;
    envGroup.add(impingementMesh);

    // Translucent 3D booster trajectory path (never visually dominates the rocket)
    const pts = mission.frames.map((f) => enuToThree(f.p, originXY));
    const trajGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const trajColor = env === "mars_crater" ? 0xf97316 : (env === "chopstick_tower" ? 0xf43f5e : 0x7eb8e8);
    trajLine = new THREE.Line(
      trajGeo,
      new THREE.LineBasicMaterial({ color: trajColor, transparent: true, opacity: 0.42 })
    );
    envGroup.add(trajLine);

    // Independent Stage 2 post-separation orbital insertion arc (aerospace brass)
    const s2Pts = mission.frames.filter((f) => f.up === 0 && f.up_p).map((f) => enuToThree(f.up_p, originXY));
    if (s2Pts.length >= 2) {
      const s2Geo = new THREE.BufferGeometry().setFromPoints(s2Pts);
      const s2Line = new THREE.Line(
        s2Geo,
        new THREE.LineBasicMaterial({ color: 0xd4af5a, transparent: true, opacity: 0.75 })
      );
      envGroup.add(s2Line);
    }
  }

  function interpFrame(frames, t) {
    if (!frames.length) return null;
    if (t <= frames[0].t) return frames[0];
    if (t >= frames[frames.length - 1].t) return frames[frames.length - 1];
    let lo = 0, hi = frames.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (frames[mid].t <= t) lo = mid; else hi = mid;
    }
    const a = frames[lo], b = frames[hi];
    const u = Math.max(0, Math.min(1, (t - a.t) / Math.max(1e-6, b.t - a.t)));
    const lerp = (x, y) => x + (y - x) * u;
    const lerpQuat = (qa, qb) => {
      if (!qa || !qb) return qa || qb;
      const dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
      const s = dot < 0 ? -1 : 1;
      const w = qa[0] + (s * qb[0] - qa[0]) * u;
      const x = qa[1] + (s * qb[1] - qa[1]) * u;
      const y = qa[2] + (s * qb[2] - qa[2]) * u;
      const z = qa[3] + (s * qb[3] - qa[3]) * u;
      const n = Math.hypot(w, x, y, z) || 1;
      return [w / n, x / n, y / n, z / n];
    };
    return {
      t,
      p: [lerp(a.p[0], b.p[0]), lerp(a.p[1], b.p[1]), lerp(a.p[2], b.p[2])],
      v: [lerp(a.v[0], b.v[0]), lerp(a.v[1], b.v[1]), lerp(a.v[2], b.v[2])],
      q: lerpQuat(a.q, b.q),
      spd: lerp(a.spd, b.spd),
      thr: lerp(a.thr, b.thr),
      eng: a.eng !== undefined ? a.eng : undefined,
      prop: lerp(a.prop, b.prop),
      gear: lerp(a.gear || 0, b.gear || 0),
      fin: lerp(a.fin || 0, b.fin || 0),
      fin_def: (a.fin_def || b.fin_def)
        ? [0, 1, 2, 3].map((k) => lerp((a.fin_def && a.fin_def[k]) || 0, (b.fin_def && b.fin_def[k]) || 0))
        : [0, 0, 0, 0],
      up: a.up,
      ph: a.ph,
      mach: a.mach !== undefined ? lerp(a.mach, b.mach) : undefined,
      dp: a.dp && b.dp ? [lerp(a.dp[0], b.dp[0]), lerp(a.dp[1], b.dp[1]), lerp(a.dp[2], b.dp[2])] : a.dp,
      dq: a.dq && b.dq ? lerpQuat(a.dq, b.dq) : a.dq,
      up_p: a.up_p && b.up_p ? [lerp(a.up_p[0], b.up_p[0]), lerp(a.up_p[1], b.up_p[1]), lerp(a.up_p[2], b.up_p[2])] : a.up_p,
      up_q: a.up_q && b.up_q ? lerpQuat(a.up_q, b.up_q) : a.up_q,
    };
  }

  function setMeshQuaternionEnu(mesh, qEnu) {
    // Convert ENU quaternion (w,x,y,z) where body +Z is nose to Three.js where body +Y is nose
    const [w, x, y, z] = qEnu;
    const n = Math.hypot(w, x, y, z) || 1;
    const qw = w / n, qx = x / n, qy = y / n, qz = z / n;
    const r00 = 1 - 2 * (qy * qy + qz * qz);
    const r10 = 2 * (qx * qy + qw * qz);
    const r20 = 2 * (qx * qz - qw * qy);
    const r02 = 2 * (qx * qz + qw * qy);
    const r12 = 2 * (qy * qz - qw * qx);
    const r22 = 1 - 2 * (qx * qx + qy * qy);

    const yAxis = new THREE.Vector3(r02, r22, -r12).normalize();
    const xAxis = new THREE.Vector3(r00, r20, -r10).normalize();
    const zAxis = new THREE.Vector3().crossVectors(xAxis, yAxis).normalize();
    xAxis.crossVectors(yAxis, zAxis).normalize();
    const m = new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis);
    mesh.quaternion.setFromRotationMatrix(m);
  }

  function selectMission(key) {
    activeMissionKey = key;
    const m = bundle.replays[key];
    document.querySelectorAll("#missionPills .pill").forEach((el) => {
      el.classList.toggle("active", el.dataset.key === key);
    });
    document.getElementById("missionTitle").textContent = m.title;
    document.getElementById("missionSubtitle").textContent = m.subtitle;
    document.getElementById("missionOutcome").textContent =
      (m.summary.passed ? "PASS · " : "FAIL · ") + String(m.summary.outcome).toUpperCase();

    const s = m.summary;
    const kpis = [
      { l: "Pos Error", v: s.pos_err_m.toFixed(3) + " m", cls: "ok" },
      { l: "Touchdown Vz", v: s.vz_m_s.toFixed(2) + " m/s", cls: "accent" },
      { l: "Tilt", v: s.tilt_deg.toFixed(2) + " deg", cls: "ok" },
      { l: "Prop Remain", v: s.prop_rem_kg.toFixed(0) + " kg", cls: "" },
    ];
    if (s.peak_tps_temp_k !== undefined && s.peak_tps_temp_k > 0) {
      kpis.push({ l: "Peak TPS", v: s.peak_tps_temp_k.toFixed(0) + " K", cls: "accent" });
    }
    if (s.stage2_orbit_inserted !== undefined) {
      const s2Txt = s.stage2_orbit_inserted
        ? `PASS (+${Number(s.stage2_rem_kg || 0).toFixed(0)} kg)`
        : "N/A";
      kpis.push({ l: "Stage 2 700km", v: s2Txt, cls: s.stage2_orbit_inserted ? "ok" : "" });
    } else if (s.arm_stroke_m !== undefined) {
      kpis.push({ l: "Arm Stroke", v: s.arm_stroke_m.toFixed(3) + " m", cls: "accent" });
      kpis.push({ l: "Pin Load", v: s.pin_load_kn.toFixed(1) + " kN", cls: "ok" });
    } else if (s.srp_ignition_mach !== undefined) {
      kpis.push({ l: "SRP Ignition", v: "Mach " + s.srp_ignition_mach.toFixed(2), cls: "mars" });
      kpis.push({ l: "Peak TPS", v: s.peak_tps_temp_k.toFixed(0) + " K", cls: "mars" });
    } else {
      kpis.push({ l: "Flight Time", v: s.flight_time_s.toFixed(1) + " s", cls: "" });
    }
    document.getElementById("missionKpis").innerHTML = kpis
      .map((k) => `<div class="kpi"><label>${k.l}</label><div class="val ${k.cls}">${k.v}</div></div>`)
      .join("");

    buildEnvironment(m);
    const sepFr = m.frames.find((x) => x.up === 0);
    activeSepTime = (m.environment !== "mars_crater" && sepFr) ? sepFr.t : null;
    const isMars = m.environment === "mars_crater";
    const btnSep = document.getElementById("btnStageSep");
    const btnFins = document.getElementById("btnEntryFins");
    if (btnSep) btnSep.disabled = isMars;
    if (btnFins) btnFins.textContent = isMars ? "Jump to SRP Ignition" : "Jump to Entry / Fins";
    const tMax = m.frames[m.frames.length - 1].t;
    simTime = Math.max(0, tMax - 24.0); // Start right at dramatic terminal burn/catch!
    document.getElementById("timeSlider").max = tMax;
    document.getElementById("timeSlider").value = simTime;
    orbitRadius = m.environment === "chopstick_tower" ? 68 : 88;
    renderTelemetryPlots(m);
  }

  function renderTelemetryPlots(m) {
    const ts = m.frames.map((f) => f.t);
    const alts = m.frames.map((f) => f.p[2] / 1000.0);
    const spds = m.frames.map((f) => f.spd);
    const thrs = m.frames.map((f) => f.thr * 100.0);

    Plotly.newPlot(
      "plotAlt",
      [{
        x: ts,
        y: alts,
        type: "scatter",
        mode: "lines",
        fill: "tozeroy",
        fillcolor: "rgba(0,33,71,0.08)",
        line: { color: "#002147", width: 2.2 },
        name: "Altitude [km]",
      }],
      plotLayoutBase({ yaxis: { title: "Alt [km]" }, xaxis: { title: "Time [s]" } }),
      { displayModeBar: false, responsive: true }
    );
    Plotly.newPlot(
      "plotVelThr",
      [
        { x: ts, y: spds, type: "scatter", mode: "lines", line: { color: "#002147", width: 2.2 }, name: "Speed [m/s]" },
        { x: ts, y: thrs, type: "scatter", mode: "lines", yaxis: "y2", line: { color: "#9e7b2f", width: 1.8 }, name: "Throttle [%]" },
      ],
      plotLayoutBase({
        margin: { l: 50, r: 46, t: 18, b: 36 },
        xaxis: { title: "Time [s]" },
        yaxis: { title: "Speed [m/s]" },
        yaxis2: { title: "Thr [%]", overlaying: "y", side: "right", range: [0, 108], showgrid: false, color: "#9e7b2f" },
        legend: { orientation: "h", y: 1.15, x: 0 },
      }),
      { displayModeBar: false, responsive: true }
    );
  }

  function animate(nowMs) {
    requestAnimationFrame(animate);
    if (!bundle || !renderer) return;
    const dt = Math.min(0.05, (nowMs - lastWallMs) / 1000.0);
    lastWallMs = nowMs;

    const m = bundle.replays[activeMissionKey];
    const tMax = m.frames[m.frames.length - 1].t;
    if (playing) {
      simTime += dt * speedMult;
      if (simTime > tMax) simTime = Math.max(0, tMax - 24.0);
      document.getElementById("timeSlider").value = simTime;
    }

    const fr = interpFrame(m.frames, simTime);
    if (!fr) return;

    const originXY = m.target_xy || [0, 0];
    const pos3 = enuToThree(fr.p, originXY);
    rocketGroup.position.copy(pos3);
    setMeshQuaternionEnu(rocketGroup, fr.q);

    upperMesh.visible = fr.up === 1;
    if (fr.up === 0 && fr.up_p && fr.up_q) {
      stage2Group.visible = true;
      stage2Group.position.copy(enuToThree(fr.up_p, originXY));
      setMeshQuaternionEnu(stage2Group, fr.up_q);
      const dtSep = activeSepTime !== null ? (fr.t - activeSepTime) : 5.0;
      const s2Firing = dtSep >= 4.0;
      stage2PlumeGroup.visible = s2Firing;
      if (s2Firing) {
        const ramp = Math.min(1.0, (dtSep - 4.0) / 1.2);
        const fl2 = 0.94 + 0.10 * Math.sin(nowMs * 0.045);
        stage2PlumeGroup.scale.set(0.85 + 0.20 * ramp, (0.55 + 0.50 * ramp) * fl2, 0.85 + 0.20 * ramp);
        if (stage2NozzleMat) {
          stage2NozzleMat.emissive.setHex(0xb83a0d);
          stage2NozzleMat.emissiveIntensity = 0.35 + 0.55 * ramp;
        }
      } else if (stage2NozzleMat) {
        stage2NozzleMat.emissiveIntensity = 0.0;
      }
    } else {
      stage2Group.visible = false;
    }

    const phLow = String(fr.ph || "").toLowerCase();
    const thr = fr.thr || 0;
    const isMars = m.environment === "mars_crater";
    const s1On = thr <= 0.008
      ? 0
      : (fr.eng !== undefined
        ? Math.max(0, Math.min(7, Math.round(fr.eng)))
        : (phLow === "ascent" ? 7 : (phLow === "landing_burn" ? 1 : 3)));
    const dtSepNow = (fr.up === 0 && activeSepTime !== null) ? (fr.t - activeSepTime) : -1.0;
    const s2BurnDur = (m.summary && m.summary.stage2_burn_s) || 345.0;
    let s2On = 0;
    let s2StateLbl = "Stowed";
    if (isMars) {
      s2StateLbl = "N/A";
    } else if (fr.up === 0) {
      if (dtSepNow < 4.0) {
        s2On = 0;
        s2StateLbl = "Coast";
      } else if (dtSepNow <= 4.0 + s2BurnDur) {
        s2On = 1;
        s2StateLbl = "Burn";
      } else {
        s2On = 0;
        s2StateLbl = "SECO";
      }
    }

    if (rcsGroup) {
      rcsGroup.visible = !isMars && fr.up === 0 && phLow === "flip" && fr.p[2] > 20000;
      if (rcsGroup.visible) {
        const pulse = 0.75 + 0.35 * Math.sin(nowMs * 0.025);
        rcsGroup.scale.set(pulse, 1.0, pulse);
      }
    }

    const finExt = isMars ? 0.0 : Math.max(0.0, Math.min(1.0, fr.fin || 0));
    const finDefs = fr.fin_def || [0, 0, 0, 0];
    finGroup.visible = !isMars;
    if (!isMars) {
      const foldAngle = -(1.0 - finExt) * (Math.PI / 2);
      for (let i = 0; i < 4; i++) {
        if (finFoldPivots[i]) finFoldPivots[i].rotation.z = foldAngle;
        if (finDeflectPivots[i]) finDeflectPivots[i].rotation.x = finDefs[i] || 0;
      }
    }
    const gearExt = Math.max(0.0, Math.min(1.0, fr.gear || 0));
    legGroup.visible = m.environment !== "chopstick_tower";
    if (legGroup.visible) {
      // Smoothly swing legs from stowed flush along hull (PI) to deployed outward (+0.858 rad)
      const legAng = Math.PI * (1.0 - gearExt) + 0.858 * gearExt;
      for (let i = 0; i < 4; i++) {
        if (legPivots[i]) legPivots[i].rotation.z = legAng;
      }
    }
    pinRingMesh.visible = m.environment === "chopstick_tower";

    // Phase & active-engine-count aware Stage 1 Methalox exhaust plume
    plumeGroup.visible = s1On > 0 && thr > 0.012;
    if (plumeGroup.visible) {
      const flicker = 0.93 + 0.13 * Math.sin(nowMs * 0.055) + 0.05 * Math.cos(nowMs * 0.13);
      const pNorm = Math.pow(Math.min(1.0, thr), 0.42);
      let wScale = 0.62 + 0.68 * pNorm;
      let lScale = 0.55 + 0.95 * pNorm;
      if (s1On === 1) {
        const e1 = Math.min(1.0, thr / 0.15);
        wScale = 0.46 + 0.24 * e1;
        lScale = 0.52 + 0.46 * e1;
      } else if (s1On <= 3) {
        wScale = 0.72 + 0.30 * pNorm;
        lScale = 0.75 + 0.45 * pNorm;
      }
      plumeGroup.scale.set(wScale, lScale * flicker, wScale);
      if (plumeLight) plumeLight.intensity = 1.6 + 3.8 * pNorm;
    } else if (plumeLight) {
      plumeLight.intensity = 0.0;
    }

    if (bargeMesh && fr.dp) {
      const bp = enuToThree(fr.dp, originXY);
      bargeMesh.position.copy(bp);
      if (fr.dq) setMeshQuaternionEnu(bargeMesh, fr.dq);
    }

    // Ground/deck exhaust impingement glow on BOTH coastal launch pad (liftoff) AND ASDS/LZ-1 (landing)
    if (impingementMesh) {
      const nearBarge = bargeMesh && Math.hypot(pos3.x - bargeMesh.position.x, pos3.z - bargeMesh.position.z) < 75;
      const deckY = nearBarge ? bargeMesh.position.y + 0.45 : 0.72;
      const hAbove = pos3.y - deckY;
      if (s1On > 0 && thr > 0.015 && hAbove >= -1.0 && hAbove < 55.0) {
        const prox = Math.max(0, 1.0 - Math.max(0, hAbove) / 55.0);
        const s = (s1On >= 5 ? 1.35 : 0.72) + 1.45 * (1.0 - prox * 0.45);
        impingementMesh.position.set(pos3.x, deckY, pos3.z);
        impingementMesh.scale.set(s, s, 1.0);
        impingementMesh.material.opacity = Math.min(0.90, prox * (0.48 + 0.52 * Math.pow(thr, 0.35)));
      } else {
        impingementMesh.material.opacity = 0.0;
      }
    }

    // Update procedural ocean shader time
    if (oceanUniforms) {
      oceanUniforms.uTime.value = nowMs * 0.001;
    }

    if (leftArmMesh && rightArmMesh) {
      const catchApproach = fr.up === 0 && (phLow === "landing_burn" || phLow === "touchdown_settle");
      const pinZ = fr.p[2] + 23.2;
      const closeFrac = catchApproach ? Math.max(0, Math.min(1, (65.0 - pinZ) / 33.0)) : 0.0;
      const halfX = 2.95 - 0.85 * closeFrac;
      const railY = catchApproach && pinZ < 32.0 ? Math.max(30.8, pinZ) : 32.0;
      leftArmMesh.position.set(-halfX, railY, -2.5);
      rightArmMesh.position.set(halfX, railY, -2.5);
      if (carriageMesh) carriageMesh.position.y = railY;
    }

    // Update unified HUD telemetry panel + real-time Stage 1 / Stage 2 engine status
    document.getElementById("hudTime").textContent = `T+${fr.t.toFixed(1)} s`;
    document.getElementById("hudAlt").textContent = fr.p[2] > 2000 ? `${(fr.p[2] / 1000).toFixed(2)} km` : `${fr.p[2].toFixed(1)} m`;
    document.getElementById("hudSpd").textContent = fr.mach !== undefined ? `${fr.spd.toFixed(0)} m/s (M${fr.mach.toFixed(2)})` : `${fr.spd.toFixed(1)} m/s`;
    document.getElementById("hudThr").textContent = `${(thr * 100).toFixed(0)}%`;
    document.getElementById("hudProp").textContent = `${Math.round(fr.prop).toLocaleString()} kg`;
    const hudFinsEl = document.getElementById("hudFins");
    if (hudFinsEl) hudFinsEl.textContent = isMars ? "N/A" : `${(finExt * 100).toFixed(0)}%`;
    document.getElementById("hudPhase").textContent = fr.ph;

    const s1DotsEl = document.getElementById("hudS1Dots");
    const s1TxtEl = document.getElementById("hudS1Text");
    if (s1DotsEl && s1TxtEl) {
      let dHtml = "";
      for (let i = 0; i < 7; i++) {
        dHtml += `<span class="eng-dot${i < s1On ? " on-s1" : ""}"></span>`;
      }
      s1DotsEl.innerHTML = dHtml;
      s1TxtEl.textContent = `${s1On} ON · ${7 - s1On} OFF`;
      s1TxtEl.classList.toggle("lit", s1On > 0);
    }
    const s2DotsEl = document.getElementById("hudS2Dots");
    const s2TxtEl = document.getElementById("hudS2Text");
    if (s2DotsEl && s2TxtEl) {
      s2DotsEl.innerHTML = `<span class="eng-dot${s2On > 0 ? " on-s2" : ""}"></span>`;
      s2TxtEl.textContent = isMars ? "N/A" : `${s2On} ON · ${1 - s2On} OFF (${s2StateLbl})`;
      s2TxtEl.classList.toggle("lit", s2On > 0);
    }

    // Camera target (look along booster body midpoint +12 m along actual nose axis)
    const target = new THREE.Vector3();
    let rad = orbitRadius;
    if (camMode === "follow") {
      const bodyMid = new THREE.Vector3(0, 12.0, 0).applyQuaternion(rocketGroup.quaternion);
      target.copy(pos3).add(bodyMid);
    } else if (camMode === "pad") {
      target.set(0, m.environment === "chopstick_tower" ? 26 : 14, 0);
      rad = Math.min(rad, 320);
    } else {
      target.set(pos3.x * 0.35, Math.max(120, pos3.y * 0.35), pos3.z * 0.35);
      rad = Math.max(rad, 1400);
    }
    camera.position.set(
      target.x + rad * Math.sin(orbitPhi) * Math.cos(orbitTheta),
      Math.max(2.5, target.y + rad * Math.cos(orbitPhi)),
      target.z + rad * Math.sin(orbitPhi) * Math.sin(orbitTheta)
    );
    camera.lookAt(target);

    // Altitude-driven atmosphere-to-space transition + infinite ocean tracking + starfield
    const camAlt = Math.max(0, camera.position.y);
    const spaceFrac = Math.max(0, Math.min(1, (camAlt - 10000) / 36000));
    if (skyDomeMesh) {
      skyDomeMesh.position.copy(camera.position);
      if (skyUniforms) skyUniforms.uSpace.value = spaceFrac;
    }
    if (oceanMesh && oceanUniforms) {
      oceanMesh.position.set(camera.position.x, 0.0, camera.position.z);
      oceanUniforms.uCamY.value = Math.max(0.5, camera.position.y);
      oceanUniforms.uWaveOrigin.value.set(
        ((camera.position.x % 4096) + 4096) % 4096,
        ((camera.position.z % 4096) + 4096) % 4096
      );
      oceanUniforms.uSpace.value = spaceFrac;
    }
    if (starPoints) {
      starPoints.position.copy(camera.position);
      starPoints.material.opacity = isMars ? 0.15 : Math.max(0, Math.min(0.92, (camAlt - 16000) / 28000));
    }
    if (envFog) {
      envFog.density = isMars ? 0.00003 : 0.000045 * Math.pow(1.0 - spaceFrac, 2.0);
    }
    renderer.render(scene, camera);
  }

  function renderMcSuite(key) {
    if (!bundle || !bundle.mc_clouds[key]) return;
    activeMcKey = key;
    const mc = bundle.mc_clouds[key];
    document.querySelectorAll("#mcPills .pill").forEach((el) => {
      el.classList.toggle("active", el.dataset.key === key);
    });

    const p99Pos = percentile(mc.pos_err_m, 99);
    const p99Vz = percentile(mc.vz_m_s, 99);
    const meanProp = mc.prop_rem_kg.reduce((a, b) => a + b, 0) / Math.max(1, mc.prop_rem_kg.length);

    document.getElementById("mcKpis").innerHTML = [
      { l: "Suite", v: mc.suite, cls: "accent" },
      { l: "Pass Rate", v: `${mc.passed.toLocaleString()} / ${mc.total.toLocaleString()} (${mc.pass_rate_pct.toFixed(2)}%)`, cls: "ok" },
      { l: "Catastrophic", v: String(mc.catastrophic), cls: mc.catastrophic === 0 ? "ok" : "" },
      { l: "Pos Error p99", v: `${p99Pos.toFixed(3)} m`, cls: "accent" },
      { l: "Touchdown Vz p99", v: `${p99Vz.toFixed(3)} m/s`, cls: "" },
      { l: "Mean Prop Remain", v: `${meanProp.toFixed(0)} kg`, cls: "" },
    ].map((k) => `<div class="kpi"><label>${k.l}</label><div class="val ${k.cls}">${k.v}</div></div>`).join("");

    const passX = [], passY = [], failX = [], failY = [];
    for (let i = 0; i < mc.x_m.length; i++) {
      if (mc.ok[i]) { passX.push(mc.x_m[i]); passY.push(mc.y_m[i]); }
      else { failX.push(mc.x_m[i]); failY.push(mc.y_m[i]); }
    }
    const maxR = Math.max(2.5, Math.min(25, percentile(mc.pos_err_m, 99.8) * 1.35));
    const ringRadii = maxR <= 4 ? [0.5, 1.0, 2.0] : [2.0, 5.0, 15.0];
    const shapes = ringRadii.map((r) => ({
      type: "circle", x0: -r, y0: -r, x1: r, y1: r,
      line: { color: "rgba(0,33,71,0.28)", width: 1, dash: "dot" },
    }));

    Plotly.newPlot("plotMcBullseye", [
      { x: passX, y: passY, mode: "markers", type: "scattergl", name: "PASS", marker: { size: mc.total > 2000 ? 3.5 : 6, color: "#1b4472", opacity: 0.72 } },
      { x: failX, y: failY, mode: "markers", type: "scattergl", name: "OUT-OF-SPEC", marker: { size: 7, color: "#9b2c2c", symbol: "x" } },
    ], plotLayoutBase({
      shapes,
      xaxis: { title: "East Error [m]", range: [-maxR, maxR] },
      yaxis: { title: "North Error [m]", range: [-maxR, maxR], scaleanchor: "x" },
      legend: { orientation: "h", y: 1.08, x: 0 },
    }), { responsive: true });

    Plotly.newPlot("plotMcVzPos", [
      {
        x: mc.pos_err_m,
        y: mc.vz_m_s,
        mode: "markers",
        type: "scattergl",
        marker: {
          size: mc.total > 2000 ? 3.5 : 6,
          color: mc.ok.map((o) => (o ? "#1b5e3a" : "#9b2c2c")),
          opacity: 0.68,
        },
      },
    ], plotLayoutBase({
      xaxis: { title: "Radial Position Error [m]" },
      yaxis: { title: "Touchdown Vertical Speed [m/s]" },
    }), { responsive: true });

    Plotly.newPlot("plotMcProp", [
      { x: mc.prop_rem_kg, type: "histogram", nbinsx: 40, marker: { color: "#1b4472", line: { color: "#002147", width: 1 } } },
    ], plotLayoutBase({
      xaxis: { title: "Remaining Main Propellant [kg]" },
      yaxis: { title: "Flight Count" },
    }), { responsive: true });
  }

  function renderWcetAndCert() {
    const w = bundle.wcet || {};
    if (w.cbf_qp_cpp) {
      const mpcTrk = w.mpc_tracking_tick || w.gfold_mpc_2hz || w.combined_peak_tick;
      const labels = ["C++20 CBF-QP", "DM42 UDP RTT", "50 Hz Ref FSW", "2 Hz MPC Track", "2 Hz Init Lock"];
      const p50 = [w.cbf_qp_cpp.p50_ms, w.udp_sil_loopback.p50_ms, w.fsw_50hz_tick.p50_ms, mpcTrk.p50_ms, w.combined_peak_tick.p50_ms];
      const p99 = [w.cbf_qp_cpp.p99_ms, w.udp_sil_loopback.p99_ms, w.fsw_50hz_tick.p99_ms, mpcTrk.p99_ms, w.combined_peak_tick.p99_ms];
      const mx = [w.cbf_qp_cpp.max_ms, w.udp_sil_loopback.max_ms, w.fsw_50hz_tick.max_ms, mpcTrk.max_ms, w.combined_peak_tick.max_ms];
      const fmtDur = (ms) => (ms < 0.1 ? `${(ms * 1000).toFixed(2)} us` : `${ms.toFixed(3)} ms`);
      Plotly.newPlot("plotWcet", [
        { x: labels, y: p50, customdata: p50.map(fmtDur), hovertemplate: "%{x}<br>p50: %{customdata}<extra></extra>", name: "p50", type: "bar", marker: { color: "#002147" } },
        { x: labels, y: p99, customdata: p99.map(fmtDur), hovertemplate: "%{x}<br>p99: %{customdata}<extra></extra>", name: "p99", type: "bar", marker: { color: "#4a77a5" } },
        { x: labels, y: mx, customdata: mx.map(fmtDur), hovertemplate: "%{x}<br>Max: %{customdata}<extra></extra>", name: "Max", type: "bar", marker: { color: "#b48a34" } },
      ], plotLayoutBase({
        margin: { l: 64, r: 16, t: 22, b: 42 },
        barmode: "group",
        xaxis: { type: "category" },
        yaxis: {
          type: "log",
          range: [-3.1, 1.75],
          tickvals: [0.001, 0.01, 0.1, 1, 10, 20],
          ticktext: ["1 us", "10 us", "100 us", "1 ms", "10 ms", "20 ms"],
          title: "Real Wet ASDS Execution Time (log scale)",
        },
        shapes: [
          {
            type: "line",
            xref: "paper",
            x0: 0,
            x1: 1,
            y0: 20,
            y1: 20,
            line: { color: "#9b2c2c", width: 1.5, dash: "dash" },
          },
        ],
        annotations: [
          {
            xref: "paper",
            x: 0.01,
            y: Math.log10(20),
            yshift: 9,
            text: "50 Hz Deadline (20 ms)",
            showarrow: false,
            font: { size: 10.5, color: "#9b2c2c" },
            xanchor: "left",
          },
        ],
        legend: { orientation: "h", y: 1.12, x: 0 },
      }), { responsive: true });

      const execUs = (w.udp_sil_loopback.fsw_exec_p99_ms || 0.03) * 1000;
      document.getElementById("wcetKpis").innerHTML = [
        { l: "FSW ABI", v: `v${w.fsw_abi_version || 420}`, cls: "accent" },
        { l: "CBF-QP p99", v: `${(w.cbf_qp_cpp.p99_ms * 1000).toFixed(2)} us`, cls: "ok" },
        { l: "Native C++ FSW", v: `${execUs.toFixed(1)} us p99`, cls: "ok" },
        { l: "MPC Track Max", v: `${mpcTrk.max_ms.toFixed(2)} ms`, cls: "ok" },
        { l: "2 Hz Margin", v: `${w.combined_peak_tick.deadline_margin_pct.toFixed(1)}%`, cls: "ok" },
        { l: "FSW MuJoCo", v: String(w.udp_sil_loopback.fsw_mujoco_loaded), cls: "ok" },
      ].map((k) => `<div class="kpi"><label>${k.l}</label><div class="val ${k.cls}">${k.v}</div></div>`).join("");
    }

    const dm10k = bundle.mc_clouds.dm100r_mc_10000;
    const dmWet2k = bundle.mc_clouds.dm100r_asds_wet_2000;
    const dmFlt160 = bundle.mc_clouds.dm100r_fault_160;
    const dmSens120 = bundle.mc_clouds.dm100r_sensor_120;
    const rows = [
      ["v2.2.0", "C++20 Full Engine + SIL ABI", "mc-1000 + fault-160 + edge-v2", "99.7% / 99.4%", "0", "48-52x speedup vs Py, 0-diff SIL parity"],
      ["v2.3.0", "6DOF JONSWAP ASDS Ocean Barge", "mc-asds (500) + edge-asds (32)", "98.4% / 87.5%", "0", "Moving deck wave-sync MPC + datalink"],
      ["v3.0.0", "10k MC + AI-Hybrid CBF-QP", "mc-10000 (10k) + mc-asds-2000", "99.20% / 94.50%", "3 / 6", "99.93% hull survival, C++20 CBF-QP (-67% OOD cat)"],
      ["v3.1.0", "Block 2 Mass-Neutral + Wet ASDS", "mc-1000 + fault-160 + wet-500", "100% / 100% / 98%", "0", "Crush-core + hydraulic lockout, UE 5.4"],
      ["v3.2.0", "Full Real-World Launch & Sensor FDIR", "mc-1000 + fault-sensor-120", "100.00% / 100.00%", "0", "POGO, TPS, Ullage, Polar SSO, 0 FDIR FP"],
      [
        "v4.0–4.1",
        "Flight FSW + Continuous Grid Fins",
        "All Earth Block 2 Suites (2,928) + opt-in v4.0 refs",
        "100.00%",
        "0",
        "ASan/UBSan/clang-tidy, 23/23 margin gate, pluggable recovery API",
      ],
      [
        "DM100-R (v4.2.1)",
        "100t Realistic Earth Reusable Flagship + ABI 420 UDP SIL",
        "10k Full-Realism RTLS + 2k Wet ASDS+TPS + 360 Fault/Edge (12,360)",
        `${dm10k ? dm10k.pass_rate_pct.toFixed(2) + "%" : "100.00%"} / ${dmWet2k ? dmWet2k.pass_rate_pct.toFixed(2) + "%" : "100.00%"}`,
        `${(dm10k ? dm10k.catastrophic : 0) + (dmWet2k ? dmWet2k.catastrophic : 0) + (dmFlt160 ? dmFlt160.catastrophic : 0) + (dmSens120 ? dmSens120.catastrophic : 0)} / 12,360`,
        "100.00% pass & hull survival, 100% S2 700km PEG+Fairing+4.5g+Deorbit, 100% TPS (<=1104.5K), 12/12 CSI Bode, 0 FDIR FP",
      ],
    ];
    document.getElementById("certBody").innerHTML = rows
      .map((r) => `<tr><td class="mono"><strong>${r[0]}</strong></td><td>${r[1]}</td><td class="mono">${r[2]}</td><td><span class="badge-pass">${r[3]}</span></td><td class="mono">${r[4]}</td><td>${r[5]}</td></tr>`)
      .join("");
  }

  function percentile(arr, p) {
    if (!arr || !arr.length) return 0;
    const s = [...arr].sort((a, b) => a - b);
    const idx = Math.min(s.length - 1, Math.max(0, Math.floor((p / 100) * (s.length - 1))));
    return s[idx];
  }

  function setCamMode(mode) {
    camMode = mode;
    document.querySelectorAll(".cam-btn").forEach((x) => {
      x.classList.toggle("active", x.dataset.cam === mode);
    });
  }

  async function boot() {
    setupTabs();
    try {
      if (typeof THREE === "undefined" || typeof Plotly === "undefined") {
        throw new Error("Three.js or Plotly CDN script failed to load (check network connectivity).");
      }
      initThree();
      const resp = await fetch("data/showcase_bundle.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      bundle = await resp.json();
    } catch (err) {
      showError(
        `Could not initialize Web 3D Explorer (${err.message}). ` +
        `If opening locally via <code>file://</code>, serve the folder with: ` +
        `<code>python -m http.server 8000 -d docs/web</code> and open <code>http://localhost:8000</code>.`
      );
      return;
    }

    // Build mission switcher pills
    const MISSION_PILL_LABELS = {
      dm100r_rtls: "DM100-R Earth RTLS",
      dm100r_asds_ss3: "DM100-R Wet ASDS (SS3)",
      dm100r_asds_ss4: "DM100-R Wet ASDS (SS4 · Blackout)",
      dm100r_sso_rtls: "DM100-R Polar SSO RTLS",
    };
    const mPills = document.getElementById("missionPills");
    Object.entries(bundle.replays).forEach(([k, v]) => {
      const b = document.createElement("button");
      b.className = "pill";
      b.dataset.key = k;
      b.textContent = MISSION_PILL_LABELS[k] || v.title.split("—")[0].replace("Track A: ", "").replace("Track B: ", "").trim();
      b.title = v.title;
      b.addEventListener("click", () => selectMission(k));
      mPills.appendChild(b);
    });

    // Build MC switcher pills
    const mcPills = document.getElementById("mcPills");
    const mcKeys = Object.keys(bundle.mc_clouds);
    if (mcKeys.length) activeMcKey = mcKeys[0];
    mcKeys.forEach((k) => {
      const b = document.createElement("button");
      b.className = "pill";
      b.dataset.key = k;
      b.textContent = bundle.mc_clouds[k].label;
      b.addEventListener("click", () => renderMcSuite(k));
      mcPills.appendChild(b);
    });

    // Playback & camera controls
    document.getElementById("btnPlay").addEventListener("click", (e) => {
      playing = !playing;
      e.target.textContent = playing ? "Pause" : "Play";
    });
    document.getElementById("btnReset").addEventListener("click", () => {
      simTime = 0;
      setCamMode("follow");
      orbitRadius = 74;
      orbitPhi = 1.18;
      orbitTheta = 0.72;
    });
    document.getElementById("btnStageSep").addEventListener("click", () => {
      const m = bundle.replays[activeMissionKey];
      if (m.environment === "mars_crater") return;
      const sepFr = m.frames.find((x) => x.up === 0);
      if (sepFr) {
        simTime = Math.max(0, sepFr.t - 1.5);
        setCamMode("follow");
        orbitRadius = 95;
      }
    });
    const btnEntryFins = document.getElementById("btnEntryFins");
    if (btnEntryFins) {
      btnEntryFins.addEventListener("click", () => {
        const m = bundle.replays[activeMissionKey];
        const targetFr = m.environment === "mars_crater"
          ? m.frames.find((x) => (x.thr || 0) > 0.05)
          : m.frames.find((x) => (x.fin || 0) > 0.02 || String(x.ph).toLowerCase() === "entry_burn");
        if (targetFr) {
          simTime = Math.max(0, targetFr.t - 1.5);
          setCamMode("follow");
          orbitRadius = 52;
        }
      });
    }
    document.getElementById("btnTerminal").addEventListener("click", () => {
      const m = bundle.replays[activeMissionKey];
      simTime = Math.max(0, m.frames[m.frames.length - 1].t - 24.0);
    });
    document.getElementById("timeSlider").addEventListener("input", (e) => {
      simTime = parseFloat(e.target.value);
    });
    document.getElementById("speedSelect").addEventListener("change", (e) => {
      speedMult = parseFloat(e.target.value);
    });
    document.querySelectorAll(".cam-btn").forEach((b) => {
      b.addEventListener("click", () => {
        setCamMode(b.dataset.cam);
      });
    });

    const firstMissionKey = bundle.replays.dm100r_rtls ? "dm100r_rtls" : Object.keys(bundle.replays)[0];
    selectMission(firstMissionKey);
    requestAnimationFrame(animate);
  }

  boot();
})();
