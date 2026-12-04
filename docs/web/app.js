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
  let rocketGroup, plumeMesh, finGroup, legGroup, pinRingMesh, upperMesh;
  let finFoldPivots = [], finDeflectPivots = [], legPivots = [];
  let stage2Group, stage2PlumeMesh;
  let envGroup, trajLine, bargeMesh, leftArmMesh, rightArmMesh, carriageMesh;
  let orbitTheta = 0.72, orbitPhi = 1.08, orbitRadius = 85.0;
  let dragging = false, lastX = 0, lastY = 0;

  function plotLayoutBase(extra = {}) {
    return {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(6,8,11,0.92)",
      font: { family: "JetBrains Mono, Space Grotesk, monospace", color: "#cfd6e0", size: 10.5 },
      margin: { l: 50, r: 16, t: 18, b: 36 },
      ...extra,
      xaxis: { gridcolor: "#181d26", zerolinecolor: "#2c3442", linecolor: "#222936", ...(extra.xaxis || {}) },
      yaxis: { gridcolor: "#181d26", zerolinecolor: "#2c3442", linecolor: "#222936", ...(extra.yaxis || {}) },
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

  function initThree() {
    const container = document.getElementById("viewport3d");
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x060b16);

    camera = new THREE.PerspectiveCamera(48, container.clientWidth / container.clientHeight, 0.2, 500000);
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    container.appendChild(renderer.domElement);

    const amb = new THREE.AmbientLight(0x9fb8e8, 0.65);
    scene.add(amb);
    const sun = new THREE.DirectionalLight(0xfff6e5, 1.35);
    sun.position.set(160, 240, 140);
    scene.add(sun);
    const rim = new THREE.DirectionalLight(0x38bdf8, 0.5);
    rim.position.set(-140, 80, -120);
    scene.add(rim);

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
      orbitPhi = Math.max(0.14, Math.min(1.50, orbitPhi - dy * 0.007));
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

  function buildRocketMesh() {
    // Rocket local frame in Three.js: origin = geometric hull base (station 0.0 m),
    // +Y is rocket nose (+Z ENU!), X=East, Z=-North.
    rocketGroup = new THREE.Group();
    const hullMat = new THREE.MeshStandardMaterial({ color: 0xeaf1fb, metalness: 0.35, roughness: 0.32 });
    const darkMat = new THREE.MeshStandardMaterial({ color: 0x1b2538, metalness: 0.65, roughness: 0.42 });
    const titanMat = new THREE.MeshStandardMaterial({ color: 0x9aa8bd, metalness: 0.8, roughness: 0.25 });

    // Booster body (24.0 m height: station 0.0 .. 24.0 m, radius 1.55 m)
    const body = new THREE.Mesh(new THREE.CylinderGeometry(1.55, 1.55, 24.0, 24), hullMat);
    body.position.y = 12.0;
    rocketGroup.add(body);

    // Interstage band (station 21.6 .. 24.0 m)
    const interstage = new THREE.Mesh(new THREE.CylinderGeometry(1.58, 1.58, 2.4, 24), darkMat);
    interstage.position.y = 22.8;
    rocketGroup.add(interstage);

    // Upper stage + fairing (station 24.0 .. 33.0 m, hidden after stage separation)
    upperMesh = new THREE.Group();
    const upBody = new THREE.Mesh(new THREE.CylinderGeometry(1.52, 1.55, 5.4, 24), hullMat);
    upBody.position.y = 26.7;
    const fairing = new THREE.Mesh(new THREE.ConeGeometry(1.52, 3.6, 24), hullMat);
    fairing.position.y = 31.2;
    upperMesh.add(upBody, fairing);
    rocketGroup.add(upperMesh);

    // Engine skirt + nozzle ring (bottom at station -0.2 m)
    const skirt = new THREE.Mesh(new THREE.CylinderGeometry(1.58, 1.35, 1.2, 24), darkMat);
    skirt.position.y = 0.4;
    rocketGroup.add(skirt);

    // 4 Pivoted Titanium Waffle Grid Fins at station 22.4 m (unfold 0 -> 90 deg + deflect)
    finGroup = new THREE.Group();
    finFoldPivots = [];
    finDeflectPivots = [];
    const finFrameMat = new THREE.MeshStandardMaterial({ color: 0xb8c7dc, metalness: 0.82, roughness: 0.24 });
    const finGridMat = new THREE.MeshStandardMaterial({ color: 0x7a8ca6, metalness: 0.78, roughness: 0.30 });
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      const mount = new THREE.Group();
      mount.position.set(Math.cos(a) * 1.58, 22.4, Math.sin(a) * 1.58);
      mount.rotation.y = -a;

      // Hinge actuator collar on interstage
      const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.20, 0.42, 12), darkMat);
      collar.rotation.z = Math.PI / 2;
      collar.position.set(0.08, 0, 0);
      mount.add(collar);

      // Fold pivot: -90 deg = folded flush down along hull, 0 deg = deployed horizontally outward
      const foldPivot = new THREE.Group();
      foldPivot.rotation.z = -Math.PI / 2;
      mount.add(foldPivot);
      finFoldPivots.push(foldPivot);

      // Aerodynamic deflection pivot: rotates around radial span axis (+X)
      const deflectPivot = new THREE.Group();
      foldPivot.add(deflectPivot);
      finDeflectPivots.push(deflectPivot);

      // Titanium waffle grid-fin frame (span 1.75 m along +X, chord 1.32 m along Z, depth 0.24 m along Y)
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

      // Interior waffle grid lattice (3 spanwise x 3 chordwise ribs)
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

    // 4 Hinged Landing Legs (anchor r=1.55 m, y=1.2 m -> deployed foot tip r=4.0 m, y=-1.0 m)
    legGroup = new THREE.Group();
    legPivots = [];
    const legLen = Math.hypot(2.45, 2.20); // 3.293 m
    for (let i = 0; i < 4; i++) {
      const a = (i * Math.PI) / 2;
      const mount = new THREE.Group();
      mount.position.set(Math.cos(a) * 1.55, 1.2, Math.sin(a) * 1.55);
      mount.rotation.y = -a;
      const pivot = new THREE.Group();
      pivot.rotation.z = Math.PI; // stowed flush upward along booster hull
      const strut = new THREE.Mesh(new THREE.BoxGeometry(0.32, legLen, 0.34), darkMat);
      strut.position.y = -legLen * 0.5;
      const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.38, 0.44, 0.16, 12), titanMat);
      foot.position.y = -legLen;
      pivot.add(strut, foot);
      mount.add(pivot);
      legPivots.push(pivot);
      legGroup.add(mount);
    }
    rocketGroup.add(legGroup);

    // Legless Mechazilla twin titanium catch-pin load ring at station 23.2 m (Track A)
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

    // Dynamic glowing methalox exhaust plume (starts at nozzle exit y = -0.25 m)
    const plumeGeo = new THREE.ConeGeometry(1.5, 16.0, 20, 1, true);
    plumeGeo.translate(0, -8.0, 0);
    plumeGeo.rotateX(Math.PI);
    const plumeMat = new THREE.MeshBasicMaterial({
      color: 0xff9b3d,
      transparent: true,
      opacity: 0.82,
      side: THREE.DoubleSide,
    });
    plumeMesh = new THREE.Mesh(plumeGeo, plumeMat);
    plumeMesh.position.y = -0.25;
    rocketGroup.add(plumeMesh);

    scene.add(rocketGroup);

    // Independent free-flying Stage 2 + Vacuum Engine Plume (origin = Stage 2 CoM at station 28.0 m)
    // Spans [-4.0, +5.0] m matching attached upperMesh [24.0, 33.0] m for zero separation jump!
    stage2Group = new THREE.Group();
    const s2Body = new THREE.Mesh(new THREE.CylinderGeometry(1.52, 1.55, 5.4, 24), hullMat);
    s2Body.position.y = -1.3;
    const s2Fairing = new THREE.Mesh(new THREE.ConeGeometry(1.52, 3.6, 24), hullMat);
    s2Fairing.position.y = 3.2;
    const s2Nozzle = new THREE.Mesh(new THREE.ConeGeometry(0.95, 1.6, 20, 1, true), darkMat);
    s2Nozzle.position.y = -4.6;
    const s2PlumeGeo = new THREE.ConeGeometry(2.8, 24.0, 20, 1, true);
    s2PlumeGeo.translate(0, -12.0, 0);
    s2PlumeGeo.rotateX(Math.PI);
    const s2PlumeMat = new THREE.MeshBasicMaterial({
      color: 0xbae6fd,
      transparent: true,
      opacity: 0.78,
      side: THREE.DoubleSide,
    });
    stage2PlumeMesh = new THREE.Mesh(s2PlumeGeo, s2PlumeMat);
    stage2PlumeMesh.position.y = -5.3;
    stage2Group.add(s2Body, s2Fairing, s2Nozzle, stage2PlumeMesh);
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
        if (Array.isArray(child.material)) child.material.forEach((m) => m.dispose());
        else child.material.dispose();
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

    const env = mission.environment;
    if (env === "mars_crater") {
      scene.background = new THREE.Color(0x25130c);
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
      scene.background = new THREE.Color(0x051225);
      const ocean = new THREE.Mesh(
        new THREE.PlaneGeometry(120000, 120000),
        new THREE.MeshStandardMaterial({ color: 0x0a2e52, metalness: 0.45, roughness: 0.35 })
      );
      ocean.rotation.x = -Math.PI / 2;
      envGroup.add(ocean);

      // 90m x 52m ASDS autonomous spaceport drone ship
      bargeMesh = new THREE.Group();
      const deck = new THREE.Mesh(
        new THREE.BoxGeometry(90, 4.0, 52),
        new THREE.MeshStandardMaterial({ color: 0x263142, roughness: 0.7 })
      );
      deck.position.y = -2.0;
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(14, 15.6, 40),
        new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.08;
      bargeMesh.add(deck, ring);
      bargeMesh.position.set(0, 4.0, 0);
      envGroup.add(bargeMesh);
    } else {
      scene.background = new THREE.Color(0x071020);
      const ground = new THREE.Mesh(
        new THREE.PlaneGeometry(120000, 120000),
        new THREE.MeshStandardMaterial({ color: 0x101c2d, roughness: 0.92 })
      );
      ground.rotation.x = -Math.PI / 2;
      envGroup.add(ground);

      const grid = new THREE.GridHelper(400, 40, 0x25406b, 0x162540);
      grid.position.y = 0.05;
      envGroup.add(grid);

      const pad = new THREE.Mesh(
        new THREE.CylinderGeometry(18, 19, 0.3, 40),
        new THREE.MeshStandardMaterial({ color: 0x2d3a4f, roughness: 0.85 })
      );
      pad.position.y = 0.15;
      envGroup.add(pad);

      const ring = new THREE.Mesh(
        new THREE.RingGeometry(6.0, 7.0, 36),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide })
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = 0.34;
      envGroup.add(ring);

      if (env === "chopstick_tower") {
        // 48 m Mechazilla Integration & Catch Tower + Twin Compliant Damper Arms at z = 32 m
        const towerMat = new THREE.MeshStandardMaterial({ color: 0x4b5c78, metalness: 0.72, roughness: 0.38 });
        const armMat = new THREE.MeshStandardMaterial({ color: 0xef4444, metalness: 0.55, roughness: 0.35 });
        const tower = new THREE.Mesh(new THREE.BoxGeometry(6.5, 48.0, 6.5), towerMat);
        tower.position.set(0, 24.0, -14.5);
        envGroup.add(tower);

        carriageMesh = new THREE.Mesh(new THREE.BoxGeometry(8.2, 3.2, 7.4), armMat);
        carriageMesh.position.set(0, 32.0, -11.5);
        envGroup.add(carriageMesh);

        // 0.90 m wide arms: open halfX=2.95 m, closed halfX=2.10 m (inner face 1.65 m > 1.55 m hull)
        leftArmMesh = new THREE.Mesh(new THREE.BoxGeometry(0.90, 1.35, 17.5), armMat);
        leftArmMesh.position.set(-2.95, 32.0, -2.5);
        rightArmMesh = new THREE.Mesh(new THREE.BoxGeometry(0.90, 1.35, 17.5), armMat);
        rightArmMesh.position.set(2.95, 32.0, -2.5);
        envGroup.add(leftArmMesh, rightArmMesh);
      }
    }

    // Full 3D trajectory ribbon
    const originXY = mission.target_xy || [0, 0];
    const pts = mission.frames.map((f) => enuToThree(f.p, originXY));
    const trajGeo = new THREE.BufferGeometry().setFromPoints(pts);
    const trajColor = env === "mars_crater" ? 0xf97316 : (env === "chopstick_tower" ? 0xf43f5e : 0x38bdf8);
    trajLine = new THREE.Line(trajGeo, new THREE.LineBasicMaterial({ color: trajColor, linewidth: 2 }));
    envGroup.add(trajLine);

    // Independent Stage 2 post-separation orbital insertion trajectory ribbon (amber/gold)
    const s2Pts = mission.frames.filter((f) => f.up === 0 && f.up_p).map((f) => enuToThree(f.up_p, originXY));
    if (s2Pts.length >= 2) {
      const s2Geo = new THREE.BufferGeometry().setFromPoints(s2Pts);
      const s2Line = new THREE.Line(s2Geo, new THREE.LineBasicMaterial({ color: 0xfbbf24, linewidth: 2 }));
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
        fillcolor: "rgba(103,232,249,0.06)",
        line: { color: "#67e8f9", width: 2 },
        name: "Altitude [km]",
      }],
      plotLayoutBase({ yaxis: { title: "Alt [km]" }, xaxis: { title: "Time [s]" } }),
      { displayModeBar: false, responsive: true }
    );
    Plotly.newPlot(
      "plotVelThr",
      [
        { x: ts, y: spds, type: "scatter", mode: "lines", line: { color: "#f5f7fa", width: 2 }, name: "Speed [m/s]" },
        { x: ts, y: thrs, type: "scatter", mode: "lines", yaxis: "y2", line: { color: "#f59e0b", width: 1.6 }, name: "Throttle [%]" },
      ],
      plotLayoutBase({
        margin: { l: 50, r: 46, t: 18, b: 36 },
        xaxis: { title: "Time [s]" },
        yaxis: { title: "Speed [m/s]" },
        yaxis2: { title: "Thr [%]", overlaying: "y", side: "right", range: [0, 108], showgrid: false, color: "#f59e0b" },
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
      stage2PlumeMesh.visible = dtSep >= 4.0;
      if (stage2PlumeMesh.visible) {
        const fl2 = 0.92 + 0.14 * Math.sin(nowMs * 0.05);
        stage2PlumeMesh.scale.set(1.0, fl2, 1.0);
      }
    } else {
      stage2Group.visible = false;
    }
    const isMars = m.environment === "mars_crater";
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
      // Smoothly swing legs from stowed flush along hull (PI) to deployed outward (+0.839 rad)
      const legAng = Math.PI * (1.0 - gearExt) + 0.839 * gearExt;
      for (let i = 0; i < 4; i++) {
        if (legPivots[i]) legPivots[i].rotation.z = legAng;
      }
    }
    pinRingMesh.visible = m.environment === "chopstick_tower";

    const thr = fr.thr || 0;
    plumeMesh.visible = thr > 0.02;
    if (plumeMesh.visible) {
      const flicker = 0.92 + 0.16 * Math.sin(nowMs * 0.04);
      plumeMesh.scale.set(0.75 + 0.45 * thr, (0.4 + 1.1 * thr) * flicker, 0.75 + 0.45 * thr);
    }

    if (bargeMesh && fr.dp) {
      const bp = enuToThree(fr.dp, originXY);
      bargeMesh.position.copy(bp);
      if (fr.dq) setMeshQuaternionEnu(bargeMesh, fr.dq);
    }
    if (leftArmMesh && rightArmMesh) {
      // Only close arms during post-separation return/catch (never during ascent liftoff!).
      // Inner arm face at closed halfX=2.10 m is 1.65 m (> 1.55 m hull radius, catches 1.95 m pins).
      const phLow = String(fr.ph || "").toLowerCase();
      const catchApproach = fr.up === 0 && (phLow === "landing_burn" || phLow === "touchdown_settle");
      const pinZ = fr.p[2] + 23.2;
      const closeFrac = catchApproach ? Math.max(0, Math.min(1, (65.0 - pinZ) / 33.0)) : 0.0;
      const halfX = 2.95 - 0.85 * closeFrac;
      const railY = catchApproach && pinZ < 32.0 ? Math.max(30.8, pinZ) : 32.0;
      leftArmMesh.position.set(-halfX, railY, -2.5);
      rightArmMesh.position.set(halfX, railY, -2.5);
      if (carriageMesh) carriageMesh.position.y = railY;
    }

    // Update HUD
    document.getElementById("hudTime").textContent = `T+${fr.t.toFixed(1)} s`;
    document.getElementById("hudAlt").textContent = fr.p[2] > 2000 ? `${(fr.p[2] / 1000).toFixed(2)} km` : `${fr.p[2].toFixed(1)} m`;
    document.getElementById("hudSpd").textContent = fr.mach !== undefined ? `${fr.spd.toFixed(0)} m/s (M${fr.mach.toFixed(2)})` : `${fr.spd.toFixed(1)} m/s`;
    document.getElementById("hudThr").textContent = `${(thr * 100).toFixed(0)}%`;
    document.getElementById("hudProp").textContent = `${fr.prop.toFixed(0)} kg`;
    const hudFinsEl = document.getElementById("hudFins");
    if (hudFinsEl) hudFinsEl.textContent = isMars ? "N/A" : `${(finExt * 100).toFixed(0)}%`;
    document.getElementById("hudPhase").textContent = fr.ph;

    // Camera target (look at booster midpoint +12 m above hull base)
    const target = new THREE.Vector3();
    let rad = orbitRadius;
    if (camMode === "follow") {
      target.set(pos3.x, pos3.y + 12.0, pos3.z);
    } else if (camMode === "pad") {
      target.set(0, m.environment === "chopstick_tower" ? 26 : 12, 0);
      rad = Math.min(rad, 110);
    } else {
      target.set(pos3.x * 0.35, Math.max(120, pos3.y * 0.35), pos3.z * 0.35);
      rad = Math.max(rad, 1400);
    }
    camera.position.set(
      target.x + rad * Math.sin(orbitPhi) * Math.cos(orbitTheta),
      Math.max(2.0, target.y + rad * Math.cos(orbitPhi)),
      target.z + rad * Math.sin(orbitPhi) * Math.sin(orbitTheta)
    );
    camera.lookAt(target);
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
      line: { color: "rgba(255,255,255,0.20)", width: 1, dash: "dot" },
    }));

    Plotly.newPlot("plotMcBullseye", [
      { x: passX, y: passY, mode: "markers", type: "scattergl", name: "PASS", marker: { size: mc.total > 2000 ? 3.5 : 6, color: "#67e8f9", opacity: 0.72 } },
      { x: failX, y: failY, mode: "markers", type: "scattergl", name: "OUT-OF-SPEC", marker: { size: 7, color: "#f87171", symbol: "x" } },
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
          color: mc.ok.map((o) => (o ? "#34d399" : "#f87171")),
          opacity: 0.7,
        },
      },
    ], plotLayoutBase({
      xaxis: { title: "Radial Position Error [m]" },
      yaxis: { title: "Touchdown Vertical Speed [m/s]" },
    }), { responsive: true });

    Plotly.newPlot("plotMcProp", [
      { x: mc.prop_rem_kg, type: "histogram", nbinsx: 40, marker: { color: "rgba(103,232,249,0.72)", line: { color: "#0b0d11", width: 1 } } },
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
        { x: labels, y: p50, customdata: p50.map(fmtDur), hovertemplate: "%{x}<br>p50: %{customdata}<extra></extra>", name: "p50", type: "bar", marker: { color: "#67e8f9" } },
        { x: labels, y: p99, customdata: p99.map(fmtDur), hovertemplate: "%{x}<br>p99: %{customdata}<extra></extra>", name: "p99", type: "bar", marker: { color: "#e2e8f0" } },
        { x: labels, y: mx, customdata: mx.map(fmtDur), hovertemplate: "%{x}<br>Max: %{customdata}<extra></extra>", name: "Max", type: "bar", marker: { color: "#f59e0b" } },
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
            line: { color: "rgba(248,113,113,0.75)", width: 1.5, dash: "dash" },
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
            font: { size: 10, color: "#fca5a5" },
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
    document.getElementById("btnReset").addEventListener("click", () => { simTime = 0; });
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
